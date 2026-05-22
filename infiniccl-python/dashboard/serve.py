from __future__ import annotations

import argparse
import json
import http.server
import os
import re
import subprocess
import socketserver
import threading
import time
from pathlib import Path

BACKENDS = ("ascend", "moore")
STAGES = ("kernel", "e2e", "phase2", "phase3", "phase4")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve unified InfiniCCL dashboard")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    os.chdir(root)
    benchmark_dir = root.parent / "benchmark"
    python_bin = "python3"

    def data_dir_for(backend: str) -> Path:
        base = root / "data"
        return base / "moore" if backend == "moore" else base

    def default_model(backend: str) -> str:
        if backend == "moore":
            return "/root/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B"
        return "/root/autodl-tmp/Meta-Llama-3.1-8B-Instruct"

    def _empty_stage_state() -> dict[str, object]:
        return {
            "running": False,
            "done": False,
            "ok": False,
            "cards": None,
            "started_at": None,
            "ended_at": None,
            "logs": [],
            "error": "",
        }

    run_states: dict[str, dict[str, dict[str, object]]] = {
        b: {s: _empty_stage_state() for s in STAGES} for b in BACKENDS
    }
    multi_card_states: dict[str, dict[str, object]] = {
        b: {
            "running": False,
            "done": False,
            "ok": False,
            "cards_list": None,
            "started_at": None,
            "ended_at": None,
            "logs": [],
            "error": "",
        }
        for b in BACKENDS
    }
    state_lock = threading.Lock()

    def _pick_tp_list(cards: int) -> str:
        return ",".join(str(x) for x in (1, 2, 4, 8) if x <= cards)

    def _any_running() -> bool:
        if any(multi_card_states[b]["running"] for b in BACKENDS):
            return True
        return any(
            run_states[b][s]["running"] for b in BACKENDS for s in STAGES
        )

    def _append_log(target: dict[str, object], line: str) -> None:
        logs = target["logs"]
        assert isinstance(logs, list)
        logs.append(line.rstrip("\n"))
        if len(logs) > 1200:
            del logs[: len(logs) - 1200]

    def _build_stage_cmd(backend: str, stage: str, cards: int) -> list[str]:
        data_dir = data_dir_for(backend)
        flag = ["--backend", backend]
        if stage == "kernel":
            return [
                python_bin,
                "run_kernel_bench.py",
                *flag,
                "--cards",
                str(cards),
                "--output",
                str(data_dir / "kernel_results.json"),
            ]
        if stage == "e2e":
            return [
                python_bin,
                "run_e2e_vllm_bench.py",
                *flag,
                "--model",
                default_model(backend),
                "--tp-list",
                _pick_tp_list(cards),
                "--output",
                str(data_dir / "e2e_results.json"),
            ]
        if stage == "phase2":
            return [
                python_bin,
                "run_phase2_pp_ep_bench.py",
                *flag,
                "--cards",
                str(cards),
                "--output",
                str(data_dir / "phase2_pp_ep_results.json"),
            ]
        if stage == "phase3":
            return [
                python_bin,
                "run_phase3_fsdp_smoke.py",
                *flag,
                "--cards",
                str(cards),
                "--output",
                str(data_dir / "phase3_fsdp_results.json"),
            ]
        if stage == "phase4":
            return [
                python_bin,
                "run_phase4_moe_stress.py",
                *flag,
                "--cards",
                str(cards),
                "--output",
                str(data_dir / "phase4_moe_results.json"),
            ]
        raise ValueError(f"unknown stage: {stage}")

    def _build_dashboard_cmd(backend: str) -> list[str]:
        data_dir = data_dir_for(backend)
        return [
            python_bin,
            "build_dashboard_data.py",
            "--backend",
            backend,
            "--kernel",
            str(data_dir / "kernel_results.json"),
            "--e2e",
            str(data_dir / "e2e_results.json"),
            "--phase2",
            str(data_dir / "phase2_pp_ep_results.json"),
            "--phase3",
            str(data_dir / "phase3_fsdp_results.json"),
            "--phase4",
            str(data_dir / "phase4_moe_results.json"),
            "--multi-card",
            str(data_dir / "multi_card_results.json"),
            "--output",
            str(data_dir / "results.json"),
        ]

    def _run_commands(target: dict[str, object], cmds: list[list[str]]) -> bool:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        ok = True
        for cmd in cmds:
            _append_log(target, f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(benchmark_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                _append_log(target, line)
            rc = proc.wait()
            _append_log(target, f"[exit] code={rc}")
            if rc != 0:
                ok = False
                break
        return ok

    def _run_stage(backend: str, stage: str, cards: int) -> None:
        st = run_states[backend][stage]
        with state_lock:
            st.update(
                {
                    "running": True,
                    "done": False,
                    "ok": False,
                    "cards": cards,
                    "started_at": int(time.time()),
                    "ended_at": None,
                    "logs": [],
                    "error": "",
                }
            )
        ok = _run_commands(
            st,
            [_build_stage_cmd(backend, stage, cards), _build_dashboard_cmd(backend)],
        )
        with state_lock:
            st["running"] = False
            st["done"] = True
            st["ok"] = ok
            st["ended_at"] = int(time.time())
            if not ok:
                st["error"] = "测试执行失败，请查看日志"

    def _filter_cards_list(backend: str, cards_list: str, target: dict[str, object]) -> str:
        import sys

        sys.path.insert(0, str(benchmark_dir))
        from device import filter_card_list, resolve_profile, visible_device_count

        profile = resolve_profile(backend)
        requested = [int(x.strip()) for x in cards_list.split(",") if x.strip()]
        kept, skipped = filter_card_list(requested, profile)
        max_dev = visible_device_count(profile)
        if skipped:
            _append_log(
                target,
                f"[warn] 跳过不可用卡数 {skipped}（{profile.label} 可见设备 {max_dev} 张）",
            )
        if not kept:
            if max_dev > 0:
                kept = [max_dev]
            else:
                kept = [1]
        return ",".join(str(c) for c in kept)

    def _default_cards_list(backend: str) -> str:
        import sys

        sys.path.insert(0, str(benchmark_dir))
        from device import resolve_profile, visible_device_count

        profile = resolve_profile(backend)
        max_dev = visible_device_count(profile)
        tiers = [1, 2, 4, 8]
        if max_dev > 0:
            tiers = [c for c in tiers if c <= max_dev]
        return ",".join(str(c) for c in tiers) or "1,2,4"

    def _run_multi_card(backend: str, cards_list: str) -> None:
        mc = multi_card_states[backend]
        with state_lock:
            mc.update(
                {
                    "running": True,
                    "done": False,
                    "ok": False,
                    "cards_list": cards_list,
                    "started_at": int(time.time()),
                    "ended_at": None,
                    "logs": [],
                    "error": "",
                }
            )
        cards_list = _filter_cards_list(backend, cards_list, mc)
        with state_lock:
            mc["cards_list"] = cards_list
        cmd = [
            python_bin,
            "run_multi_card_bench.py",
            "--backend",
            backend,
            "--cards-list",
            cards_list,
            "--model",
            default_model(backend),
            "--output",
            str(data_dir_for(backend) / "multi_card_results.json"),
        ]
        ok = _run_commands(mc, [cmd])
        with state_lock:
            mc["running"] = False
            mc["done"] = True
            mc["ok"] = ok
            mc["ended_at"] = int(time.time())
            if not ok:
                logs = mc.get("logs") or []
                hint = ""
                if isinstance(logs, list):
                    for line in reversed(logs):
                        if "invalid device ordinal" in line:
                            hint = "（卡数超过机器可见 GPU 数，请勿测 8 卡或检查 MUSA_VISIBLE_DEVICES）"
                            break
                        if "CalledProcessError" in line or "FAILED exit=" in line:
                            hint = "（某子步骤非零退出，见日志）"
                            break
                mc["error"] = f"全量多卡矩阵执行失败{hint}"

    class Handler(http.server.SimpleHTTPRequestHandler):
        def _json_response(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _parse_api(self) -> tuple[str | None, str | None, str | None]:
            # /api/{backend}/{stage}/run|status
            # /api/{backend}/multi_card/run|status
            m = re.match(r"^/api/(ascend|moore)/([^/]+)/(run|status)/?$", self.path.split("?")[0])
            if not m:
                return None, None, None
            return m.group(1), m.group(2), m.group(3)

        def do_GET(self) -> None:  # noqa: N802
            backend, name, action = self._parse_api()
            if backend and action == "status":
                with state_lock:
                    if name == "multi_card":
                        payload = dict(multi_card_states[backend])
                    elif name in STAGES:
                        payload = dict(run_states[backend][name])
                    else:
                        self._json_response(404, {"ok": False, "error": "not found"})
                        return
                self._json_response(200, payload)
                return
            super().do_GET()

        def do_POST(self) -> None:  # noqa: N802
            backend, name, action = self._parse_api()
            if not backend or action != "run":
                self._json_response(404, {"ok": False, "error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                self._json_response(400, {"ok": False, "error": "invalid json"})
                return

            with state_lock:
                if _any_running():
                    self._json_response(409, {"ok": False, "error": "已有测试在运行中，请稍后"})
                    return

            if name == "multi_card":
                cards_list = str(req.get("cards_list") or _default_cards_list(backend))
                t = threading.Thread(
                    target=_run_multi_card, args=(backend, cards_list), daemon=True
                )
                t.start()
                self._json_response(
                    202,
                    {"ok": True, "message": "multi_card suite started", "backend": backend, "cards_list": cards_list},
                )
                return

            if name not in STAGES:
                self._json_response(404, {"ok": False, "error": "unknown stage"})
                return

            cards = int(req.get("cards", 4))
            if cards not in (1, 2, 4, 8):
                self._json_response(400, {"ok": False, "error": "cards must be one of 1/2/4/8"})
                return
            t = threading.Thread(
                target=_run_stage, args=(backend, name, cards), daemon=True
            )
            t.start()
            self._json_response(
                202,
                {"ok": True, "message": f"{name} test started", "backend": backend, "cards": cards},
            )

    with socketserver.TCPServer(("0.0.0.0", args.port), Handler) as httpd:
        print(f"Dashboard: http://127.0.0.1:{args.port}/index.html")
        print("  支持看板内切换：昇腾 NPU / 摩尔 MUSA")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
