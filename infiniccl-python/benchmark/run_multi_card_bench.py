from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from config import build_config
from device import add_backend_arg, filter_card_list, visible_device_count


def _run(cmd: list[str], cwd: Path, env: dict[str, str], dry_run: bool) -> tuple[float, bool]:
    print(f"[multi-card] {' '.join(cmd)}")
    if dry_run:
        return 0.0, True
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
    ok = proc.returncode == 0
    if not ok:
        print(f"[multi-card] FAILED exit={proc.returncode}: {' '.join(cmd)}")
    return time.perf_counter() - t0, ok


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_tp_list(cards: int) -> str:
    candidates = [1, 2, 4]
    return ",".join(str(x) for x in candidates if x <= cards)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1/2/4-card full benchmark suite and aggregate")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    backend_flag = ["--backend", cfg.profile.backend.value]
    parser.add_argument("--cards-list", type=str, default="1,2,4")
    parser.add_argument("--model", type=str, default=cfg.default_model)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output",
        type=str,
        default=str(cfg.output_dir / "multi_card_results.json"),
        help="Aggregated output json path",
    )
    args = parser.parse_args()

    cards_list = [int(x.strip()) for x in args.cards_list.split(",") if x.strip()]
    for c in cards_list:
        if c not in cfg.card_candidates:
            raise ValueError(f"unsupported card count {c}, allowed={cfg.card_candidates}")

    skipped_cards: list[int] = []
    max_dev = visible_device_count(cfg.profile)
    if max_dev > 0:
        cards_list, skipped_cards = filter_card_list(cards_list, cfg.profile)
        if skipped_cards:
            print(
                f"[multi-card] 跳过卡数 {skipped_cards}："
                f"机器可见 {cfg.profile.label} 设备仅 {max_dev} 张"
            )
    if not cards_list:
        raise ValueError(f"无可用卡数配置（可见设备={max_dev}）")

    cwd = Path(__file__).resolve().parent
    py = cfg.python_bin
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    rows: list[dict[str, Any]] = []
    command_count = 0
    total_elapsed = 0.0
    failed_commands: list[str] = []

    for cards in cards_list:
        card_start = time.perf_counter()
        suffix = f"{cards}c"
        kernel_path = cfg.output_dir / f"kernel_results_{suffix}.json"
        e2e_path = cfg.output_dir / f"e2e_results_{suffix}.json"
        p2_path = cfg.output_dir / f"phase2_pp_ep_results_{suffix}.json"
        p3_path = cfg.output_dir / f"phase3_fsdp_results_{suffix}.json"
        p4_path = cfg.output_dir / f"phase4_moe_results_{suffix}.json"

        steps: list[tuple[str, list[str]]] = [
            (
                f"kernel_{cards}c",
                [py, "run_kernel_bench.py", *backend_flag, "--cards", str(cards), "--output", str(kernel_path)],
            ),
            (
                f"e2e_{cards}c",
                [
                    py,
                    "run_e2e_vllm_bench.py",
                    *backend_flag,
                    "--model",
                    args.model,
                    "--tp-list",
                    _pick_tp_list(cards),
                    "--output",
                    str(e2e_path),
                ],
            ),
            (
                f"phase2_{cards}c",
                [py, "run_phase2_pp_ep_bench.py", *backend_flag, "--cards", str(cards), "--output", str(p2_path)],
            ),
            (
                f"phase3_{cards}c",
                [py, "run_phase3_fsdp_smoke.py", *backend_flag, "--cards", str(cards), "--output", str(p3_path)],
            ),
            (
                f"phase4_{cards}c",
                [py, "run_phase4_moe_stress.py", *backend_flag, "--cards", str(cards), "--output", str(p4_path)],
            ),
        ]
        for step_name, step_cmd in steps:
            elapsed, ok = _run(step_cmd, cwd=cwd, env=env, dry_run=args.dry_run)
            total_elapsed += elapsed
            command_count += 1
            if not ok:
                failed_commands.append(step_name)

        if args.dry_run:
            rows.append({"cards": cards})
            continue

        k = _load_json(kernel_path)
        e = _load_json(e2e_path)
        p2 = _load_json(p2_path)
        p3 = _load_json(p3_path)
        p4 = _load_json(p4_path)
        ks = k.get("summary") or {}
        es = e.get("summary") or {}
        p2s = p2.get("summary") or {}
        p3s = p3.get("summary") or {}
        p4s = p4.get("summary") or {}
        rows.append(
            {
                "cards": cards,
                "kernel_passed": ks.get("passed", 0),
                "kernel_total": ks.get("total", 0),
                "e2e_best_tokens_per_s": es.get("best_tokens_per_s"),
                "phase2_passed": p2s.get("passed", 0),
                "phase2_total": p2s.get("total", 0),
                "phase3_passed": p3s.get("passed", 0),
                "phase3_total": p3s.get("total", 0),
                "phase4_passed": p4s.get("passed", 0),
                "phase4_total": p4s.get("total", 0),
                "phase4_nan_total": p4s.get("nan_total", 0.0),
                "elapsed_s": round(time.perf_counter() - card_start, 3),
                "artifacts": {
                    "kernel": str(kernel_path),
                    "e2e": str(e2e_path),
                    "phase2": str(p2_path),
                    "phase3": str(p3_path),
                    "phase4": str(p4_path),
                },
            }
        )

    if args.dry_run:
        return

    selected = cards_list[-1]
    selected_suffix = f"{selected}c"
    build_elapsed, build_ok = _run(
        [
            py,
            "build_dashboard_data.py",
            *backend_flag,
            "--kernel",
            str(cfg.output_dir / f"kernel_results_{selected_suffix}.json"),
            "--e2e",
            str(cfg.output_dir / f"e2e_results_{selected_suffix}.json"),
            "--phase2",
            str(cfg.output_dir / f"phase2_pp_ep_results_{selected_suffix}.json"),
            "--phase3",
            str(cfg.output_dir / f"phase3_fsdp_results_{selected_suffix}.json"),
            "--phase4",
            str(cfg.output_dir / f"phase4_moe_results_{selected_suffix}.json"),
            "--multi-card",
            str(Path(args.output)),
        ],
        cwd=cwd,
        env=env,
        dry_run=args.dry_run,
    )
    total_elapsed += build_elapsed
    command_count += 1
    if not build_ok:
        failed_commands.append("build_dashboard")

    all_cards_requested = [int(x.strip()) for x in args.cards_list.split(",") if x.strip()]
    payload = {
        "kind": "multi_card",
        "backend": cfg.profile.backend.value,
        "timestamp": int(time.time()),
        "cards_list": all_cards_requested,
        "cards_ran": cards_list,
        "cards_skipped": skipped_cards,
        "visible_devices": max_dev,
        "rows": rows,
        "failed_commands": failed_commands,
        "ok": not failed_commands,
        "workload": {
            "command_count": command_count,
            "suite_count": len(cards_list),
            "total_elapsed_s": round(total_elapsed, 3),
            "notes": "每张卡数配置执行 kernel + e2e + phase2/3/4 共5组测试",
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[multi-card] wrote: {out}")
    if failed_commands:
        print(f"[multi-card] 部分步骤失败: {', '.join(failed_commands)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
