from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config import build_config
from device import add_backend_arg, apply_visible_devices


TOKENS_PER_S_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*tok(?:en)?s/s", re.IGNORECASE)
REQ_PER_S_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*req/s", re.IGNORECASE)
# vLLM V1 进度条：仅在 100% 行或 output>0 时采信，避免 0% 行的 0.00 toks/s
COMPLETED_OUTPUT_TOKS_RE = re.compile(
    r"Processed prompts:\s*100%.*?output:\s*([0-9]+(?:\.[0-9]+)?)\s*toks/s",
    re.IGNORECASE,
)
OUTPUT_TOKS_RE = re.compile(
    r"output:\s*([0-9]+(?:\.[0-9]+)?)\s*toks/s",
    re.IGNORECASE,
)


@dataclass
class E2EResult:
    tp_size: int
    ok: bool
    duration_s: float
    tokens_per_s: float | None
    req_per_s: float | None
    command: str
    note: str
    raw_log: str


def _is_skipped(note: str) -> bool:
    return (note or "").lower().startswith("skipped")


def _extract_metric(pattern: re.Pattern[str], text: str, *, min_value: float = 0.0) -> float | None:
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    try:
        vals = [float(m.group(1)) for m in matches if float(m.group(1)) > min_value]
        return max(vals) if vals else None
    except ValueError:
        return None


def _extract_tokens_per_s(text: str) -> float | None:
    completed = _extract_metric(COMPLETED_OUTPUT_TOKS_RE, text, min_value=0.0)
    if completed is not None:
        return completed
    partial = _extract_metric(OUTPUT_TOKS_RE, text, min_value=0.0)
    if partial is not None:
        return partial
    return _extract_metric(TOKENS_PER_S_RE, text, min_value=0.0)


def _run_case(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    tp_size: int,
    timeout_s: int,
) -> E2EResult:
    t0 = time.perf_counter()
    log_tail: deque[str] = deque(maxlen=800)
    timeout_hit = False
    returncode = 0
    with subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if line:
                print(line, end="")
                log_tail.append(line.rstrip("\n"))
            if proc.poll() is not None:
                rest = proc.stdout.read()
                if rest:
                    print(rest, end="")
                    for x in rest.splitlines():
                        log_tail.append(x)
                returncode = proc.returncode
                break
            if time.perf_counter() - t0 > timeout_s:
                timeout_hit = True
                proc.kill()
                returncode = -9
                print(f"[e2e] timeout tp={tp_size}, killed after {timeout_s}s")
                break

    dt = time.perf_counter() - t0
    merged = "\n".join(log_tail)
    tps = _extract_tokens_per_s(merged)
    rps = _extract_metric(REQ_PER_S_RE, merged, min_value=0.0)
    if timeout_hit:
        note = f"timeout after {timeout_s}s"
    else:
        note = "passed" if returncode == 0 else f"failed, returncode={returncode}"
    if tps is None:
        note += "; tokens/s not found in log"
    return E2EResult(
        tp_size=tp_size,
        ok=(returncode == 0 and not timeout_hit),
        duration_s=round(dt, 3),
        tokens_per_s=tps,
        req_per_s=rps,
        command=" ".join(command),
        note=note,
        raw_log=merged[-6000:],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E vLLM benchmark (TP 1/2/4/8, Ascend / Moore)")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    profile = cfg.profile

    parser.add_argument("--model", type=str, default=cfg.default_model)
    parser.add_argument("--tp-list", type=str, default="1,2,4,8")
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=cfg.default_max_tokens)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output",
        type=str,
        default=str(cfg.output_dir / "e2e_results.json"),
    )
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    tp_sizes = [int(x.strip()) for x in args.tp_list.split(",") if x.strip()]
    bad = [x for x in tp_sizes if x not in cfg.card_candidates]
    if bad:
        raise ValueError(f"tp list contains unsupported values: {bad}, allowed={cfg.card_candidates}")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    py = cfg.python_bin
    project_root = cfg.project_root

    results: list[E2EResult] = []
    for tp_size in tp_sizes:
        if tp_size == 1 and profile.e2e_skip_tp1:
            print(f"[e2e] skip tp=1: {profile.e2e_skip_tp1_note}")
            results.append(
                E2EResult(
                    tp_size=1,
                    ok=False,
                    duration_s=0.0,
                    tokens_per_s=None,
                    req_per_s=None,
                    command="",
                    note=profile.e2e_skip_tp1_note,
                    raw_log="",
                )
            )
            continue

        env_tp = apply_visible_devices(env, tp_size, profile)
        env_tp["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        cmd = [
            py,
            "example/test_vllm.py",
            "--model",
            args.model,
            "--tp-size",
            str(tp_size),
            "--max-model-len",
            str(args.max_model_len),
            "--max-tokens",
            str(args.max_tokens),
            "--dist-backend",
            "mp",
        ]

        if args.dry_run:
            print(f"[dry-run] backend={profile.backend.value} tp={tp_size} cmd={' '.join(cmd)}")
            continue

        print(f"[e2e] start tp={tp_size} ({profile.label})")
        result = _run_case(cmd, cwd=project_root, env=env_tp, tp_size=tp_size, timeout_s=args.timeout_s)
        print(f"[e2e] done tp={tp_size}: ok={result.ok}, {result.duration_s}s")
        results.append(result)

    if args.dry_run:
        return

    valid_cases = [x for x in results if x.tokens_per_s is not None]
    best_case = max(valid_cases, key=lambda x: float(x.tokens_per_s or 0.0)) if valid_cases else None
    payload: dict[str, Any] = {
        "kind": "e2e",
        "backend": profile.backend.value,
        "timestamp": int(time.time()),
        "model": args.model,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "cases": [asdict(x) for x in results],
        "summary": {
            "total": len(results),
            "passed": sum(1 for x in results if x.ok),
            "failed": sum(1 for x in results if not x.ok and not _is_skipped(x.note)),
            "skipped": sum(1 for x in results if _is_skipped(x.note)),
            "best_tokens_per_s": float(best_case.tokens_per_s) if best_case else None,
            "best_tokens_tp_size": int(best_case.tp_size) if best_case else None,
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[e2e] wrote: {out}")


if __name__ == "__main__":
    main()
