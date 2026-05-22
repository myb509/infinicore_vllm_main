from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config import build_config
from device import add_backend_arg, apply_visible_devices, resolve_profile


@dataclass
class CaseResult:
    name: str
    cards: int
    ok: bool
    duration_s: float
    command: str
    note: str = ""
    raw_log: str = ""


def _run_case(command: list[str], cwd: Path, env: dict[str, str], name: str, cards: int) -> CaseResult:
    t0 = time.perf_counter()
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    merged = (proc.stdout or "") + "\n" + (proc.stderr or "")
    note = "passed" if proc.returncode == 0 else f"failed, returncode={proc.returncode}"
    return CaseResult(
        name=name,
        cards=cards,
        ok=proc.returncode == 0,
        duration_s=round(dt, 3),
        command=" ".join(command),
        note=note,
        raw_log=merged[-6000:],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Kernel-level InfiniCCL benchmark (Ascend / Moore)")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    profile = cfg.profile

    parser.add_argument("--cards", type=int, default=cfg.default_cards, choices=cfg.card_candidates)
    parser.add_argument("--dry-run", action="store_true", help="Only print commands, do not execute")
    parser.add_argument(
        "--output",
        type=str,
        default=str(cfg.output_dir / "kernel_results.json"),
        help="Output json path",
    )
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    env = apply_visible_devices(os.environ.copy(), args.cards, profile)
    bench_dir = str(cfg.project_root / "benchmark")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(cfg.project_root), bench_dir, env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    env["INFINICCL_TEST_NUM_WORKERS"] = str(args.cards)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    py = cfg.python_bin
    workdir = cfg.project_root

    cases = [
        (
            "all_reduce_sum_fp32",
            [
                py,
                "-m",
                "pytest",
                "-v",
                "-s",
                "test/test_ccl.py",
                "-k",
                "test_all_reduce_comprehensive and SUM and dtype0",
            ],
        ),
        (
            "p2p_fp16",
            [
                py,
                "-m",
                "pytest",
                "-v",
                "-s",
                "test/test_ccl.py",
                "-k",
                "test_p2p_comprehensive and dtype1",
            ],
        ),
        (
            "all_gatherv_fp16",
            [
                py,
                "-m",
                "pytest",
                "-v",
                "-s",
                "test/test_ccl.py",
                "-k",
                "test_all_gatherv_comprehensive and dtype1",
            ],
        ),
    ]

    if args.dry_run:
        print(f"[dry-run] backend={profile.backend.value} cards={args.cards}")
        for name, cmd in cases:
            print(f"- {name}: {' '.join(cmd)}")
        return

    results: list[CaseResult] = []
    for name, cmd in cases:
        print(f"[kernel] start {name} on {args.cards} cards ({profile.label})")
        result = _run_case(cmd, cwd=workdir, env=env, name=name, cards=args.cards)
        print(f"[kernel] done {name}: ok={result.ok}, {result.duration_s}s")
        results.append(result)

    payload: dict[str, Any] = {
        "kind": "kernel",
        "backend": profile.backend.value,
        "timestamp": int(time.time()),
        "cards": args.cards,
        "cases": [asdict(x) for x in results],
        "summary": {
            "total": len(results),
            "passed": sum(1 for x in results if x.ok),
            "failed": sum(1 for x in results if not x.ok),
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[kernel] wrote: {out}")


if __name__ == "__main__":
    main()
