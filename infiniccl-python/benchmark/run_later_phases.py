from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from config import build_config
from device import add_backend_arg


def _run(cmd: list[str], cwd: Path, env: dict[str, str], dry_run: bool) -> None:
    print(f"[run-later-phases] {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run phase2/3/4 benchmarks and refresh dashboard data"
    )
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    backend_flag = ["--backend", cfg.profile.backend.value]

    parser.add_argument("--cards", type=int, default=cfg.default_cards, choices=cfg.card_candidates)
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--skip-phase3", action="store_true")
    parser.add_argument("--skip-phase4", action="store_true")
    parser.add_argument("--no-build-dashboard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    # phase2 params
    parser.add_argument("--phase2-steps", type=int, default=50)
    parser.add_argument("--phase2-microbatch", type=int, default=1024 * 64)
    parser.add_argument("--phase2-ep-iters", type=int, default=30)
    parser.add_argument("--phase2-dtype", type=str, default="float16", choices=["float16", "float32"])

    # phase3 params
    parser.add_argument("--phase3-hidden", type=int, default=1024 * 128)
    parser.add_argument("--phase3-iters", type=int, default=20)
    parser.add_argument("--phase3-dtype", type=str, default="float16", choices=["float16", "float32"])

    # phase4 params
    parser.add_argument("--phase4-iters", type=int, default=50)
    parser.add_argument("--phase4-max-size", type=int, default=4096)
    parser.add_argument("--phase4-seed", type=int, default=0)

    args = parser.parse_args()

    py = cfg.python_bin
    cwd = Path(__file__).resolve().parent

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    if not args.skip_phase2:
        _run(
            [
                py,
                "run_phase2_pp_ep_bench.py",
                *backend_flag,
                "--cards",
                str(args.cards),
                "--steps",
                str(args.phase2_steps),
                "--microbatch",
                str(args.phase2_microbatch),
                "--ep-iters",
                str(args.phase2_ep_iters),
                "--dtype",
                args.phase2_dtype,
            ],
            cwd=cwd,
            env=env,
            dry_run=args.dry_run,
        )

    if not args.skip_phase3:
        _run(
            [
                py,
                "run_phase3_fsdp_smoke.py",
                *backend_flag,
                "--cards",
                str(args.cards),
                "--hidden",
                str(args.phase3_hidden),
                "--iters",
                str(args.phase3_iters),
                "--dtype",
                args.phase3_dtype,
            ],
            cwd=cwd,
            env=env,
            dry_run=args.dry_run,
        )

    if not args.skip_phase4:
        _run(
            [
                py,
                "run_phase4_moe_stress.py",
                *backend_flag,
                "--cards",
                str(args.cards),
                "--iters",
                str(args.phase4_iters),
                "--max-size",
                str(args.phase4_max_size),
                "--seed",
                str(args.phase4_seed),
            ],
            cwd=cwd,
            env=env,
            dry_run=args.dry_run,
        )

    if not args.no_build_dashboard:
        _run([py, "build_dashboard_data.py", *backend_flag], cwd=cwd, env=env, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

