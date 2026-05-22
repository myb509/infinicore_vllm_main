from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from config import build_config
from device import add_backend_arg


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print(f"[run-all] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run kernel+e2e benchmarks and build dashboard data")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    backend_flag = ["--backend", cfg.profile.backend.value]

    parser.add_argument("--cards", type=int, default=cfg.default_cards, choices=cfg.card_candidates)
    parser.add_argument("--tp-list", type=str, default="1,2,4,8")
    parser.add_argument("--model", type=str, default=cfg.default_model)
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    py = cfg.python_bin
    cwd = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    _run([py, "run_kernel_bench.py", *backend_flag, "--cards", str(args.cards)], cwd=cwd, env=env)
    if not args.skip_e2e:
        _run(
            [
                py,
                "run_e2e_vllm_bench.py",
                *backend_flag,
                "--tp-list",
                args.tp_list,
                "--model",
                args.model,
            ],
            cwd=cwd,
            env=env,
        )
    _run([py, "build_dashboard_data.py", *backend_flag], cwd=cwd, env=env)


if __name__ == "__main__":
    main()
