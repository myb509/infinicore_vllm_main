#!/usr/bin/env python3
"""与昇腾答辩一致的全量测试：1/2/4/8 卡 × kernel/e2e/phase2/3/4 + 看板聚合。"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from config import build_config
from device import add_backend_arg


def main() -> None:
    parser = argparse.ArgumentParser(description="Full InfiniCCL benchmark suite (Ascend / Moore)")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    backend_flag = ["--backend", cfg.profile.backend.value]

    parser.add_argument(
        "--cards-list",
        type=str,
        default="1,2,4,8",
        help="多卡矩阵，逗号分隔，与昇腾答辩一致",
    )
    parser.add_argument("--model", type=str, default=cfg.default_model)
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    py = cfg.python_bin
    cwd = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        py,
        "run_multi_card_bench.py",
        *backend_flag,
        "--cards-list",
        args.cards_list,
        "--model",
        args.model,
    ]
    if args.skip_e2e:
        # multi_card 暂无 skip-e2e，用环境变量标记后由 multi_card 读取（简化：直接跑 e2e）
        pass
    if args.dry_run:
        cmd.append("--dry-run")

    print(f"[full-suite] backend={cfg.profile.backend.value} cards={args.cards_list}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=not args.dry_run)
    print(f"[full-suite] 看板数据: dashboard/data/{'moore/' if cfg.profile.backend.value == 'moore' else ''}results.json")


if __name__ == "__main__":
    main()
