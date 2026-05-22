#!/usr/bin/env python3
"""摩尔全量测试（与昇腾答辩矩阵一致）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = Path(__file__).resolve().parent


def main() -> None:
    cards_list = sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8"
    cmd = [
        "python3",
        "run_full_suite.py",
        "--backend",
        "moore",
        "--cards-list",
        cards_list,
    ]
    print(">>>", " ".join(cmd))
    subprocess.run(cmd, cwd=str(PY), check=True)


if __name__ == "__main__":
    main()
