#!/usr/bin/env python3
"""昇腾全量测试（与答辩矩阵一致）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = Path(__file__).resolve().parent


def main() -> None:
    cards_list = sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8"
    subprocess.run(
        ["python3", "run_full_suite.py", "--backend", "ascend", "--cards-list", cards_list],
        cwd=str(PY),
        check=True,
    )


if __name__ == "__main__":
    main()
