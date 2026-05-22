from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ray
import torch

import infiniccl
from config import build_config
from device import add_backend_arg, infiniccl_device_enum, ray_runtime_env, set_torch_device, sync_device
from ray_worker import init_infiniccl_comm

_PROFILE = None


@dataclass
class Phase4Case:
    name: str
    cards: int
    ok: bool
    duration_s: float
    note: str = ""
    metrics: dict[str, float] | None = None
    raw_log: str = ""


@ray.remote
class Worker:
    def __init__(self, rank: int, world_size: int, raw_unique_id: bytes):
        self.rank = rank
        self.world_size = world_size
        self.device, self.comm = init_infiniccl_comm(rank, world_size, raw_unique_id, _PROFILE)

    def moe_stress(self, iters: int, max_size: int, seed: int) -> dict[str, Any]:
        rng0 = random.Random(seed)
        sizes = [rng0.randint(256, max_size) for _ in range(self.world_size)]
        my = sizes[self.rank]
        send = torch.randn(my, dtype=torch.float16, device=self.device)
        recv = torch.empty(sum(sizes), dtype=torch.float16, device=self.device)
        t0 = time.perf_counter()
        nan_count = 0
        for i in range(iters):
            if i % 5 == 0:
                iter_rng = random.Random(seed + i)
                sizes = [iter_rng.randint(256, max_size) for _ in range(self.world_size)]
                my = sizes[self.rank]
                send = torch.randn(my, dtype=torch.float16, device=self.device)
                recv = torch.empty(sum(sizes), dtype=torch.float16, device=self.device)
            infiniccl.all_gatherv(send, recv, sizes, comm=self.comm)
            send32 = recv.to(torch.float32)
            reduced = torch.empty_like(send32)
            infiniccl.all_reduce(send32, reduced, op=infiniccl.CCLOP.SUM, comm=self.comm)
            offset = sum(sizes[: self.rank])
            shard = reduced[offset : offset + sizes[self.rank]].contiguous()
            if not torch.isfinite(recv).all():
                nan_count += 1
            if not torch.isfinite(shard).all():
                nan_count += 1
        sync_device(_PROFILE)
        t1 = time.perf_counter()
        return {"ok": nan_count == 0, "duration_s": t1 - t0, "nan_count": float(nan_count)}


def main() -> None:
    global _PROFILE
    parser = argparse.ArgumentParser(description="Phase4: MoE comm stress (Ascend / Moore)")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    _PROFILE = cfg.profile

    parser.add_argument("--cards", type=int, default=cfg.default_cards, choices=cfg.card_candidates)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--max-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str, default=str(cfg.output_dir / "phase4_moe_results.json"))
    args = parser.parse_args()

    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": ray_runtime_env(args.cards, _PROFILE, PROJECT_ROOT)})
    try:
        set_torch_device(0, _PROFILE)
        infiniccl.set_device(infiniccl_device_enum(_PROFILE), 0)
        uid = infiniccl.get_unique_id(infiniccl_device_enum(_PROFILE))
        raw_uid = ctypes.string_at(ctypes.addressof(uid), ctypes.sizeof(uid))
        workers = [Worker.remote(i, args.cards, raw_uid) for i in range(args.cards)]

        t0 = time.perf_counter()
        res = ray.get([w.moe_stress.remote(args.iters, args.max_size, args.seed) for w in workers])
        nan_total = sum(x.get("nan_count", 0.0) for x in res)
        cases = [
            Phase4Case(
                name="moe_like_allgatherv_plus_allreduce_slice_stress",
                cards=args.cards,
                ok=all(x["ok"] for x in res),
                duration_s=round(time.perf_counter() - t0, 3),
                note=f"iters={args.iters}, max_size={args.max_size}",
                metrics={"nan_total": float(nan_total)},
            )
        ]
        payload = {
            "kind": "phase4_moe",
            "backend": _PROFILE.backend.value,
            "timestamp": int(time.time()),
            "cards": args.cards,
            "cases": [asdict(x) for x in cases],
            "summary": {
                "total": len(cases),
                "passed": sum(1 for x in cases if x.ok),
                "failed": sum(1 for x in cases if not x.ok),
                "nan_total": float(nan_total),
            },
        }
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[phase4] wrote: {args.output}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
