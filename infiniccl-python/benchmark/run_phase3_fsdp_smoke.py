from __future__ import annotations

import argparse
import ctypes
import json
import os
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
class Phase3Case:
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

    def fsdp_like_step(self, hidden: int, iters: int, dtype: str) -> dict[str, Any]:
        dt = torch.float16 if dtype == "float16" else torch.float32
        shard = torch.randn(hidden, dtype=dt, device=self.device)
        full = torch.empty(hidden * self.world_size, dtype=dt, device=self.device)
        grad_full = torch.empty_like(full)
        grad_shard = torch.empty_like(shard)
        reduced_full = torch.empty_like(full)
        t0 = time.perf_counter()
        for _ in range(iters):
            infiniccl.all_gather(shard, full, comm=self.comm)
            grad_full.copy_(full * 0.001 + 1.0)
            infiniccl.all_reduce(grad_full, reduced_full, op=infiniccl.CCLOP.SUM, comm=self.comm)
            start = self.rank * hidden
            end = start + hidden
            grad_shard.copy_(reduced_full[start:end])
            shard = (shard - grad_shard[:hidden] * 1e-6).contiguous()
        sync_device(_PROFILE)
        t1 = time.perf_counter()
        ok = torch.isfinite(shard).all().item() and torch.isfinite(grad_shard).all().item()
        return {"ok": bool(ok), "duration_s": t1 - t0}


def main() -> None:
    global _PROFILE
    parser = argparse.ArgumentParser(description="Phase3: FSDP-like smoke (Ascend / Moore)")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    _PROFILE = cfg.profile

    parser.add_argument("--cards", type=int, default=cfg.default_cards, choices=cfg.card_candidates)
    parser.add_argument("--hidden", type=int, default=1024 * 128)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--output", type=str, default=str(cfg.output_dir / "phase3_fsdp_results.json"))
    args = parser.parse_args()

    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": ray_runtime_env(args.cards, _PROFILE, PROJECT_ROOT)})
    try:
        set_torch_device(0, _PROFILE)
        infiniccl.set_device(infiniccl_device_enum(_PROFILE), 0)
        uid = infiniccl.get_unique_id(infiniccl_device_enum(_PROFILE))
        raw_uid = ctypes.string_at(ctypes.addressof(uid), ctypes.sizeof(uid))
        workers = [Worker.remote(i, args.cards, raw_uid) for i in range(args.cards)]

        t0 = time.perf_counter()
        res = ray.get([w.fsdp_like_step.remote(args.hidden, args.iters, args.dtype) for w in workers])
        cases = [
            Phase3Case(
                name="fsdp_like_smoke_allgather_allreduce_slice",
                cards=args.cards,
                ok=all(x["ok"] for x in res),
                duration_s=round(time.perf_counter() - t0, 3),
                note=f"hidden={args.hidden}, iters={args.iters}, dtype={args.dtype}",
            )
        ]
        payload = {
            "kind": "phase3_fsdp",
            "backend": _PROFILE.backend.value,
            "timestamp": int(time.time()),
            "cards": args.cards,
            "dtype": args.dtype,
            "cases": [asdict(x) for x in cases],
            "summary": {
                "total": len(cases),
                "passed": sum(1 for x in cases if x.ok),
                "failed": sum(1 for x in cases if not x.ok),
            },
        }
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[phase3] wrote: {args.output}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
