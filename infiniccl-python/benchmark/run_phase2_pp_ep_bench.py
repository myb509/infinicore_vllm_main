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
from ray_worker import barrier_all_reduce, init_infiniccl_comm

_PROFILE = None


@dataclass
class Phase2Case:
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

    def _barrier(self):
        barrier_all_reduce(self.comm, self.device)

    def pipeline_sim(self, steps: int, microbatch: int, dtype: str) -> dict[str, Any]:
        dt = torch.float16 if dtype == "float16" else torch.float32
        payload = torch.full((microbatch,), float(self.rank + 1), dtype=dt, device=self.device)
        gathered = torch.empty(microbatch * self.world_size, dtype=dt, device=self.device)
        self._barrier()
        t0 = time.perf_counter()
        for _ in range(steps):
            prev_rank = (self.rank - 1) % self.world_size
            infiniccl.all_gather(payload, gathered, comm=self.comm)
            start = prev_rank * microbatch
            end = start + microbatch
            payload = gathered[start:end].contiguous()
        sync_device(_PROFILE)
        t1 = time.perf_counter()
        ok = torch.isfinite(payload).all().item()
        return {"ok": bool(ok), "duration_s": t1 - t0}

    def expert_routing_sim(self, iters: int, sizes: list[int], dtype: str) -> dict[str, Any]:
        dt = torch.float16 if dtype == "float16" else torch.float32
        my = sizes[self.rank]
        send = torch.arange(my, dtype=dt, device=self.device) + (self.rank + 1) * 1000
        recv = torch.empty(sum(sizes), dtype=dt, device=self.device)
        self._barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            infiniccl.all_gatherv(send, recv, sizes, comm=self.comm)
            tmp = recv[:1024].contiguous() if recv.numel() >= 1024 else recv.contiguous()
            out = torch.empty_like(tmp)
            infiniccl.all_reduce(tmp, out, op=infiniccl.CCLOP.SUM, comm=self.comm)
            send = (send + 1).contiguous()
        sync_device(_PROFILE)
        t1 = time.perf_counter()
        ok = torch.isfinite(recv).all().item()
        return {"ok": bool(ok), "duration_s": t1 - t0}


def main() -> None:
    global _PROFILE
    parser = argparse.ArgumentParser(description="Phase2: PP/EP flow verification (Ascend / Moore)")
    add_backend_arg(parser)
    args_pre, _ = parser.parse_known_args()
    cfg = build_config(args_pre.backend if args_pre.backend != "auto" else None)
    _PROFILE = cfg.profile

    parser.add_argument("--cards", type=int, default=cfg.default_cards, choices=cfg.card_candidates)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--microbatch", type=int, default=1024 * 64)
    parser.add_argument("--ep-iters", type=int, default=30)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--output", type=str, default=str(cfg.output_dir / "phase2_pp_ep_results.json"))
    args = parser.parse_args()

    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": ray_runtime_env(args.cards, _PROFILE, PROJECT_ROOT)})
    try:
        set_torch_device(0, _PROFILE)
        infiniccl.set_device(infiniccl_device_enum(_PROFILE), 0)
        uid = infiniccl.get_unique_id(infiniccl_device_enum(_PROFILE))
        raw_uid = ctypes.string_at(ctypes.addressof(uid), ctypes.sizeof(uid))
        workers = [Worker.remote(i, args.cards, raw_uid) for i in range(args.cards)]

        cases: list[Phase2Case] = []
        t0 = time.perf_counter()
        res = ray.get([w.pipeline_sim.remote(args.steps, args.microbatch, args.dtype) for w in workers])
        cases.append(
            Phase2Case(
                name="pp_pipeline_sim_ring_p2p",
                cards=args.cards,
                ok=all(x["ok"] for x in res),
                duration_s=round(time.perf_counter() - t0, 3),
                note=f"steps={args.steps}, microbatch={args.microbatch}, dtype={args.dtype}",
            )
        )

        sizes = [1024, 2048, 512, 4096, 1536, 768, 128, 3072][: args.cards]
        t0 = time.perf_counter()
        res = ray.get([w.expert_routing_sim.remote(args.ep_iters, sizes, args.dtype) for w in workers])
        cases.append(
            Phase2Case(
                name="ep_routing_sim_allgatherv_plus_allreduce",
                cards=args.cards,
                ok=all(x["ok"] for x in res),
                duration_s=round(time.perf_counter() - t0, 3),
                note=f"iters={args.ep_iters}, sizes={sizes}, dtype={args.dtype}",
            )
        )

        payload = {
            "kind": "phase2_pp_ep",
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
        out = Path(args.output)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[phase2] wrote: {out}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
