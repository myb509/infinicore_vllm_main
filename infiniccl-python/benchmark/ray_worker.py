"""Ray Worker 公共初始化（阶段2/3/4 共用）。"""
from __future__ import annotations

import ctypes
from typing import Any

import infiniccl
from device import DeviceProfile, infiniccl_device_enum, set_torch_device


def init_infiniccl_comm(
    rank: int,
    world_size: int,
    raw_unique_id: bytes,
    profile: DeviceProfile,
) -> tuple[str, infiniccl.InfinicclComm]:
    device = set_torch_device(rank, profile)
    __import__("torch").zeros(1, device=device)
    infiniccl.set_device(infiniccl_device_enum(profile), rank)

    uid = infiniccl.InfinicclUniqueId()
    ctypes.memmove(ctypes.byref(uid), raw_unique_id, len(raw_unique_id))
    handle = infiniccl.infinicclComm_t()

    class CommObj:
        def __init__(self, p):
            self.comm_ptr = p

    dummy_comm = CommObj(handle)
    infiniccl.comm_init_rank(
        infiniccl_device_enum(profile),
        dummy_comm,
        world_size,
        uid,
        rank,
    )
    return device, infiniccl.InfinicclComm(handle)


def barrier_all_reduce(comm: infiniccl.InfinicclComm, device: str) -> None:
    torch = __import__("torch")
    x = torch.ones(1, dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    infiniccl.all_reduce(x, y, op=infiniccl.CCLOP.SUM, comm=comm)
