"""pytest 会话级 Ray Worker，按 INFINICCL_BENCH_BACKEND 自动适配昇腾 / 摩尔。"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import pytest
import ray

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = PROJECT_ROOT / "benchmark"
for p in (PROJECT_ROOT, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import infiniccl
from device import (
    apply_visible_devices,
    infiniccl_device_enum,
    ray_runtime_env,
    resolve_profile,
    set_torch_device,
    sync_device,
)

NUM_WORKERS = int(os.environ.get("INFINICCL_TEST_NUM_WORKERS", "4"))
_PROFILE = resolve_profile(os.environ.get("INFINICCL_BENCH_BACKEND"))
_VISIBLE = ",".join(str(i) for i in range(NUM_WORKERS))

os.environ.update(apply_visible_devices(dict(os.environ), NUM_WORKERS, _PROFILE))


@ray.remote(num_cpus=1)
class Worker:
    def __init__(self, rank: int, world_size: int, raw_unique_id: bytes):
        self.rank = rank
        self.world_size = world_size
        os.environ.update(apply_visible_devices(dict(os.environ), world_size, _PROFILE))
        self.device = set_torch_device(rank, _PROFILE)
        _ = __import__("torch").zeros(1, device=self.device)
        infiniccl.set_device(infiniccl_device_enum(_PROFILE), rank)

        uid = infiniccl.InfinicclUniqueId()
        ctypes.memmove(ctypes.byref(uid), raw_unique_id, len(raw_unique_id))
        handle = infiniccl.infinicclComm_t()

        class CommObj:
            def __init__(self, p):
                self.comm_ptr = p

        dummy_comm = CommObj(handle)
        infiniccl.comm_init_rank(
            infiniccl_device_enum(_PROFILE),
            dummy_comm,
            world_size,
            uid,
            rank,
        )
        self.comm = infiniccl.InfinicclComm(handle)
        print(f"Worker {rank}/{world_size} [{_PROFILE.backend.value}] 初始化成功")

    def test_all_reduce(self, op, dtype, size):
        torch = __import__("torch")
        send_buf = torch.randn(size, dtype=dtype, device=self.device)
        recv_buf = torch.empty_like(send_buf)
        infiniccl.all_reduce(send_buf, recv_buf, op=op, comm=self.comm)
        return {"send_buf": send_buf.cpu(), "recv_buf": recv_buf.cpu()}

    def test_all_gather(self, dtype, size):
        torch = __import__("torch")
        send_buf = torch.randn(size, dtype=dtype, device=self.device)
        recv_buf = torch.empty(size * self.world_size, dtype=dtype, device=self.device)
        infiniccl.all_gather(send_buf, recv_buf, comm=self.comm)
        return {"send_buf": send_buf.cpu(), "recv_buf": recv_buf.cpu()}

    def test_broadcast(self, dtype, size, root):
        torch = __import__("torch")
        if self.rank == root:
            tensor = torch.ones(size, dtype=dtype, device=self.device) * 7.7
        else:
            tensor = torch.zeros(size, dtype=dtype, device=self.device)
        infiniccl.broadcast(tensor, root, self.comm)
        return tensor.cpu()

    def test_reduce_scatter(self, op, dtype, size):
        torch = __import__("torch")
        send_buf = torch.ones(size * self.world_size, dtype=dtype, device=self.device)
        recv_buf = torch.empty(size, dtype=dtype, device=self.device)
        infiniccl.reduce_scatter(send_buf, recv_buf, op=op, comm=self.comm)
        return {"send_buf": send_buf.cpu(), "recv_buf": recv_buf.cpu()}

    def test_all_gatherv(self, dtype, sizes):
        torch = __import__("torch")
        my_size = sizes[self.rank]
        send_buf = torch.ones(my_size, dtype=dtype, device=self.device) * (self.rank + 1.0)
        recv_buf = torch.empty(sum(sizes), dtype=dtype, device=self.device)
        infiniccl.all_gatherv(send_buf, recv_buf, sizes, comm=self.comm)
        return {"send_buf": send_buf.cpu(), "recv_buf": recv_buf.cpu()}

    def test_reduce_scatterv(self, op, dtype, sizes):
        torch = __import__("torch")
        my_size = sizes[self.rank]
        send_buf = torch.ones(sum(sizes), dtype=dtype, device=self.device) * (self.rank + 1.0)
        recv_buf = torch.empty(my_size, dtype=dtype, device=self.device)
        infiniccl.reduce_scatterv(send_buf, recv_buf, sizes, op=op, comm=self.comm)
        return {"send_buf": send_buf.cpu(), "recv_buf": recv_buf.cpu()}

    def test_p2p(self, dtype, size):
        torch = __import__("torch")
        if self.rank % 2 == 0:
            tensor = torch.ones(size, dtype=dtype, device=self.device) * (self.rank + 1.0)
            infiniccl.send(tensor, dst=self.rank + 1, comm=self.comm)
        else:
            tensor = torch.zeros(size, dtype=dtype, device=self.device)
            infiniccl.recv(tensor, src=self.rank - 1, comm=self.comm)
        return tensor.cpu()


@pytest.fixture(scope="session")
def workers_env():
    ray_env = ray_runtime_env(NUM_WORKERS, _PROFILE, PROJECT_ROOT)
    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": ray_env})
    set_torch_device(0, _PROFILE)
    infiniccl.set_device(infiniccl_device_enum(_PROFILE), 0)
    unique_id = infiniccl.get_unique_id(infiniccl_device_enum(_PROFILE))
    raw_unique_id = ctypes.string_at(ctypes.addressof(unique_id), ctypes.sizeof(unique_id))
    workers = [Worker.remote(i, NUM_WORKERS, raw_unique_id) for i in range(NUM_WORKERS)]
    import torch

    ray.get(
        [
            w.test_all_reduce.remote(infiniccl.CCLOP.SUM, torch.float32, 1024)
            for w in workers
        ]
    )
    yield workers, NUM_WORKERS
    ray.shutdown()
