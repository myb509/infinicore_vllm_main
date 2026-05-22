"""InfiniCCL 多后端通信 pytest（Worker 见 conftest.py）。"""
import infiniccl
import pytest
import ray
import torch

# 1. AllReduce
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "infini_op, torch_func",
    [
        (infiniccl.CCLOP.SUM, lambda x: torch.sum(x, dim=0)),
        (infiniccl.CCLOP.MAX, lambda x: torch.max(x, dim=0).values),
        (infiniccl.CCLOP.MIN, lambda x: torch.min(x, dim=0).values),
    ],
)
def test_all_reduce_comprehensive(workers_env, dtype, infini_op, torch_func):
    workers, _ = workers_env
    size = 1024 * 1024
    results = ray.get([w.test_all_reduce.remote(infini_op, dtype, size) for w in workers])
    send_bufs = [res["send_buf"] for res in results]
    recv_bufs = [res["recv_buf"] for res in results]
    expected = torch_func(torch.stack(send_bufs))
    for recv in recv_bufs:
        if dtype == torch.float32:
            atol, rtol = 1e-4, 1e-4
        elif dtype == torch.float16:
            atol, rtol = 5e-2, 5e-2
        else:
            atol, rtol = 1e-1, 1e-1
        torch.testing.assert_close(recv, expected, atol=atol, rtol=rtol)
    print(f"[PASS] AllReduce | Op: {infini_op.name} | Dtype: {dtype}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_gather_comprehensive(workers_env, dtype):
    workers, world_size = workers_env
    size = 1024 * 512
    results = ray.get([w.test_all_gather.remote(dtype, size) for w in workers])
    send_bufs = [res["send_buf"] for res in results]
    recv_bufs = [res["recv_buf"] for res in results]
    expected = torch.cat(send_bufs, dim=0)
    for recv in recv_bufs:
        torch.testing.assert_close(recv, expected, atol=1e-5, rtol=1e-5)
    print(f"[PASS] AllGather | Dtype: {dtype}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_broadcast_comprehensive(workers_env, dtype):
    workers, _ = workers_env
    size = 1024
    root = 0
    results = ray.get([w.test_broadcast.remote(dtype, size, root) for w in workers])
    expected = torch.ones(size, dtype=dtype) * 7.7
    for recv in results:
        torch.testing.assert_close(recv, expected, atol=1e-4, rtol=1e-4)
    print(f"[PASS] Broadcast | Dtype: {dtype} | Root: {root}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_reduce_scatter_comprehensive(workers_env, dtype):
    workers, world_size = workers_env
    size = 1024
    results = ray.get([w.test_reduce_scatter.remote(infiniccl.CCLOP.SUM, dtype, size) for w in workers])
    recv_bufs = [res["recv_buf"] for res in results]
    expected = torch.ones(size, dtype=dtype) * world_size
    for recv in recv_bufs:
        torch.testing.assert_close(recv, expected, atol=1e-4, rtol=1e-4)
    print(f"[PASS] ReduceScatter | Op: SUM | Dtype: {dtype}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_all_gatherv_comprehensive(workers_env, dtype):
    workers, world_size = workers_env
    sizes = [1024, 2048, 512, 4096][:world_size]
    results = ray.get([w.test_all_gatherv.remote(dtype, sizes) for w in workers])
    expected_parts = [torch.ones(s, dtype=dtype) * (r + 1.0) for r, s in enumerate(sizes)]
    expected = torch.cat(expected_parts)
    for res in results:
        torch.testing.assert_close(res["recv_buf"], expected, atol=1e-4, rtol=1e-4)
    print(f"[PASS] AllGatherV | Dtype: {dtype}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_reduce_scatterv_comprehensive(workers_env, dtype):
    workers, world_size = workers_env
    sizes = [1024, 2048, 512, 4096][:world_size]
    results = ray.get([w.test_reduce_scatterv.remote(infiniccl.CCLOP.SUM, dtype, sizes) for w in workers])
    sum_val = sum(range(1, world_size + 1))
    for i, res in enumerate(results):
        expected = torch.ones(sizes[i], dtype=dtype) * sum_val
        torch.testing.assert_close(res["recv_buf"], expected, atol=1e-4, rtol=1e-4)
    print(f"[PASS] ReduceScatterV | Op: SUM | Dtype: {dtype}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_p2p_comprehensive(workers_env, dtype):
    workers, _ = workers_env
    size = 1024
    results = ray.get([w.test_p2p.remote(dtype, size) for w in workers])
    for i, tensor in enumerate(results):
        if i % 2 == 1:
            expected = torch.ones(size, dtype=dtype) * i
            torch.testing.assert_close(tensor, expected, atol=1e-4, rtol=1e-4)
    print(f"[PASS] P2P Send/Recv | Dtype: {dtype}")
