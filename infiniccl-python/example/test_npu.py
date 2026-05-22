import infiniccl
import ctypes
import ray
import torch
import pytest
import os
import time

# --- 1. 哑对象定义 ---
class CommObj:
    def __init__(self, p): self.comm_ptr = p

@ray.remote(num_cpus=1)
class Worker:
    def __init__(self, rank, world_size, raw_unique_id):
        self.rank = rank
        self.world_size = world_size
        
        import torch_npu
        try:
            # 因为每个 Worker 进程已经通过 Ray 环境隔离了物理卡
            # 此时它们各自看到的逻辑卡号永远是 0
            local_device_id = 0
            torch.npu.set_device(local_device_id)
            _ = torch.zeros(1, device=f"npu:{local_device_id}")
            infiniccl.set_device(infiniccl.DEVICE.ASCEND, local_device_id)
            
            self.unique_id = infiniccl.InfinicclUniqueId()
            ctypes.memmove(ctypes.addressof(self.unique_id), raw_unique_id, len(raw_unique_id))
            
            handle = infiniccl.infinicclComm_t()
            infiniccl.comm_init_rank(infiniccl.DEVICE.ASCEND, CommObj(handle), world_size, self.unique_id, rank)
            self.comm = infiniccl.InfinicclComm(handle)
            print(f"Worker {rank} 初始化成功 (已绑定独立 NPU 资源)")
        except Exception as e:
            print(f"Worker {rank} 启动失败: {e}")
            raise e
    def test_all_reduce(self, dtype, size):
        send_buf = torch.rand(size, dtype=dtype, device="npu:0")
        recv_buf = torch.zeros_like(send_buf) 
        infiniccl.all_reduce(send_buf, recv_buf, op=infiniccl.CCLOP.SUM, comm=self.comm)
        torch.npu.synchronize()
        return {"send": send_buf.cpu(), "recv": recv_buf.cpu()}

    def test_all_gather(self, dtype, size):
        send_buf = torch.full((size,), float(self.rank), dtype=dtype, device="npu:0")
        recv_buf = torch.zeros(size * self.world_size, dtype=dtype, device="npu:0")
        infiniccl.all_gather(send_buf, recv_buf, comm=self.comm)
        torch.npu.synchronize()
        return {"send": send_buf.cpu(), "recv": recv_buf.cpu()}

    def test_broadcast(self, root, size):
        # 统一测试值：12.5
        tensor = torch.zeros(size, dtype=torch.float32, device="npu:0")
        if self.rank == root:
            tensor.fill_(12.5)
        infiniccl.broadcast(tensor, root, self.comm)
        torch.npu.synchronize()
        return tensor.cpu()

    def test_all_gatherv(self, sizes, dtype):
        send_buf = torch.full((sizes[self.rank],), float(self.rank), dtype=dtype, device="npu:0")
        recv_buf = torch.zeros(sum(sizes), dtype=dtype, device="npu:0")
        infiniccl.all_gatherv(send_buf, recv_buf, sizes, self.comm)
        torch.npu.synchronize()
        return {"recv": recv_buf.cpu()}

    def test_reduce_scatterv(self, sizes, dtype):
        total_size = sum(sizes)
        send_buf = torch.ones(total_size, dtype=dtype, device="npu:0")
        recv_buf = torch.zeros(sizes[self.rank], dtype=dtype, device="npu:0")
        infiniccl.reduce_scatterv(send_buf, recv_buf, sizes, infiniccl.CCLOP.SUM, self.comm)
        torch.npu.synchronize()
        return {"recv": recv_buf.cpu()}

    def test_p2p(self, peer_rank, is_sender, dtype, size):
        val = 88.8
        if is_sender:
            tensor = torch.full((size,), val, dtype=dtype, device="npu:0")
            infiniccl.send(tensor, peer_rank, self.comm)
            return {"data": tensor.cpu()}
        else:
            tensor = torch.zeros(size, dtype=dtype, device="npu:0")
            infiniccl.recv(tensor, peer_rank, self.comm)
            torch.npu.synchronize()
            return {"data": tensor.cpu()}
    

    # --- 9. Group Start/End (算子组测试) ---
    def test_group_ops(self, size=1024):
        # 准备两个不同的张量
        t1 = torch.full((size,), 1.0, device="npu:0")
        t2 = torch.full((size,), 2.0, device="npu:0")
        out1 = torch.zeros_like(t1)
        out2 = torch.zeros_like(t2)

        # 开启组任务：这两个 AllReduce 理论上会被底层合并或并行下发
        infiniccl.group_start()
        infiniccl.all_reduce(t1, out1, op=infiniccl.CCLOP.SUM, comm=self.comm)
        infiniccl.all_reduce(t2, out2, op=infiniccl.CCLOP.SUM, comm=self.comm)
        infiniccl.group_end()

        torch.npu.synchronize()
        return {"out1": out1.cpu(), "out2": out2.cpu()}

    # --- 10. Comm Window Registration (内存注册测试) ---
    def test_window_lifecycle(self, size_mb=10):
        # 创建一个大张量
        tensor = torch.zeros((size_mb * 1024 * 1024 // 4,), dtype=torch.float32, device="npu:0")
        
        # A. 测试普通注册
        win_handle = infiniccl.register_comm_window(tensor, self.comm)
        if not win_handle:
            raise RuntimeError(f"Rank {self.rank}: Window registration failed (returned NULL)")
            
        # B. 测试解注册
        infiniccl.deregister_comm_window(win_handle, self.comm)
        
        # C. 测试 Raw 原始指针注册
        ptr = tensor.data_ptr()
        size_bytes = tensor.numel() * tensor.element_size()
        win_handle_raw = infiniccl.register_comm_window_raw(ptr, size_bytes, self.comm)
        
        if not win_handle_raw:
            raise RuntimeError(f"Rank {self.rank}: Raw Window registration failed")
            
        infiniccl.deregister_comm_window(win_handle_raw, self.comm)
        
        return True

# --- 2. Pytest 运行环境 ---

@pytest.fixture(scope="session")
def workers_env():
    num_workers = 4 
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    # 基础环境配置
    base_env = {
        "PYTHONPATH": f"{script_dir}:{project_root}:{os.environ.get('PYTHONPATH', '')}",
        "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0"
    }
    
    ray.init(ignore_reinit_error=True, runtime_env={"working_dir": project_root, "env_vars": base_env})
    
    import torch_npu
    torch.npu.set_device(0)
    uid = infiniccl.get_unique_id(infiniccl.DEVICE.ASCEND)
    raw_id = ctypes.string_at(ctypes.addressof(uid), 4108)
    
    # 【核心修复】：为每个 Worker 注入独立的环境变量
    workers = []
    for i in range(num_workers):
        # 这一步非常关键：在启动 Actor 时强行指定它只看第 i 张卡
        specific_env = {
            "ASCEND_VISIBLE_DEVICES": str(i),
            "ASCEND_RT_VISIBLE_DEVICES": str(i)
        }
        w = Worker.options(runtime_env={"env_vars": specific_env}).remote(i, num_workers, raw_id)
        workers.append(w)
    
    # 屏障同步
    ray.get([w.test_all_reduce.remote(torch.float32, 128) for w in workers])
    
    yield workers, num_workers
    ray.shutdown()
# --- 3. 最终测试用例（确保无重名） ---

def get_tol(dtype):
    return (1e-4, 1e-4) if dtype == torch.float32 else (8e-2, 8e-2)

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_reduce_logic(workers_env, dtype):
    workers, _ = workers_env
    res = ray.get([w.test_all_reduce.remote(dtype, 1024*1024) for w in workers])
    expected = torch.sum(torch.stack([r["send"] for r in res]), dim=0)
    atol, rtol = get_tol(dtype)
    for r in res:
        torch.testing.assert_close(r["recv"], expected, atol=atol, rtol=rtol, equal_nan=False)
    print(f"\n[PASS] AllReduce {dtype}")

def test_all_gather_logic(workers_env):
    workers, _ = workers_env
    res = ray.get([w.test_all_gather.remote(torch.float32, 1024) for w in workers])
    expected = torch.cat([r["send"] for r in res], dim=0)
    for r in res: torch.testing.assert_close(r["recv"], expected)
    print(f"\n[PASS] AllGather")

def test_broadcast_logic(workers_env):
    workers, _ = workers_env
    root = 2
    res = ray.get([w.test_broadcast.remote(root, 1024) for w in workers])
    for r in res: torch.testing.assert_close(r, torch.full((1024,), 12.5))
    print(f"\n[PASS] Broadcast")

def test_p2p_logic(workers_env):
    workers, _ = workers_env
    src, dst = 0, 3
    tasks = [workers[src].test_p2p.remote(dst, True, torch.float32, 512), 
             workers[dst].test_p2p.remote(src, False, torch.float32, 512)]
    res = ray.get(tasks)
    torch.testing.assert_close(res[0]["data"], res[1]["data"])
    print(f"\n[PASS] P2P")

def test_v_ops_logic(workers_env):
    workers, world_size = workers_env
    # 同时测试 Gatherv 和 Scatterv
    sizes = [100, 200, 300, 400]
    # Gatherv
    res_g = ray.get([w.test_all_gatherv.remote(sizes, torch.float32) for w in workers])
    expected_g = torch.cat([torch.full((s,), float(i)) for i, s in enumerate(sizes)])
    for r in res_g: torch.testing.assert_close(r["recv"], expected_g)
    # Scatterv
    res_s = ray.get([w.test_reduce_scatterv.remote(sizes, torch.float32) for w in workers])
    for i in range(world_size): 
        torch.testing.assert_close(res_s[i]["recv"], torch.full((sizes[i],), float(world_size)))
    print(f"\n[PASS] V-Ops (Gatherv/Scatterv)")

# [测试 8] 验证算子组功能
def test_op_group_logic(workers_env):
    workers, world_size = workers_env
    res_list = ray.get([w.test_group_ops.remote() for w in workers])
    
    # 验证：Rank 各发 1.0 和 2.0，4卡 SUM 后应为 4.0 和 8.0
    for r in res_list:
        torch.testing.assert_close(r["out1"], torch.full_like(r["out1"], float(world_size)))
        torch.testing.assert_close(r["out2"], torch.full_like(r["out2"], float(world_size * 2.0)))
    print(f"\n[PASS] Group Operations (Overlapped AllReduce)")

# [测试 9] 验证通信窗口注册生命周期
def test_op_window_logic(workers_env):
    workers, _ = workers_env
    # 这是一个功能性验证，如果不崩溃且返回有效句柄则代表通过
    results = ray.get([w.test_window_lifecycle.remote() for w in workers])
    assert all(results)
    print(f"\n[PASS] Comm Window Lifecycle (Register/Deregister)")