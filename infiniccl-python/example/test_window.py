import infiniccl
import torch
import threading
import traceback
import time
from infiniccl.infini_enum import CCLOP, DEVICE
from infiniccl.ccl import (
    register_comm_window,
    register_comm_window_raw,
    deregister_comm_window,
    set_device
)


def test_register_deregister_comm_window(comm, rank, world_size, device_ids):
    """
    测试 register_comm_window/register_comm_window_raw/deregister_comm_window 完整流程
    覆盖：
    1. 基于Tensor的通信窗口注册
    2. 基于原始指针的通信窗口注册
    3. 通信窗口注销
    """
    # 保持和原测试文件一致的设备设置逻辑
    try:
        # 1. 设备绑定（和test_reduce_scatterv完全对齐）
        set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
        torch.cuda.set_device(device_ids[rank])
        device = torch.device(f"cuda:{device_ids[rank]}")
        print(f"\n[rank{rank}] 设备绑定完成: cuda:{device_ids[rank]}")

        # 2. 适配comm.rank/get_rank()（和原测试逻辑一致）
        comm.rank = rank
        if not hasattr(comm, 'get_rank'):
            comm.get_rank = lambda: rank
        print(f"[rank{rank}] comm rank绑定完成: {comm.get_rank()}")

        # 3. 构造测试Tensor（固定大小，方便验证）
        tensor_size = 1024  # 1KB测试数据（可根据需要调整）
        test_tensor = torch.randn(tensor_size, dtype=torch.float32, device=device)
        test_tensor = test_tensor.contiguous()  # 确保连续（和注册函数逻辑一致）
        print(f"[rank{rank}] 构造测试Tensor: shape={test_tensor.shape}, dtype={test_tensor.dtype}, device={test_tensor.device}")
        print(f"[rank{rank}] Tensor ptr: 0x{test_tensor.data_ptr():x}, size: {test_tensor.numel() * test_tensor.element_size()} bytes")

        # ========== 测试1：register_comm_window（基于Tensor） ==========
        print(f"\n[rank{rank}] 开始测试 register_comm_window（基于Tensor）...")
        start_time = time.time()
        # 执行注册
        window1 = register_comm_window(test_tensor, comm)
        end_time = time.time()
        # 校验注册结果（非None/非0视为有效）
        if window1 and window1 != 0:
            print(f"[rank{rank}] register_comm_window 成功 ✔️")
            print(f"[rank{rank}] 窗口句柄: {window1}, 耗时: {end_time - start_time:.4f}s")
        else:
            print(f"[rank{rank}] register_comm_window 失败 ❌（返回无效窗口句柄: {window1}）")
            raise RuntimeError(f"Invalid window handle from register_comm_window: {window1}")

        # ========== 测试2：register_comm_window_raw（基于原始指针） ==========
        print(f"\n[rank{rank}] 开始测试 register_comm_window_raw（基于原始指针）...")
        # 获取Tensor的原始指针和大小（和注册函数入参对齐）
        tensor_ptr = test_tensor.data_ptr()
        tensor_byte_size = test_tensor.numel() * test_tensor.element_size()
        start_time = time.time()
        # 执行原始指针注册
        window2 = register_comm_window_raw(tensor_ptr, tensor_byte_size, comm)
        end_time = time.time()
        # 校验注册结果
        if window2 and window2 != 0:
            print(f"[rank{rank}] register_comm_window_raw 成功 ✔️")
            print(f"[rank{rank}] 窗口句柄: {window2}, 耗时: {end_time - start_time:.4f}s")
        else:
            print(f"[rank{rank}] register_comm_window_raw 失败 ❌（返回无效窗口句柄: {window2}）")
            raise RuntimeError(f"Invalid window handle from register_comm_window_raw: {window2}")

        # ========== 测试3：deregister_comm_window（注销窗口） ==========
        print(f"\n[rank{rank}] 开始测试 deregister_comm_window...")
        # 注销第一个窗口（基于Tensor）
        start_time = time.time()
        deregister_comm_window(window1, comm)
        end_time = time.time()
        print(f"[rank{rank}] 注销窗口1（Tensor）成功 ✔️, 耗时: {end_time - start_time:.4f}s")

        # 注销第二个窗口（基于原始指针）
        start_time = time.time()
        deregister_comm_window(window2, comm)
        end_time = time.time()
        print(f"[rank{rank}] 注销窗口2（原始指针）成功 ✔️, 耗时: {end_time - start_time:.4f}s")

        # ========== 最终验证 ==========
        print(f"\n[rank{rank}] 所有测试完成 ✅")
        print(f"[rank{rank}] 测试总结:")
        print(f"  - 基于Tensor注册窗口: 成功")
        print(f"  - 基于原始指针注册窗口: 成功")
        print(f"  - 窗口注销: 成功")

    except Exception as e:
        print(f"\n❌ rank{rank} 测试失败: {e}")
        traceback.print_exc()
        # 异常时清理GPU资源
        torch.cuda.empty_cache()


def main():
    # 保持和原测试文件一致的初始化逻辑（适配test_reduce_scatterv的main结构）
    print("[DEBUG] 初始化infiniccl runtime...")
    infiniccl.init_runtime()

    # GPU配置（限制2卡，和原测试一致）
    max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
    if max_gpus == 0:
        print("❌ 未识别到NVIDIA GPU")
        return
    max_gpus = 2 if max_gpus > 2 else max_gpus
    device_ids = list(range(max_gpus))
    print(f"[DEBUG] GPU配置: device_ids={device_ids}")

    # 初始化通信器（和原测试一致）
    try:
        comms = infiniccl.comm_init_all(device_type=infiniccl.DEVICE.NVIDIA, device_ids=device_ids)
        print(f"[DEBUG] 通信器初始化完成，共{len(comms)}个")
    except Exception as e:
        print(f"❌ 通信器初始化失败: {e}")
        traceback.print_exc()
        return

    if not comms:
        print("❌ comm_init_all返回空列表")
        return

    # ========== 测试注册/注销通信窗口（替换原有测试调用） ==========
    print("=" * 60)
    print("test register_comm_window / register_comm_window_raw / deregister_comm_window")
    print("=" * 60)

    # 保持和原测试一致的线程创建逻辑
    threads = []
    thread_info = []  # 存储(thread, rank)，解决变量作用域问题
    for rank in range(max_gpus):
        if rank >= len(comms):
            print(f"❌ rank {rank}: comm not found in comms")
            continue
        print(f"[DEBUG] 启动rank{rank}的测试线程...")
        thread = threading.Thread(
            target=test_register_deregister_comm_window,
            args=(comms[rank], rank, max_gpus, device_ids),
            name=f"rank{rank}_thread"
        )
        threads.append(thread)
        thread_info.append((thread, rank))
        thread.start()
        time.sleep(0.1)  # 错开线程启动，避免GPU资源竞争

    # 等待线程结束（增加超时，和原测试一致）
    print("\n[DEBUG] 等待所有测试线程结束...")
    for thread, rank in thread_info:
        thread.join(timeout=10)  # 10秒超时（注册/注销操作耗时短）
        if thread.is_alive():
            print(f"❌ 线程{thread.name}（rank{rank}）超时未结束！")
        else:
            print(f"[DEBUG] 线程{thread.name}（rank{rank}）正常结束 ✔️")

    # ========== 修复点：移除不存在的finalize_runtime，仅保留GPU清理 ==========
    # infiniccl.finalize_runtime()  # 该函数不存在，删除此行
    torch.cuda.empty_cache()  # 仅保留GPU资源清理
    print("\n" + "=" * 60)
    print("register/deregister comm window 测试执行完成")


if __name__ == "__main__":
    main()