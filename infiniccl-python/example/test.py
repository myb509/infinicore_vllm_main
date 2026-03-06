import infiniccl
import click
import torch
import threading
import traceback
import time  # 新增：用于调试计时


# # def test_all_reduce(comm, rank, world_size, device_ids, op):
# #     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
# #     send_tensor = torch.randn(10, dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
# #     recv_tensor = torch.zeros_like(send_tensor, device='cuda:{}'.format(device_ids[rank]))
# #     if op == infiniccl.CCLOP.MAX:
# #         print("local max:", send_tensor.max().item())
# #     elif op == infiniccl.CCLOP.MIN:
# #         print("local min:", send_tensor.min().item())
# #     elif op == infiniccl.CCLOP.SUM:
# #         print("local sum:", send_tensor.sum().item())
# #     infiniccl.all_reduce(send_tensor, recv_tensor, op=op, comm=comm)

# #     if rank == 0:
# #         if op == infiniccl.CCLOP.MAX:
# #             print("global max:", recv_tensor.max().item())
# #         elif op == infiniccl.CCLOP.MIN:
# #             print("global min:", recv_tensor.min().item())
# #         elif op == infiniccl.CCLOP.SUM:
# #             print("global sum:", recv_tensor.sum().item())


# # def main():
# #     threads = []
# #     max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
# #     comms = infiniccl.comm_init_all(device_type=infiniccl.DEVICE.NVIDIA, device_ids=list(range(max_gpus)))
# #     for op in [infiniccl.CCLOP.MAX, infiniccl.CCLOP.MIN, infiniccl.CCLOP.SUM]:
# #         print("=" * 60)
# #         print(f"test all reduce op {op}")
# #         for rank in range(max_gpus):
# #             thread = threading.Thread(target=test_all_reduce, args=(comms[rank], rank, max_gpus, list(range(max_gpus)), op))
# #             threads.append(thread)
# #             thread.start()

# #         for thread in threads:
# #             thread.join()

        
# # if __name__ == "__main__":
# #     main()


# import infiniccl
# import click
# import torch
# import threading

# def test_all_gather(comm, rank, world_size, device_ids):
#     # 保持和原代码一致的设备设置逻辑
#     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
#     # 每个rank生成固定长度的tensor（值为rank，方便区分）
#     send_tensor = torch.full((5,), fill_value=rank, dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
#     # 接收tensor长度 = 单rank长度 * 总rank数（聚合所有rank的结果）
#     recv_tensor = torch.zeros((5 * world_size,), dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
    
#     # 打印本地tensor（仿照原代码的local max/min/sum风格）
#     print(f"local tensor (rank {rank}): {send_tensor.cpu().tolist()}")
    
#     # 执行all_gather算子（核心替换）
#     infiniccl.all_gather(send_tensor, recv_tensor, comm=comm)

#     # 仅rank 0打印全局聚合结果（仿照原代码rank 0打印global结果的逻辑）
#     if rank == 0:
#         print(f"gathered tensor (root 0): {recv_tensor.cpu().tolist()}")

# def test_reduce_scatter(comm, rank, world_size, device_ids):
#     # 保持和原代码一致的设备设置逻辑
#     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
#     # reduce_scatter：send_tensor长度 = 单rank接收长度 * 总rank数（归约后分散）
#     send_tensor = torch.full((5 * world_size,), fill_value=rank, dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
#     # recv_tensor长度 = 固定5（每个rank接收的长度）
#     recv_tensor = torch.zeros((5,), dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
    
#     # 打印本地tensor sum（仿照原代码local max/min/sum风格）
#     print(f"local send tensor sum (rank {rank}): {send_tensor.sum().item()}")
    
#     # 执行reduce_scatter算子（核心替换，指定SUM归约，和all_reduce op风格一致）
#     infiniccl.reduce_scatter(send_tensor, recv_tensor, op=infiniccl.CCLOP.SUM, comm=comm)

#     # 仿照原代码rank 0打印全局结果的逻辑，每个rank打印接收结果，rank 0额外标注
#     print(f"received tensor sum (rank {rank}): {recv_tensor.sum().item()}")
#     if rank == 0:
#         print(f"reduce_scatter result (root 0): {recv_tensor.cpu().tolist()}")

# def test_reduce(comm, rank, world_size, device_ids):
#     # 保持和原代码一致的设备设置逻辑
#     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
#     # reduce：每个rank的send_tensor是固定长度5（归约的源数据）
#     send_tensor = torch.full((5,), fill_value=rank, dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
#     # recv_tensor：仅root rank（0）有归约结果，其他rank初始化为空即可
#     recv_tensor = torch.zeros_like(send_tensor, device='cuda:{}'.format(device_ids[rank]))
    
#     # 打印本地tensor sum（仿照原代码风格）
#     print(f"local tensor sum (rank {rank}): {send_tensor.sum().item()}")
    
#     # 执行reduce算子（核心：指定root=0，SUM归约，和all_reduce op风格一致）
#     infiniccl.reduce(send_tensor, recv_tensor, op=infiniccl.CCLOP.SUM, root=0, comm=comm)

#     # 仅root rank（0）打印归约结果（符合原代码"rank 0打印全局结果"的逻辑）
#     if rank == 0:
#         print(f"reduced tensor (root 0): {recv_tensor.cpu().tolist()}")
#         print(f"reduced tensor sum (root 0): {recv_tensor.sum().item()}")
#     else:
#         # 非root rank打印提示（保持输出风格统一）
#         print(f"non-root rank {rank}: no reduced result (only root 0 has data)")

# def test_broadcast(comm, rank, world_size, device_ids):
#     # 保持和原代码一致的设备设置逻辑
#     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
#     # broadcast核心：root rank（0）生成测试数据，其他rank初始化为空tensor
#     root_rank = 0
#     if rank == root_rank:
#         # root rank：生成有意义的测试数据（固定值1.1/2.2/3.3/4.4/5.5，方便验证）
#         send_tensor = torch.tensor([1.1, 2.2, 3.3, 4.4, 5.5], dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
#         print(f"broadcast send tensor (root {root_rank}): {send_tensor.cpu().tolist()}")
#         # broadcast的tensor是“输入输出一体”（root的tensor不变，其他rank接收数据）
#         tensor = send_tensor
#     else:
#         # 非root rank：初始化空tensor，用于接收广播数据
#         tensor = torch.zeros((5,), dtype=torch.float32, device='cuda:{}'.format(device_ids[rank]))
#         print(f"init empty tensor (rank {rank}): {tensor.cpu().tolist()}")
    
#     # 执行broadcast算子（核心：指定root=0，和reduce的root风格一致）
#     infiniccl.broadcast(tensor, root_rank, comm)

#     # 所有rank打印接收/最终结果（仿照原代码“rank 0标注”的逻辑）
#     print(f"broadcasted tensor (rank {rank}): {tensor.cpu().tolist()}")
#     if rank == root_rank:
#         print(f"broadcast verify (root {root_rank}): data unchanged ✔️")

# def test_send_recv(comm, rank, world_size, device_ids):
#     # 保持和原代码一致的设备设置逻辑
#     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
#     device = torch.device(f"cuda:{device_ids[rank]}")
    
#     # Send/Recv 配对规则：rank0 发送 → rank1 接收（2卡环境）
#     send_rank = 0
#     recv_rank = 1
#     tensor_size = 5  # 和其他测试保持一致的张量长度
    
#     try:
#         # 1. 发送方（rank0）逻辑
#         if rank == send_rank:
#             # 创建发送张量（有意义的测试数据）
#             send_tensor = torch.tensor([6.6, 7.7, 8.8, 9.9, 10.0], dtype=torch.float32, device=device)
#             print(f"\nsend tensor (rank {send_rank}): {send_tensor.cpu().tolist()}")
            
#             # 适配comm.rank/get_rank()（和broadcast保持一致）
#             comm.rank = rank
#             if not hasattr(comm, 'get_rank'):
#                 comm.get_rank = lambda: rank
            
#             # 执行send：发送给rank1（参数顺序适配infiniccl）
#             print(f"rank {send_rank} sending data to rank {recv_rank}...")
#             infiniccl.send(send_tensor, recv_rank, comm)
#             print(f"rank {send_rank} send success ✔️")
        
#         # 2. 接收方（rank1）逻辑
#         elif rank == recv_rank:
#             # 创建空接收张量
#             recv_tensor = torch.zeros((tensor_size,), dtype=torch.float32, device=device)
#             print(f"\ninit empty recv tensor (rank {recv_rank}): {recv_tensor.cpu().tolist()}")
            
#             # 适配comm.rank/get_rank()
#             comm.rank = rank
#             if not hasattr(comm, 'get_rank'):
#                 comm.get_rank = lambda: rank
            
#             # 执行recv：从rank0接收（参数顺序适配infiniccl）
#             print(f"rank {recv_rank} waiting data from rank {send_rank}...")
#             infiniccl.recv(recv_tensor, send_rank, comm)
#             print(f"rank {recv_rank} recv success ✔️")
#             print(f"received tensor (rank {recv_rank}): {recv_tensor.cpu().tolist()}")
        
#         # 3. 其他rank（若有）：无操作
#         else:
#             print(f"\nrank {rank}: no send/recv operation (only rank{send_rank}→rank{recv_rank})")
    
#     except Exception as e:
#         print(f"\n❌ rank {rank} send/recv failed: {e}")


# def test_all_gatherv(comm, rank, world_size, device_ids):
#     # 保持和原代码一致的设备设置逻辑
#     infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
#     device = torch.device(f"cuda:{device_ids[rank]}")
    
#     # all_gatherv 核心配置：不同rank的张量长度（体现"v"可变长度特性）
#     # rank0: size=3，rank1: size=5 → sum=8（recv_tensor总长度）
#     sizes = [3, 5]  
#     total_size = sum(sizes)
    
#     try:
#         # 1. 适配comm.rank/get_rank()（和其他测试函数保持一致）
#         comm.rank = rank
#         if not hasattr(comm, 'get_rank'):
#             comm.get_rank = lambda: rank
        
#         # 2. 构造每个rank的发送张量（不同长度）
#         if rank == 0:
#             # rank0：长度3的测试张量
#             send_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
#             print(f"\nsend tensor (rank {rank}): {send_tensor.cpu().tolist()} (size={sizes[rank]})")
#         elif rank == 1:
#             # rank1：长度5的测试张量
#             send_tensor = torch.tensor([4.0, 5.0, 6.0, 7.0, 8.0], dtype=torch.float32, device=device)
#             print(f"\nsend tensor (rank {rank}): {send_tensor.cpu().tolist()} (size={sizes[rank]})")
#         else:
#             # 其他rank（若有）：空张量
#             send_tensor = torch.empty(0, dtype=torch.float32, device=device)
#             print(f"\nsend tensor (rank {rank}): empty (size=0)")
        
#         # 3. 构造接收张量（总长度=sum(sizes)，初始全0）
#         recv_tensor = torch.zeros((total_size,), dtype=torch.float32, device=device)
#         print(f"init recv tensor (rank {rank}): {recv_tensor.cpu().tolist()} (total_size={total_size})")
        
#         # 4. 执行all_gatherv（核心调用）
#         print(f"rank {rank} executing all_gatherv...")
#         infiniccl.all_gatherv(
#             send_tensor=send_tensor,
#             recv_tensor=recv_tensor,
#             sizes=sizes,
#             comm=comm,
#             stream=None  # 使用自动创建的stream
#         )
#         torch.cuda.synchronize()  # 关键：等待所有GPU操作完成
        
#         # 5. 打印最终聚合结果
#         print(f"all_gatherv success (rank {rank}) ✔️")
#         print(f"final recv tensor (rank {rank}): {recv_tensor.cpu().tolist()}")
        
#         # 6. 验证结果（可选：检查聚合是否正确）
#         expected_tensor = torch.tensor([1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0], device=device)
#         if torch.allclose(recv_tensor, expected_tensor):
#             print(f"result verify (rank {rank}): correct ✔️")
#         else:
#             print(f"result verify (rank {rank}): incorrect ❌")
    
#     except Exception as e:
#         print(f"\n❌ rank {rank} all_gatherv failed: {e}")
#         import traceback
#         traceback.print_exc()  # 打印详细报错栈，方便调试

def test_reduce_scatterv(comm, rank, world_size, device_ids):
    # 保持和原代码一致的设备设置逻辑
    infiniccl.set_device(device_type=infiniccl.DEVICE.NVIDIA, device_id=device_ids[rank])
    device = torch.device(f"cuda:{device_ids[rank]}")
    
    # reduce_scatterv 核心配置：可变长度
    sizes = [3, 5]  
    total_size = sum(sizes)
    
    try:
        # 1. 适配comm.rank/get_rank()
        comm.rank = rank
        if not hasattr(comm, 'get_rank'):
            comm.get_rank = lambda: rank
        print(f"[DEBUG rank{rank}] comm rank绑定完成: {comm.get_rank()}")
        
        # 2. 构造发送/接收张量
        send_tensor = torch.tensor([rank*10 + i for i in range(total_size)], 
                                   dtype=torch.float32, device=device)
        print(f"\nsend tensor (rank {rank}): {send_tensor.cpu().tolist()} (total_size={total_size})")
        
        recv_tensor = torch.zeros((sizes[rank],), dtype=torch.float32, device=device)
        print(f"init recv tensor (rank {rank}): {recv_tensor.cpu().tolist()} (size={sizes[rank]})")
        
        # 3. 执行reduce_scatterv
        print(f"[DEBUG rank{rank}] 开始执行reduce_scatterv...")
        infiniccl.reduce_scatterv(
            send_tensor=send_tensor,
            recv_tensor=recv_tensor,
            sizes=sizes,
            op=infiniccl.CCLOP.SUM,
            comm=comm,
            stream=None  # 明确传None，由底层创建stream
        )
        
        # ========== 修复核心：去掉stream引用，简化同步逻辑 ==========
        print(f"[DEBUG rank{rank}] 开始同步GPU操作...")
        # 仅保留全局CUDA同步（底层已做stream同步，测试层无需重复）
        torch.cuda.synchronize(device=device)
        time.sleep(0.1)  # 微小延迟，确保操作完成
        
        # 4. 打印结果
        print(f"reduce_scatterv success (rank {rank}) ✔️")
        print(f"final recv tensor (rank {rank}): {recv_tensor.cpu().tolist()}")
        print(f"received tensor sum (rank {rank}): {recv_tensor.sum().item()}")
        
        # 5. 验证结果
        expected = [10.0, 12.0, 14.0] if rank == 0 else [16.0, 18.0, 20.0, 22.0, 24.0]
        expected_tensor = torch.tensor(expected, device=device)
        if torch.allclose(recv_tensor, expected_tensor):
            print(f"result verify (rank {rank}): correct ✔️")
        else:
            print(f"result verify (rank {rank}): incorrect ❌")
    
    except Exception as e:
        print(f"\n❌ rank {rank} reduce_scatterv failed: {e}")
        traceback.print_exc()
        # 异常时清理GPU资源
        torch.cuda.empty_cache()


# # def main():
# #     max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
# #     if max_gpus == 0:
# #         print("❌ 未识别到NVIDIA GPU，检查CUDA/infiniccl编译配置")
# #         # 可选：手动指定device_ids（如果知道GPU编号，比如0,1）
# #         # max_gpus = 2
# #         # device_ids = [0,1]
# #         return
# #     threads = []
# #     # 保持和原代码一致的初始化逻辑
# #     max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
# #     comms = infiniccl.comm_init_all(device_type=infiniccl.DEVICE.NVIDIA, device_ids=list(range(max_gpus)))
    
# #     # 仿照原代码的打印分隔符风格
# #     print("=" * 60)
# #     print("test broadcast")
    
# #     # 保持和原代码一致的线程创建逻辑
# #     for rank in range(max_gpus):
# #         # 去掉op参数（all_gather无需op），其余参数和原代码一致
# #         thread = threading.Thread(target=test_reduce, args=(comms[rank], rank, max_gpus, list(range(max_gpus))))
# #         threads.append(thread)
# #         thread.start()

# #     # 等待所有线程结束（和原代码一致）
# #     for thread in threads:
# #         thread.join()
# # def main():
# #     # 保持和原代码一致的初始化逻辑
# #     max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
# #     if max_gpus == 0:
# #         print("❌ 未识别到NVIDIA GPU")
# #         return
# #     device_ids = list(range(max_gpus))
    
# #     # 初始化通信器
# #     comms = infiniccl.comm_init_all(device_type=infiniccl.DEVICE.NVIDIA, device_ids=device_ids)
# #     if not comms:
# #         print("❌ comm_init_all返回空列表")
# #         return
    
# #     # ========== 测试send/recv（替换原有测试调用） ==========
# #     print("=" * 60)
# #     print("test send/recv (rank0 → rank1)")
    
# #     # 保持和原代码一致的线程创建逻辑
# #     threads = []
# #     for rank in range(max_gpus):
# #         if rank >= len(comms):
# #             print(f"❌ rank {rank}: comm not found in comms")
# #             continue
# #         # 启动send/recv测试线程
# #         thread = threading.Thread(target=test_send_recv, args=(comms[rank], rank, max_gpus, device_ids))
# #         threads.append(thread)
# #         thread.start()
    
# #     # 等待线程结束（增加超时，避免死锁）
# #     for thread in threads:
# #         thread.join(timeout=10)  # 10秒超时，防止send/recv配对失败导致死锁

# # def main():
# #     # 保持和原代码一致的初始化逻辑
# #     max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
# #     if max_gpus == 0:
# #         print("❌ 未识别到NVIDIA GPU")
# #         return
# #     # 限制为2卡（适配sizes=[3,5]的测试场景）
# #     if max_gpus > 2:
# #         max_gpus = 2
# #     device_ids = list(range(max_gpus))
    
# #     # 初始化通信器
# #     comms = infiniccl.comm_init_all(device_type=infiniccl.DEVICE.NVIDIA, device_ids=device_ids)
# #     if not comms:
# #         print("❌ comm_init_all返回空列表")
# #         return
    
# #     # ========== 测试all_gatherv（替换原有测试调用） ==========
# #     print("=" * 60)
# #     print("test all_gatherv (variable length: rank0=3, rank1=5)")
    
# #     # 保持和原代码一致的线程创建逻辑
# #     threads = []
# #     for rank in range(max_gpus):
# #         if rank >= len(comms):
# #             print(f"❌ rank {rank}: comm not found in comms")
# #             continue
# #         # 启动all_gatherv测试线程
# #         thread = threading.Thread(target=test_all_gatherv, args=(comms[rank], rank, max_gpus, device_ids))
# #         threads.append(thread)
# #         thread.start()
    
# #     # 等待线程结束（增加超时，避免死锁）
# #     for thread in threads:
# #         thread.join(timeout=15)  # 15秒超时（all_gatherv多轮broadcast，超时稍长）

# # if __name__ == "__main__":
# #     main()

def main():
    max_gpus = infiniccl.get_device_count(infiniccl.DEVICE.NVIDIA)
    if max_gpus == 0:
        print("❌ 未识别到NVIDIA GPU")
        return
    if max_gpus > 2:
        max_gpus = 2
    device_ids = list(range(max_gpus))
    
    # 初始化通信器（增加异常捕获和调试）
    try:
        comms = infiniccl.comm_init_all(device_type=infiniccl.DEVICE.NVIDIA, device_ids=device_ids)
        print(f"[DEBUG] 通信器初始化完成，共{len(comms)}个comm")
    except Exception as e:
        print(f"❌ comm_init_all初始化失败: {e}")
        traceback.print_exc()
        return
    
    if not comms:
        print("❌ comm_init_all返回空列表")
        return
    
    # 测试reduce_scatterv
    print("=" * 60)
    print("test reduce_scatterv (variable length: rank0=3, rank1=5)")
    
    # ========== 修复点4：线程创建时记录rank，解决变量作用域问题 ==========
    threads = []
    thread_info = []  # 存储 (thread, rank) 对应关系
    for rank in range(max_gpus):
        if rank >= len(comms):
            print(f"❌ rank {rank}: comm not found in comms")
            continue
        print(f"[DEBUG] 启动rank{rank}的测试线程...")
        thread = threading.Thread(
            target=test_reduce_scatterv, 
            args=(comms[rank], rank, max_gpus, device_ids),
            name=f"rank{rank}_thread"  # 给线程命名，方便调试
        )
        threads.append(thread)
        thread_info.append((thread, rank))  # 保存线程和rank的对应关系
        thread.start()
        time.sleep(0.2)  # 错开线程启动时间，避免GPU资源竞争
    
    # ========== 修复点5：正确匹配线程和rank，解决超时提示rank错误问题 ==========
    print("\n[DEBUG] 等待所有测试线程结束...")
    for thread, rank in thread_info:
        # 延长超时时间到20秒（reduce_scatterv需要多卡通信，时间稍长）
        thread.join(timeout=20)
        if thread.is_alive():
            print(f"❌ 线程{thread.name}（rank{rank}）超时未结束！可能死锁原因：")
            print(f"  - 1. rank{rank}的GPU通信未完成")
            print(f"  - 2. reduce_scatterv内部同步不充分")
            print(f"  - 3. 通信器rank绑定错误")
            # 强制终止线程（兜底）
            # 注意：Python无法强制终止线程，此处仅打印提示并清理资源
            torch.cuda.empty_cache()
        else:
            print(f"[DEBUG] 线程{thread.name}（rank{rank}）正常结束 ✔️")

    print("\n" + "=" * 60)
    print("reduce_scatterv测试执行完成")
    # 最终清理GPU资源
    torch.cuda.empty_cache()


if __name__ == "__main__":
    # 初始化runtime（增加调试）
    try:
        print("[DEBUG] 初始化infiniccl runtime...")
        infiniccl.init_runtime()
        main()
    except Exception as e:
        print(f"\n❌ main函数执行失败: {e}")
        traceback.print_exc()
    finally:
        # 确保资源清理
        try:
            infiniccl.finalize_runtime()
            torch.cuda.empty_cache()
            print("[DEBUG] infiniccl runtime已清理，GPU缓存已释放")
        except:
            pass