import torch
from infiniccl.communicator import InfiniCommunicator
from vllm.distributed.parallel_state import GroupCoordinator

# 备份原方法
_orig_reduce = GroupCoordinator.all_reduce
_orig_gather = GroupCoordinator.all_gather
_infini_comm = None

def get_comm(coord, tensor):
    global _infini_comm
    if _infini_comm is None:
        try:
            # 脱壳获取原生 ProcessGroup 并初始化
            real_pg = getattr(coord, "device_group", coord)
            _infini_comm = InfiniCommunicator(group=real_pg, device=tensor.device)
            print(f"🚀 [InfiniCCL] 接管成功 (Rank {getattr(coord, 'rank', '?')})")
        except Exception as e:
            print(f"⚠️ [InfiniCCL] 初始化失败，回退原生后端: {e}")
            _infini_comm = "FALLBACK"
    return _infini_comm

def hijacked_all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    comm = get_comm(self, input_)
    if isinstance(comm, InfiniCommunicator):
        return comm.all_reduce(input_)
    return _orig_reduce(self, input_)

def hijacked_all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    comm = get_comm(self, input_)
    if isinstance(comm, InfiniCommunicator):
        return comm.all_gather_vllm(input_, dim)
    return _orig_gather(self, input_, dim)

# 精准替换
GroupCoordinator.all_reduce = hijacked_all_reduce
GroupCoordinator.all_gather = hijacked_all_gather

print("🔥 [InfiniCCL] 拦截器已挂载")