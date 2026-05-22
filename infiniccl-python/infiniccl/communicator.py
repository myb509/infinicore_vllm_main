import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
try:
    from vllm.utils.torch_utils import current_stream
except ImportError:
    import torch
    def current_stream(*args, **kwargs):
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.npu.current_stream()
        if hasattr(torch, "musa") and torch.musa.is_available():
            return torch.musa.current_stream()
        if hasattr(torch, "mlu") and torch.mlu.is_available():
            return torch.mlu.current_stream()
        return torch.cuda.current_stream()

import infiniccl.ccl as ccl

# 与 ccl.py 保持同一套设备探测，避免 MUSA 被误判为 NVIDIA
_CURR_DEVICE = ccl.current_device_enum
_DEV_STR = ccl.dev_prefix
_torch_backend = ccl.torch_backend

logger = init_logger(__name__)

_OP_MAP = {
    ReduceOp.SUM: ccl.CCLOP.SUM,
    ReduceOp.PRODUCT: ccl.CCLOP.PROD,
    ReduceOp.MAX: ccl.CCLOP.MAX,
    ReduceOp.MIN: ccl.CCLOP.MIN,
    ReduceOp.AVG: ccl.CCLOP.AVG,
}

class InfiniCommunicator:
    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: int | str | torch.device,
        library_path: str | None = None,
    ):
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            # assert dist.get_backend(group) != dist.Backend.NCCL, (
            #     "PyNcclCommunicator should be attached to a non-NCCL group."
            # )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1 or getattr(envs, 'VLLM_DISABLE_PYNCCL', False):
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False

        if self.rank == 0:
            # get the unique id from infiniccl
            self.unique_id = ccl.get_unique_id(_CURR_DEVICE)
            banner = """
*********************************************************
*                                                       *
*   vLLM is now powered by INFINICCL Communication!     *
*                                                       *
*********************************************************
"""
            print(banner)
            logger.info_once("vLLM is using infiniccl", scope="local")
        else:
            # construct an empty uique id
            self.unique_id = ccl.InfinicclUniqueId()
        if not isinstance(group, StatelessProcessGroup):
            import numpy as np
            import ctypes
            
            # 动态获取 ctypes 结构体大小（自动适配你是 128 还是 4108）
            id_size = len(self.unique_id.internal)
            
            # 1. 在 CPU 上准备数据
            if self.rank == 0:
                id_np = np.frombuffer(self.unique_id.internal, dtype=np.uint8).copy()
                id_tensor_cpu = torch.from_numpy(id_np)
            else:
                id_tensor_cpu = torch.zeros(id_size, dtype=torch.uint8)

            # 2. 上传到 NPU 以便使用 NCCL/HCCL 后端进行广播
            id_tensor_npu = id_tensor_cpu.to(device)
            
            # 3. 跨进程广播
            ranks = dist.get_process_group_ranks(group)
            dist.broadcast(id_tensor_npu, src=ranks[0], group=group)
            
            # 强制等待设备完成广播
            _torch_backend.synchronize()
                
            # 【救命改动 2】必须把数据下载回 CPU 主存！
            id_tensor_cpu_synced = id_tensor_npu.cpu()
            
            # 4. 无损回填给 C++ 结构体（确保 CPU 读 CPU）
            if self.rank != 0:
                ctypes.memmove(self.unique_id.internal, id_tensor_cpu_synced.data_ptr(), id_size)
            
            # 调试：打印前 8 个十六进制字符，肉眼确认
            id_check = "".join([f"{b:02x}" for b in np.frombuffer(self.unique_id.internal, dtype=np.uint8)[:8]])
            print(f"DEBUG: Rank {self.rank} 最终同步的 ID 头部: {id_check}")
            
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)
        if isinstance(device, int):
            # device = torch.device(f"cuda:{device}")
            device = torch.device(f"{_DEV_STR}:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device
        class _MockComm: pass
        mock_comm = _MockComm()
        mock_comm.comm_ptr = ccl.infinicclComm_t()
        
        ccl.comm_init_rank(_CURR_DEVICE, mock_comm, self.world_size, self.unique_id, self.rank)
        
        self.comm = ccl.InfinicclComm(mock_comm.comm_ptr)

        # [InfiniCCL] 注释掉 dummy tensor: data = torch.zeros...
        # [InfiniCCL] 注释掉探针: self.all_reduce(data)
        # del data


    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor = None,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ) -> torch.Tensor | None:
        if self.disabled:
            return None
        assert in_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}"
        )
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)
        
        # TODO: stream control

        ccl_op = _OP_MAP.get(op, None)
        assert ccl_op is not None, (
            f"ReduceOp {op} is not supported by infiniccl"
        )

        
        if out_tensor is None:
            out_tensor = in_tensor
        if not in_tensor.is_contiguous():
            temp_tensor = in_tensor.contiguous()
            ccl.all_reduce(temp_tensor, temp_tensor, ccl_op, self.comm, stream=stream)
            out_tensor.copy_(temp_tensor) # 强制刷回原 Tensor 内存
            return out_tensor
        else:
            # 连续内存，直接原地通信
            ccl.all_reduce(in_tensor, out_tensor, ccl_op, self.comm, stream=stream)
            return out_tensor
    


    def all_gather(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, stream=None
    ):
        if self.disabled:
            return

        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )

        if output_tensor is None:
            output_tensor = torch.empty_like(input_tensor)

        ccl.all_gather(
            input_tensor,
            output_tensor,
            self.comm,
            stream=stream
        )

    def all_gather_vllm(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """vLLM GroupCoordinator 兼容接口：分配输出并沿 dim 拼接。"""
        if self.disabled or self.world_size == 1:
            return input_
        if dim < 0:
            dim += input_.dim()
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        self.all_gather(output_tensor, input_)
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        
        if output_tensor is None:
            output_tensor = torch.empty_like(input_tensor)
         # TODO: stream control

        assert isinstance(sizes, list), f"sizes must be a list, but got {type(sizes)}"
        assert all(isinstance(s, int) and s >= 0 for s in sizes), (
            f"All elements in sizes must be non-negative integers, but got {sizes}"
        )
        
        # sizes 长度必须等于通信器的进程数
        world_size = self.comm.world_size
        assert len(sizes) == world_size, (
            f"sizes length ({len(sizes)}) must match world size ({world_size})"
        )
        
        # output_tensor 的总元素数必须等于 sizes 所有元素之和（避免内存越界）
        total_elements = sum(sizes)
        assert output_tensor.numel() == total_elements, (
            f"output_tensor total elements ({output_tensor.numel()}) must equal sum(sizes) ({total_elements})"
        )

        ccl.all_gatherv(
            input_tensor,
            output_tensor,
            sizes,
            self.comm,
            stream=stream
        )

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return None
      
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        
        ccl_op = _OP_MAP.get(op, None)
        assert ccl_op is not None, (
            f"ReduceOp {op} is not supported by infiniccl"
        )

        if output_tensor is None:
            output_tensor = torch.empty_like(input_tensor)

        ccl.reduce_scatter(
            input_tensor,
            output_tensor,
            ccl_op,
            self.comm,
              
        )

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return None 
       
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )

        if output_tensor is None:
            output_tensor = torch.empty_like(input_tensor)
        # TODO: stream control

        ccl_op = _OP_MAP.get(op, None)
        assert ccl_op is not None, (
            f"ReduceOp {op} is not supported by infiniccl"
        )   
        assert isinstance(sizes, list), f"sizes must be a list, but got {type(sizes)}"
        assert all(isinstance(s, int) and s >= 0 for s in sizes), (
            f"All elements in sizes must be non-negative integers, but got {sizes}"
        )
        # sizes 长度必须等于通信器的进程数
        world_size = self.comm.world_size
        assert len(sizes) == world_size, (
            f"sizes length ({len(sizes)}) must match world size ({world_size})"
        )
        
        ccl.reduce_scatterv(
            input_tensor,
            output_tensor,
            sizes,
            ccl_op,
            self.comm,  
        )


    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        if self.disabled:
            return  None
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )

        ccl.send(tensor, dst, self.comm)
        

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return  None
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )

        ccl.recv(tensor, src, self.comm)

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        ccl.broadcast(tensor, src, self.comm)

    def group_start(self):
        ccl.group_start()

    def group_end(self):
        ccl.group_end()

    def register_comm_window(self, tensor: torch.Tensor):
        return ccl.register_comm_window(tensor, self.comm)

    def register_comm_window_raw(self, ptr: int, size: int):
        return ccl.register_comm_window_raw(ptr, size, self.comm)

    def deregister_comm_window(self, window):
        return ccl.deregister_comm_window(window, self.comm)
