import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream
import infiniccl.ccl as ccl

# TODO: dynamic control
_CURR_DEVICE = ccl.DEVICE.NVIDIA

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
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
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
            logger.info_once(
                "vLLM is using infiniccl", scope="local" 
            )
        else:
            # construct an empty uique id
            self.unique_id = ccl.InfinicclUniqueId()
        
        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device
        self.comm = ccl.InfinicclComm(ccl.infinicclComm_t())
        ccl.comm_init_rank(
            _CURR_DEVICE,
            self.comm,
            self.world_size,
            self.unique_id,
            self.rank
        )

        data = torch.zeros(1, device=self.device, dtype=torch.float32)
        self.all_reduce(data)
        del data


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

        ccl.all_reduce(in_tensor, out_tensor, ccl_op, self.comm)    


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

        # TODO: stream control

        ccl.all_gather(
            input_tensor,
            output_tensor,
            self.comm,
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
