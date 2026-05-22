import ctypes
from infiniccl.infini_enum import *
from infiniccl.torch_utils import *
import torch

if hasattr(torch, "npu") and torch.npu.is_available():
    import torch_npu # 昇腾通常需要显式 import
    torch_backend = torch.npu
    dev_prefix = "npu"
    current_device_enum = DEVICE.ASCEND   
elif hasattr(torch, "mlu") and torch.mlu.is_available():
    import torch_mlu
    torch_backend = torch.mlu
    dev_prefix = "mlu"
    current_device_enum = DEVICE.CAMBRICON 
elif hasattr(torch, "musa") and torch.musa.is_available(): 
    import torch_musa
    torch_backend = torch.musa
    dev_prefix = "musa"
    current_device_enum = DEVICE.MOORE
else:
    torch_backend = torch.cuda
    dev_prefix = "cuda"
    current_device_enum = DEVICE.NVIDIA   

ccl_lib_path = "/root/.infini/lib/libinfiniccl.so"
ccl_lib = ctypes.CDLL(ccl_lib_path)

rt_lib_path = "/root/.infini/lib/libinfinirt.so"
rt_lib = ctypes.CDLL(rt_lib_path)

rt_lib.infinirtInit()

# INFINICCL_UNIQUE_ID_BYTES = 128
INFINICCL_UNIQUE_ID_BYTES = 4108
class InfinicclUniqueId(ctypes.Structure):
    _fields_ = [
        ("internal", ctypes.c_byte * INFINICCL_UNIQUE_ID_BYTES),
    ]

ccl_lib.infinicclCommInitAll.argtypes = [
    ctypes.c_int,  # infiniDevice_t
    ctypes.POINTER(infinicclComm_t),  # infinicclComm_t *comms
    ctypes.c_int,  # int ndevice
    ctypes.POINTER(ctypes.c_int),  # const int *device_ids
]
ccl_lib.infinicclCommInitAll.restype = infiniStatus_t

ccl_lib.infinicclGetUniqueId.argtypes = [
    ctypes.c_int,  # infiniDevice_t
    ctypes.POINTER(InfinicclUniqueId),  # InfinicclUniqueId *id
]
ccl_lib.infinicclGetUniqueId.restype = infiniStatus_t

ccl_lib.infinicclCommInitRank.argtypes = [
    ctypes.c_int,  # infiniDevice_t
    ctypes.POINTER(infinicclComm_t),  # infinicclComm_t *comm
    ctypes.c_int,  # int nranks
    InfinicclUniqueId,  # InfinicclUniqueId uniqueId
    ctypes.c_int,  # int rank
]
ccl_lib.infinicclCommInitRank.restype = infiniStatus_t

ccl_lib.infinicclCommDestroy.argtypes = [infinicclComm_t]
ccl_lib.infinicclCommDestroy.restype = infiniStatus_t

ccl_lib.infinicclAllReduce.argtypes = [
    ctypes.c_void_p,  # void *sendbuf
    ctypes.c_void_p,  # void *recvbuf
    ctypes.c_size_t,  # size_t count
    ctypes.c_int,  # infiniDtype_t
    ctypes.c_int,  # infinicclReduceOp_t
    infinicclComm_t,  # infinicclComm_t comm
    infinirtStream_t,  # infinirtStream_t stream
]
ccl_lib.infinicclAllReduce.restype = infiniStatus_t

ccl_lib.infinicclAllGather.argtypes = [
    ctypes.c_void_p,        # void *sendbuf
    ctypes.c_void_p,        # void *recvbuf
    ctypes.c_size_t,        # size_t count
    ctypes.c_int,           # infiniDtype_t
    infinicclComm_t,        # infinicclComm_t comm
    infinirtStream_t        # infinirtStream_t stream
]
ccl_lib.infinicclAllGather.restype = infiniStatus_t

# 为 GroupStart/End 绑定类型（仅标记无参数/无返回值）
ccl_lib.infinicclGroupStart.argtypes = []
ccl_lib.infinicclGroupStart.restype = None
ccl_lib.infinicclGroupEnd.argtypes = []
ccl_lib.infinicclGroupEnd.restype = None

ccl_lib.infinicclReduceScatter.argtypes = [
    ctypes.c_void_p,        # void *sendbuf
    ctypes.c_void_p,        # void *recvbuf
    ctypes.c_size_t,        # size_t count
    ctypes.c_int,           # infiniDtype_t
    ctypes.c_int,           # infinicclReduceOp_t
    infinicclComm_t,        # infinicclComm_t comm
    infinirtStream_t        # infinirtStream_t stream
]
ccl_lib.infinicclReduceScatter.restype = infiniStatus_t

ccl_lib.infinicclBroadcast.argtypes = [
    ctypes.c_void_p,        # void *buffer_ptr
    ctypes.c_size_t,        # size_t count
    ctypes.c_int,           # infiniDtype_t
    ctypes.c_int,           # int src (root rank)
    infinicclComm_t,        # infinicclComm_t comm
    infinirtStream_t        # infinirtStream_t stream
]
ccl_lib.infinicclBroadcast.restype = infiniStatus_t

ccl_lib.infinicclSend.argtypes = [
    ctypes.c_void_p,        # void *buf
    ctypes.c_size_t,        # size_t count
    ctypes.c_int,           # infiniDtype_t
    ctypes.c_int,           # int dst (target rank)
    infinicclComm_t,        # infinicclComm_t comm
    infinirtStream_t        # infinirtStream_t stream
]
ccl_lib.infinicclSend.restype = infiniStatus_t

ccl_lib.infinicclRecv.argtypes = [
    ctypes.c_void_p,        # void *buf
    ctypes.c_size_t,        # size_t count
    ctypes.c_int,           # infiniDtype_t
    ctypes.c_int,           # int src (source rank)
    infinicclComm_t,        # infinicclComm_t comm
    infinirtStream_t        # infinirtStream_t stream
]
ccl_lib.infinicclRecv.restype = infiniStatus_t

ccl_lib.infinicclReduce.argtypes = [
    ctypes.c_void_p,        # void *sendbuf
    ctypes.c_void_p,        # void *recvbuf
    ctypes.c_size_t,        # size_t count
    ctypes.c_int,           # infiniDtype_t
    ctypes.c_int,           # infinicclReduceOp_t
    ctypes.c_int,           # int root (root rank)
    infinicclComm_t,        # infinicclComm_t comm
    infinirtStream_t        # infinirtStream_t stream
]
ccl_lib.infinicclReduce.restype = infiniStatus_t

# 先定义 window 类型
infinicclCommWindow_t = ctypes.c_void_p  
ccl_lib.infinicclCommWindowRegister.argtypes = [
    infinicclComm_t,        # infinicclComm_t comm
    ctypes.c_void_p,        # void *ptr (buffer address)
    ctypes.c_size_t,        # size_t size (buffer size in bytes)
    ctypes.c_int            # int flags (e.g., 1)
]
ccl_lib.infinicclCommWindowRegister.restype = infinicclCommWindow_t  # 返回 window 句柄

ccl_lib.infinicclCommWindowDeregister.argtypes = [
    infinicclComm_t,        # infinicclComm_t comm
    infinicclCommWindow_t   # infinicclCommWindow_t window
]
ccl_lib.infinicclCommWindowDeregister.restype = infiniStatus_t

# 重构接口
class InfinicclError(Exception):
    pass


def check_status(status: int):
    """Check the status code and raise exception if failed"""
    if status != STATUS.SUCCESS.value:
        error_messages = {
            STATUS.INTERNAL_ERROR.value: "Internal error",
            STATUS.NOT_IMPLEMENTED.value: "Not implemented",
            STATUS.BAD_PARAM.value: "Bad parameter",
            STATUS.NULL_POINTER.value: "Null pointer",
            STATUS.DEVICE_TYPE_NOT_SUPPORTED.value: "Device type not supported",
            STATUS.DEVICE_NOT_FOUND.value: "Device not found",
            STATUS.DEVICE_NOT_INITIALIZED.value: "Device not initialized",
            STATUS.DEVICE_ARCHITECTURE_NOT_SUPPORTED.value: "Device architecture not supported",
            STATUS.BAD_TENSOR_DTYPE.value: "Bad tensor dtype",
            STATUS.BAD_TENSOR_SHAPE.value: "Bad tensor shape",
            STATUS.BAD_TENSOR_STRIDES.value: "Bad tensor strides",
            STATUS.INSUFFICIENT_WORKSPACE.value: "Insufficient workspace",
        }
        raise InfinicclError(
            f"Infiniccl error {STATUS(status).name}: {error_messages.get(status, 'Unknown error')}"
        )


class InfinicclComm:
    def __init__(self, comm_ptr: infinicclComm_t):
        self.comm_ptr = comm_ptr
        self.world_size = self.get_size()
        self.rank = self.get_rank()

    def __del__(self):
        if self.comm_ptr:
            self.destroy()

    def destroy(self):
        if self.comm_ptr:
            status = ccl_lib.infinicclCommDestroy(self.comm_ptr)
            check_status(status)
            self.comm_ptr = None

    def get_size(self) -> int:
        size = ctypes.c_int(0)
        status = ccl_lib.infinicclCommGetSize(self.comm_ptr, ctypes.byref(size))
        check_status(status)
        return size.value
    
    def get_rank(self) -> int:  
        rank = ctypes.c_int(0)
        status = ccl_lib.infinicclCommGetRank(self.comm_ptr, ctypes.byref(rank))
        check_status(status)
        return rank.value


def init_runtime():
    status = rt_lib.infinirtInit()
    check_status(status)


def get_device_count(device_type: DEVICE):
    num = ctypes.c_int(0)
    status = rt_lib.infinirtGetDeviceCount(device_type.value, ctypes.byref(num))
    check_status(status)
    return num.value


def set_device(device_type: DEVICE, device_id: int = 0):
    status = rt_lib.infinirtSetDevice(device_type.value, device_id)
    check_status(status)


def create_stream():
    stream = infinirtStream_t()
    status = rt_lib.infinirtStreamCreate(ctypes.byref(stream))
    check_status(status)
    return stream


def destroy_stream(stream: infinirtStream_t):
    status = rt_lib.infinirtStreamDestroy(stream)
    check_status(status)


def sync_stream(stream: infinirtStream_t):
    status = rt_lib.infinirtStreamSynchronize(stream)
    check_status(status)


def device_sync():
    status = rt_lib.infinirtDeviceSynchronize()
    check_status(status)

def _get_stream_ptr(stream):
    """通用流指针提取器，自动适配 NPU/MLU/CUDA"""
    if stream is not None:
        # 如果是内部 create_stream() 创建的 ctypes 指针，直接返回
        if isinstance(stream, (ctypes.c_void_p, int)):
            return stream
        # 如果是 PyTorch 传进来的 Stream 对象，动态取对应的硬件属性
        return getattr(stream, f"{dev_prefix}_stream", 0)
    else:
        # 如果没传 stream，取当前设备的默认流
        current_stream = torch_backend.current_stream()
        return getattr(current_stream, f"{dev_prefix}_stream", 0)

def get_unique_id(device_type: DEVICE):
    unique_id = InfinicclUniqueId()
    status = ccl_lib.infinicclGetUniqueId(device_type.value, ctypes.byref(unique_id))
    check_status(status)
    return unique_id

def comm_init_rank(
    device_type: DEVICE,
    comm: InfinicclComm,
    nranks: int,
    unique_id: InfinicclUniqueId,
    rank: int,
):
    status = ccl_lib.infinicclCommInitRank(
        device_type.value, ctypes.byref(comm.comm_ptr), nranks, unique_id, rank
    )
    check_status(status)


def comm_init_all(device_type: DEVICE, device_ids: list | None = None):
    if device_ids is None:
        device_count = get_device_count(device_type)
        device_ids = list(range(device_count))

    ndevice = len(device_ids)
    print(f"comm_init_all: device_type={device_type.name}, device_ids={device_ids}")
    device_ids_array = (ctypes.c_int * ndevice)(*device_ids)
    comms_array = (infinicclComm_t * ndevice)()

    status = ccl_lib.infinicclCommInitAll(
        device_type.value, comms_array, ndevice, device_ids_array
    )
    check_status(status)

    py_comms = []
    for i in range(ndevice):
        # 仅传入comm_ptr创建InfinicclComm（匹配类的__init__）
        py_comm = InfinicclComm(comms_array[i])
        # 通过类方法获取rank/world_size，而非直接访问指针属性
        print(f"  - 初始化通信器: rank={py_comm.rank}, world_size={py_comm.world_size}")
        py_comms.append(py_comm)
    
    return py_comms
    # return [InfinicclComm(comms_array[i]) for i in range(ndevice)]


def all_reduce(send_tensor, recv_tensor=None, op=CCLOP.SUM, comm=None, stream=None):
    if recv_tensor is None: recv_tensor = send_tensor
    send_tensor = send_tensor.contiguous()
    recv_tensor = recv_tensor.contiguous()
    
    count = send_tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype)
    
#    # 增加对 MLU 的同步支持
#     if hasattr(torch, "npu"): torch.npu.synchronize()
#     elif hasattr(torch, "mlu"): torch.mlu.synchronize()

#     # 【核心解法】：提取真实的 NPU/MLU 硬件流指针
#     real_stream_ptr = 0
#     if stream is not None:
#         # 依次尝试获取 npu, mlu 或 cuda 的流指针
#         real_stream_ptr = getattr(stream, "npu_stream", getattr(stream, "mlu_stream", getattr(stream, "cuda_stream", 0)))
#     else:
#         # 否则获取当前设备的默认流
#         if hasattr(torch, "npu"):
#             real_stream_ptr = torch.npu.current_stream().npu_stream
#         elif hasattr(torch, "mlu"):
#             real_stream_ptr = torch.mlu.current_stream().mlu_stream

    torch_backend.synchronize() # <--- 通用同步
    stream_ptr = _get_stream_ptr(stream) # <--- 通用提指针


    # 强制 64位对齐传递
    status = ccl_lib.infinicclAllReduce(
        ctypes.c_void_p(int(send_tensor.data_ptr())),
        ctypes.c_void_p(int(recv_tensor.data_ptr())),
        ctypes.c_uint64(count),
        ctypes.c_int(dtype.value),
        ctypes.c_int(op.value),
        comm.comm_ptr,
        stream_ptr  
    )
    check_status(status)
    return recv_tensor

def all_gather(send_tensor, recv_tensor, comm=None, stream=None):
    if comm is None: raise InfinicclError("Comm is None")
    send_tensor = send_tensor.contiguous()
    recv_tensor = recv_tensor.contiguous()
    
    count = send_tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype)
    
    # # 增加对 MLU 的同步支持
    # if hasattr(torch, "npu"): torch.npu.synchronize()
    # elif hasattr(torch, "mlu"): torch.mlu.synchronize()

    # real_stream_ptr = 0
    # if stream is not None:
    #     real_stream_ptr = getattr(stream, "npu_stream", getattr(stream, "mlu_stream", getattr(stream, "cuda_stream", 0)))
    # elif hasattr(torch, "npu"):
    #     real_stream_ptr = torch.npu.current_stream().npu_stream
    # elif hasattr(torch, "mlu"):
    #     real_stream_ptr = torch.mlu.current_stream().mlu_stream
    # ---------------------------------------
    torch_backend.synchronize()
    stream_ptr = _get_stream_ptr(stream)

    status = ccl_lib.infinicclAllGather(
        ctypes.c_void_p(int(send_tensor.data_ptr())),
        ctypes.c_void_p(int(recv_tensor.data_ptr())),
        ctypes.c_uint64(count),
        ctypes.c_int(dtype.value),
        comm.comm_ptr,
        # ctypes.c_void_p(real_stream_ptr) # 传入真实指针
        stream_ptr # 传入真实指针

    )
    check_status(status)

def all_gatherv(
        send_tensor: torch.Tensor, recv_tensor: torch.Tensor, sizes: list[int], comm: InfinicclComm = None, stream: infinirtStream_t = None
    ):
        if comm is None:
            raise InfinicclError("InfinicclComm is None")

        # all_gatherv 默认走当前设备流，避免反复 create/destroy 临时流导致状态不稳定
        auto_stream = False
        
        # 1. 设备强校验（借鉴NCCL版本，避免非法内存访问）
        # tensor_device = torch.device(f"cuda:{send_tensor.device.index}")
        # comm_device = torch.device(f"cuda:{comm.device_id if hasattr(comm, 'device_id') else send_tensor.device.index}")
        tensor_device = torch.device(f"{dev_prefix}:{send_tensor.device.index}")
        comm_device_index = comm.device_id if hasattr(comm, 'device_id') else send_tensor.device.index
        comm_device = torch.device(f"{dev_prefix}:{comm_device_index}")
        if tensor_device != comm_device:
            raise InfinicclError(
                f"通信器绑定设备{comm_device}与张量设备{tensor_device}不匹配，会导致非法内存访问"
            )

        # 2. 保证张量连续性（异步通信对连续张量要求更高）
        send_tensor = send_tensor.contiguous()
        if recv_tensor is not send_tensor:
            recv_tensor = recv_tensor.contiguous()

        dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
        if dtype is None:
            raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")

        # 正确获取rank和world_size（通过类方法）
        current_rank = comm.get_rank()
        world_size = comm.get_size()

        # 替换assert为友好异常
        total_size = sum(sizes)
        if recv_tensor.shape[0] != total_size:
            raise InfinicclError(f"recv_tensor.shape[0] ({recv_tensor.shape[0]}) != sum(sizes) ({total_size})")
        
        # 预计算每个rank的切片偏移（保留原有鲁棒性设计）
        offsets = [0] * world_size
        for i in range(1, world_size):
            offsets[i] = offsets[i-1] + sizes[i-1]

        # FP16 在多轮 broadcast 的 all_gatherv 路径上存在稳定性问题（随机 NaN/分片错位）。
        # 这里使用保底路径：提升到 FP32，复用同一套 all_gatherv 逻辑，再转回 FP16。
        if send_tensor.dtype == torch.float16:
            my_size = sizes[current_rank]
            if send_tensor.numel() != my_size:
                raise InfinicclError(
                    f"send_tensor.shape[0] ({send_tensor.shape[0]}) != sizes[{current_rank}] ({my_size})"
                )
            fp32_send = send_tensor.to(torch.float32)
            fp32_recv = torch.empty(sum(sizes), dtype=torch.float32, device=send_tensor.device)
            all_gatherv(fp32_send, fp32_recv, sizes, comm=comm, stream=stream)
            recv_tensor.copy_(fp32_recv.to(recv_tensor.dtype))
            # 该分支提前 return，需要显式同步避免上层立即 .cpu() 时读到未完成写入。
            torch_backend.synchronize()
            return

        stream_ptr = _get_stream_ptr(stream) # <--- 循环前提取好指针
        
        # 异步 group 模式下，需持有每轮 broadcast 的缓冲区引用直到同步完成。
        # 否则可能被 Python GC 提前回收，导致部分分片出现随机值/未写入。
        recv_buffers = []
        broadcast_buffers = []
        
        for root_rank in range(world_size):
            split_size = sizes[root_rank]
            if split_size <= 0:
                continue
            
            # 固定切片范围
            dst_start = offsets[root_rank]
            dst_end = dst_start + split_size
            dst_slice = recv_tensor[dst_start:dst_end].contiguous()
            
            # 区分root/非root逻辑（适配异步broadcast）
            if current_rank == root_rank:
                # root rank：用send_tensor的前split_size个元素作为广播源
                broadcast_buffer = send_tensor[:split_size].contiguous()
                buffer_ptr = broadcast_buffer.data_ptr()
                count = split_size
                broadcast_buffers.append(broadcast_buffer)
                print(f"[all_gatherv rank{current_rank}] 异步提交root={root_rank}广播任务，数据长度={split_size}")
            else:
                # 非root rank：创建临时接收缓冲区（异步下需保留引用）
                broadcast_buffer = torch.empty_like(dst_slice, device=dst_slice.device).contiguous()
                buffer_ptr = broadcast_buffer.data_ptr()
                count = split_size
                broadcast_buffers.append(broadcast_buffer)
                recv_buffers.append((broadcast_buffer, dst_start, dst_end))  # 保存缓冲区和目标位置

            status = ccl_lib.infinicclBroadcast(
                buffer_ptr,          
                count,               
                dtype.value,         
                root_rank,           
                comm.comm_ptr,       
                stream_ptr # <--- 传入指针               
            )
            check_status(status)

    
        # 经验上在 Ascend 的部分场景中，多轮 broadcast 使用 GroupStart/End
        # 可能导致 FP16 分片数据出现 NaN。这里改为逐轮顺序提交，优先保证正确性。

        # # 1. 先调用infinirt的流同步（保证通信任务完成）
        # sync_stream(stream)
        # # 2. PyTorch层面同步流
        # try:
        #     # 尝试新版本关键字参数（备用）
        #     torch_backend.synchronize(stream=stream)  # 改为 torch_backend
        # except TypeError:
        #     # 旧版本降级为位置参数（核心修复）
        #     if stream is not None:
        #         # 注意：大部分NPU/MLU的 synchronize 不接受直接传 stream 对象
        #         # 既然前面 sync_stream(stream) 已经做了底层同步，这里直接全局同步即可保底
        #         torch_backend.synchronize() 
        #     else:
        #         torch_backend.synchronize()  # 改为 torch_backend

        # # 非root rank：将异步接收的缓冲区数据拷贝到目标切片
        # for buffer, start, end in recv_buffers:
        #     recv_tensor[start:end].copy_(buffer)
        
        # # root rank：补充自己的数据到目标切片（异步下需显式拷贝）
        # for root_rank in range(world_size):
        #     if root_rank == current_rank:
        #         split_size = sizes[root_rank]
        #         if split_size <= 0:
        #             continue
        #         dst_start = offsets[root_rank]
        #         dst_end = dst_start + split_size
        #         recv_tensor[dst_start:dst_end].copy_(send_tensor[:split_size].contiguous())

        # if auto_stream:
        #     destroy_stream(stream)
        if auto_stream:
            sync_stream(stream)
            destroy_stream(stream)
        else:
            try:
                if stream is not None and hasattr(stream, 'synchronize'):
                    stream.synchronize()
                else:
                    torch_backend.synchronize()
            except Exception:
                torch_backend.synchronize()

        # 非root rank：将异步接收的缓冲区数据拷贝到目标切片
        for buffer, start, end in recv_buffers:
            recv_tensor[start:end].copy_(buffer)
        
        # root rank：补充自己的数据到目标切片（异步下需显式拷贝）
        for root_rank in range(world_size):
            if root_rank == current_rank:
                split_size = sizes[root_rank]
                if split_size <= 0:
                    continue
                dst_start = offsets[root_rank]
                dst_end = dst_start + split_size
                recv_tensor[dst_start:dst_end].copy_(send_tensor[:split_size].contiguous())

def reduce_scatter(
    send_tensor: torch.Tensor,
    recv_tensor: torch.Tensor,
    op: CCLOP = CCLOP.SUM,
    comm: InfinicclComm = None,
    stream: infinirtStream_t = None,
):
    if comm is None:
        raise InfinicclError("InfinicclComm is None")

    if stream is None:
        stream = create_stream()
        auto_stream = True
    else:
        auto_stream = False
    send_tensor = send_tensor.contiguous()
    if recv_tensor is not send_tensor:
        recv_tensor = recv_tensor.contiguous()

    count = recv_tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
    if dtype is None:
        raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")
    send_ptr = send_tensor.data_ptr()
    recv_ptr = recv_tensor.data_ptr()

    torch_backend.synchronize()

    stream_ptr = _get_stream_ptr(stream)   #<-----修改：统一使用提取器获取流指针
    status = ccl_lib.infinicclReduceScatter(
        send_ptr, recv_ptr, count, dtype.value, op.value, comm.comm_ptr, stream_ptr
    )
    check_status(status)
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

# def reduce_scatterv(
#         send_tensor: torch.Tensor, 
#         recv_tensor: torch.Tensor, 
#         sizes: list[int], 
#         op: CCLOP = CCLOP.SUM,
#         comm: InfinicclComm = None,
#         stream: infinirtStream_t = None
#     ):
#         if comm is None:
#             raise InfinicclError("InfinicclComm is None")

#         if stream is None:
#             stream = create_stream()
#             auto_stream = True
#         else:
#             auto_stream = False
#         send_tensor = send_tensor.contiguous()
#         if recv_tensor is not send_tensor:
#             recv_tensor = recv_tensor.contiguous()

#         current_rank = comm.get_rank()
#         world_size = comm.get_size()
        
#         if recv_tensor.shape[0] != sizes[current_rank]:
#             raise InfinicclError(
#                 f"recv_tensor.shape[0] ({recv_tensor.shape[0]}) != sizes[{current_rank}] ({sizes[current_rank]})"
#             )
#         total_size = sum(sizes)
#         if send_tensor.shape[0] != total_size:
#             raise InfinicclError(
#                 f"send_tensor.shape[0] ({send_tensor.shape[0]}) != sum(sizes) ({total_size})"
#             )

#         # device_id = comm.device_id if hasattr(comm, 'device_id') else current_rank
#         # set_device(device_type=current_device_enum, device_id=device_id)
#         # torch_backend.set_device(device_id)

#         dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
#         if dtype is None:
#             raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")
#         send_ptr = send_tensor.data_ptr()
#         recv_ptr = recv_tensor.data_ptr()

#         split_offset = 0
#         ccl_lib.infinicclGroupStart()
#         for root, split_size in enumerate(sizes):
#             chunk = send_tensor[split_offset : split_offset + split_size, ...]
#             target_recv_ptr = recv_ptr if root == current_rank else chunk.data_ptr()
#             status = ccl_lib.infinicclReduce(
#                 chunk.data_ptr(),
#                 target_recv_ptr,
#                 chunk.numel(),
#                 dtype.value,
#                 op.value,
#                 root,
#                 comm.comm_ptr,
#                 stream,
#             )
#             check_status(status) 
#             split_offset += split_size
#         ccl_lib.infinicclGroupEnd()

#         sync_stream(stream)  
#         try:
#             # 修复 3：替换所有 torch.cuda 为 torch_backend，"cuda:" 改为 dev_prefix
#             torch_backend.stream(stream).synchronize()
#             torch_backend.synchronize(device=f"{dev_prefix}:{device_id}")
#         except Exception:
#             torch_backend.synchronize()

#         torch_backend.empty_cache()

#         if auto_stream:
#             destroy_stream(stream)  

def reduce_scatterv(
        send_tensor: torch.Tensor, 
        recv_tensor: torch.Tensor, 
        sizes: list[int], 
        op: CCLOP = CCLOP.SUM,
        comm: InfinicclComm = None,
        stream: infinirtStream_t = None
    ):
        if comm is None:
            raise InfinicclError("InfinicclComm is None")

        if stream is None:
            stream = create_stream()
            auto_stream = True
        else:
            auto_stream = False
            
        send_tensor = send_tensor.contiguous()
        if recv_tensor is not send_tensor:
            recv_tensor = recv_tensor.contiguous()

        current_rank = comm.get_rank()
        world_size = comm.get_size()
        
        if recv_tensor.shape[0] != sizes[current_rank]:
            raise InfinicclError(
                f"recv_tensor.shape[0] ({recv_tensor.shape[0]}) != sizes[{current_rank}] ({sizes[current_rank]})"
            )
        total_size = sum(sizes)
        if send_tensor.shape[0] != total_size:
            raise InfinicclError(
                f"send_tensor.shape[0] ({send_tensor.shape[0]}) != sum(sizes) ({total_size})"
            )

        dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
        if dtype is None:
            raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")
        send_ptr = send_tensor.data_ptr()
        recv_ptr = recv_tensor.data_ptr()

        # 【修改 1】：提取通用的底层流指针
        stream_ptr = _get_stream_ptr(stream)

        split_offset = 0
        ccl_lib.infinicclGroupStart()
        for root, split_size in enumerate(sizes):
            chunk = send_tensor[split_offset : split_offset + split_size, ...]
            target_recv_ptr = recv_ptr if root == current_rank else chunk.data_ptr()
            status = ccl_lib.infinicclReduce(
                chunk.data_ptr(),
                target_recv_ptr,
                chunk.numel(),
                dtype.value,
                op.value,
                root,
                comm.comm_ptr,
                stream_ptr,  # 【修改 2】：传入 ctypes 包装后的指针
            )
            check_status(status) 
            split_offset += split_size
        ccl_lib.infinicclGroupEnd()

        # sync_stream(stream)  
        
        # # 【修改 3】：清理潜伏 Bug 的同步逻辑
        # try:
        #     # 如果是 PyTorch 的 stream 对象，直接调用其 synchronize 方法
        #     if hasattr(stream, 'synchronize'):
        #         stream.synchronize()
        #     else:
        #         # 否则进行当前设备的全局同步保底
        #         torch_backend.synchronize()
        # except Exception:
        #     torch_backend.synchronize()

        # torch_backend.empty_cache()

        # if auto_stream:
        #     destroy_stream(stream)
        # 【核心修复】：根据流的来源，安全地选择同步方式
        if auto_stream:
            sync_stream(stream)
            destroy_stream(stream)
        else:
            try:
                if hasattr(stream, 'synchronize'):
                    stream.synchronize()
                else:
                    torch_backend.synchronize()
            except Exception:
                torch_backend.synchronize()

        torch_backend.empty_cache()

def send(
    tensor: torch.Tensor, 
    dst: int=0,
    comm: InfinicclComm = None,
    stream: infinirtStream_t = None,
):
    if comm is None:
        raise InfinicclError("InfinicclComm is None")

    if stream is None:
        stream = create_stream()
        auto_stream = True
    else:
        auto_stream = False
    tensor = tensor.contiguous()
    count = tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(tensor.dtype, None)
    if dtype is None:
        raise InfinicclError(f"Unsupported dtype {tensor.dtype}")
    ptr = tensor.data_ptr()

    torch_backend.synchronize()

    stream_ptr = _get_stream_ptr(stream) # <--- 新加这行，确保使用正确的流指针
    status = ccl_lib.infinicclSend(
        ptr, count, dtype.value, dst, comm.comm_ptr, stream_ptr
    )
    check_status(status)
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

def recv(
    tensor: torch.Tensor, 
    src: int=0,
    comm: InfinicclComm = None,
    stream: infinirtStream_t = None,
):
    if comm is None:
        raise InfinicclError("InfinicclComm is None")

    if stream is None:
        stream = create_stream()
        auto_stream = True
    else:
        auto_stream = False
    tensor = tensor.contiguous()
    count = tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(tensor.dtype, None)
    if dtype is None:
        raise InfinicclError(f"Unsupported dtype {tensor.dtype}")
    ptr = tensor.data_ptr()

    torch_backend.synchronize()
    stream_ptr = _get_stream_ptr(stream) # <--- 新加这行，确保使用正确的流指针
    status = ccl_lib.infinicclRecv(
        ptr, count, dtype.value, src, comm.comm_ptr, 
        # stream
        stream_ptr # <--- 修改这里
    )
    check_status(status)
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

# def broadcast(
#     tensor: torch.Tensor, 
#     src: int=0,
#     comm: InfinicclComm = None,
#     stream: infinirtStream_t = None,
# ):
#     if comm is None:
#         raise InfinicclError("InfinicclComm is None")
#     if not hasattr(comm, 'comm_ptr') or comm.comm_ptr is None:
#         raise InfinicclError("NULL_POINTER: comm.comm_ptr is None")

#     send_ptr = None
#     recv_ptr = None
#     try:
#         current_rank = comm.get_rank()
#     except AttributeError:
#         if hasattr(comm, 'rank'):
#             current_rank = comm.rank
#         else:
#             raise InfinicclError("InfinicclComm has no get_rank() or rank attribute")

#     if src == current_rank:
#         # src rank：复用张量指针，确保contiguous且指针非空
#         tensor = tensor.contiguous()
#         send_ptr = tensor.data_ptr()
#         recv_ptr = tensor.data_ptr()
       
#         if send_ptr is None or recv_ptr is None:
#             raise InfinicclError("NULL_POINTER: src rank tensor.data_ptr() is None")
#     else:
#         # 非src rank：修复send_ptr=0的问题 → 改用tensor.data_ptr()（底层忽略发送）
#         tensor = torch.empty_like(tensor, device=tensor.device, requires_grad=False).contiguous()
#         send_ptr = tensor.data_ptr()  # 替换0 → 有效CUDA指针（底层不使用）
#         recv_ptr = tensor.data_ptr()
#         # 校验非src rank的指针非空
#         if recv_ptr is None:
#             raise InfinicclError("NULL_POINTER: non-src rank recv_ptr is None")

#     if stream is None:
#         stream = create_stream()
#         auto_stream = True
#     else:
#         auto_stream = False
    
#     buffer_ptr = tensor.data_ptr()  
#     count = tensor.numel()
#     dtype = TORCH_2_INFINI_TYPE.get(tensor.dtype, None)
#     if dtype is None:
#         raise InfinicclError(f"Unsupported dtype {tensor.dtype}")

    
#     status = ccl_lib.infinicclBroadcast(
#         buffer_ptr, count, dtype.value, src, comm.comm_ptr, stream    
#     )
#     check_status(status)
#     if auto_stream:
#         sync_stream(stream)
#         destroy_stream(stream)

def broadcast(
    tensor: torch.Tensor, 
    src: int = 0,
    comm: InfinicclComm = None,
    stream: infinirtStream_t = None,
):
    if comm is None:
        raise InfinicclError("InfinicclComm is None")
    if not hasattr(comm, 'comm_ptr') or comm.comm_ptr is None:
        raise InfinicclError("NULL_POINTER: comm.comm_ptr is None")

    try:
        current_rank = comm.get_rank()
    except AttributeError:
        if hasattr(comm, 'rank'):
            current_rank = comm.rank
        else:
            raise InfinicclError("InfinicclComm has no get_rank() or rank attribute")

    # 【关键修复】：确保在原张量上进行操作，不要使用 tensor = torch.empty_like(...) 重新赋值
    # 我们直接使用外部传入的 tensor.data_ptr()
    if not tensor.is_contiguous():
        # 注意：如果必须连续，建议在调用前确保连续，或者在这里抛出异常提示用户。
        # 强制原地连续化（但在某些版本 Torch 中会创建新对象，需小心）
        raise InfinicclError("Input tensor must be contiguous for broadcast")

    if stream is None:
        stream = create_stream()
        auto_stream = True
    else:
        auto_stream = False
    
    # 无论是否为 src rank，都直接使用外部传入张量的内存指针
    buffer_ptr = tensor.data_ptr()  
    count = tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(tensor.dtype, None)
    
    if dtype is None:
        raise InfinicclError(f"Unsupported dtype {tensor.dtype}")
    if buffer_ptr is None:
        raise InfinicclError("NULL_POINTER: tensor.data_ptr() is None")

    torch_backend.synchronize()
    stream_ptr = _get_stream_ptr(stream) # <--- 新加这行，确保使用正确的流指针
    # 执行底层 C 接口
    status = ccl_lib.infinicclBroadcast(
        buffer_ptr, 
        count, 
        dtype.value, 
        src, 
        comm.comm_ptr, 
        # stream
        stream_ptr # <--- 修改这里    
    )
    check_status(status)
    
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

def group_start():
    ccl_lib.infinicclGroupStart()

def group_end():
    ccl_lib.infinicclGroupEnd()

def register_comm_window(tensor: torch.Tensor, comm: InfinicclComm):
    tensor = tensor.contiguous()
    ptr = tensor.data_ptr()
    return ccl_lib.infinicclCommWindowRegister(
            comm.comm_ptr,
            ctypes.c_void_p(ptr),
            tensor.numel() * tensor.element_size(),
            1,
        )

def register_comm_window_raw(ptr: int, size: int, comm: InfinicclComm):
    c_ptr = ctypes.c_void_p(ptr)
    c_size = ctypes.c_size_t(size)
    return ccl_lib.infinicclCommWindowRegister(
            comm.comm_ptr,
            c_ptr,
            c_size,
            1,  
        )


def deregister_comm_window(window, comm: InfinicclComm):
    ccl_lib.infinicclCommWindowDeregister(comm.comm_ptr, window)

init_runtime()
