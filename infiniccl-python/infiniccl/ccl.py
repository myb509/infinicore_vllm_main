import ctypes
from infiniccl.infini_enum import *
from infiniccl.torch_utils import *
import torch

ccl_lib_path = "/root/.infini/lib/libinfiniccl.so"
ccl_lib = ctypes.CDLL(ccl_lib_path)

rt_lib_path = "/root/.infini/lib/libinfinirt.so"
rt_lib = ctypes.CDLL(rt_lib_path)

rt_lib.infinirtInit()

INFINICCL_UNIQUE_ID_BYTES = 128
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


def all_reduce(
    send_tensor: torch.Tensor,
    recv_tensor: torch.Tensor,
    op: CCLOP = CCLOP.SUM,
    comm: InfinicclComm = None,
    stream: infinirtStream_t = None,
) -> torch.Tensor:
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

    count = send_tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
    if dtype is None:
        raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")
    send_ptr = send_tensor.data_ptr()
    recv_ptr = recv_tensor.data_ptr()

    status = ccl_lib.infinicclAllReduce(
        send_ptr, recv_ptr, count, dtype.value, op.value, comm.comm_ptr, stream
    )
    check_status(status)
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

    return recv_tensor


def all_gather(
        send_tensor: torch.Tensor, recv_tensor: torch.Tensor, comm: InfinicclComm = None, stream: infinirtStream_t = None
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

        count = send_tensor.numel()
        dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
        if dtype is None:
            raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")
        send_ptr = send_tensor.data_ptr()
        recv_ptr = recv_tensor.data_ptr()

        status = ccl_lib.infinicclAllGather(
            send_ptr, recv_ptr, count, dtype.value, comm.comm_ptr, stream
        )
        check_status(status)
        if auto_stream:
            sync_stream(stream)
            destroy_stream(stream)

def all_gatherv(
        send_tensor: torch.Tensor, recv_tensor: torch.Tensor, sizes: list[int], comm: InfinicclComm = None, stream: infinirtStream_t = None
    ):
        if comm is None:
            raise InfinicclError("InfinicclComm is None")

        if stream is None:
            stream = create_stream()
            auto_stream = True
        else:
            auto_stream = False
        
        # 1. 设备强校验（借鉴NCCL版本，避免非法内存访问）
        tensor_device = torch.device(f"cuda:{send_tensor.device.index}")
        comm_device = torch.device(f"cuda:{comm.device_id if hasattr(comm, 'device_id') else send_tensor.device.index}")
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

        ccl_lib.infinicclGroupStart()
        
        # 存储非root的接收缓冲区（异步下需保持引用，避免GC回收）
        recv_buffers = []
        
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
                print(f"[all_gatherv rank{current_rank}] 异步提交root={root_rank}广播任务，数据长度={split_size}")
            else:
                # 非root rank：创建临时接收缓冲区（异步下需保留引用）
                broadcast_buffer = torch.empty_like(dst_slice, device=dst_slice.device).contiguous()
                buffer_ptr = broadcast_buffer.data_ptr()
                count = split_size
                recv_buffers.append((broadcast_buffer, dst_start, dst_end))  # 保存缓冲区和目标位置

            status = ccl_lib.infinicclBroadcast(
                buffer_ptr,          
                count,               
                dtype.value,         
                root_rank,           
                comm.comm_ptr,       
                stream               
            )
            check_status(status)

    
        ccl_lib.infinicclGroupEnd()

        # 1. 先调用infinirt的流同步（保证通信任务完成）
        sync_stream(stream)
        # 2. PyTorch层面同步流
        try:
            # 尝试新版本关键字参数（备用）
            torch.cuda.synchronize(stream=stream)
        except TypeError:
            # 旧版本降级为位置参数（核心修复）
            if stream is not None:
                torch.cuda.synchronize(stream)
            else:
                torch.cuda.synchronize()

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

        if auto_stream:
            destroy_stream(stream)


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

    status = ccl_lib.infinicclReduceScatter(
        send_ptr, recv_ptr, count, dtype.value, op.value, comm.comm_ptr, stream
    )
    check_status(status)
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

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

        device_id = comm.device_id if hasattr(comm, 'device_id') else current_rank
        set_device(device_type=DEVICE.NVIDIA, device_id=device_id) 
        torch.cuda.set_device(device_id)

        dtype = TORCH_2_INFINI_TYPE.get(send_tensor.dtype, None)
        if dtype is None:
            raise InfinicclError(f"Unsupported dtype {send_tensor.dtype}")
        send_ptr = send_tensor.data_ptr()
        recv_ptr = recv_tensor.data_ptr()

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
                stream,
            )
            check_status(status) 
            split_offset += split_size
        ccl_lib.infinicclGroupEnd()

        sync_stream(stream)  
        try:
            torch.cuda.stream(stream).synchronize()
            torch.cuda.synchronize(device=f"cuda:{device_id}")
        except Exception:
            torch.cuda.synchronize()

        torch.cuda.empty_cache()

        if auto_stream:
            destroy_stream(stream)  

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

    status = ccl_lib.infinicclSend(
        ptr, count, dtype.value, dst, comm.comm_ptr, stream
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

    status = ccl_lib.infinicclRecv(
        ptr, count, dtype.value, src, comm.comm_ptr, stream
    )
    check_status(status)
    if auto_stream:
        sync_stream(stream)
        destroy_stream(stream)

def broadcast(
    tensor: torch.Tensor, 
    src: int=0,
    comm: InfinicclComm = None,
    stream: infinirtStream_t = None,
):
    if comm is None:
        raise InfinicclError("InfinicclComm is None")
    if not hasattr(comm, 'comm_ptr') or comm.comm_ptr is None:
        raise InfinicclError("NULL_POINTER: comm.comm_ptr is None")

    send_ptr = None
    recv_ptr = None
    try:
        # 修改点3：适配comm.get_rank()（若没有该方法，临时兼容）
        current_rank = comm.get_rank()
    except AttributeError:
        # 兜底：若comm无get_rank()，尝试从comm.rank获取（兼容之前的测试代码）
        if hasattr(comm, 'rank'):
            current_rank = comm.rank
        else:
            raise InfinicclError("InfinicclComm has no get_rank() or rank attribute")

    if src == current_rank:
        # src rank：复用张量指针，确保contiguous且指针非空
        tensor = tensor.contiguous()
        send_ptr = tensor.data_ptr()
        recv_ptr = tensor.data_ptr()
       
        if send_ptr is None or recv_ptr is None:
            raise InfinicclError("NULL_POINTER: src rank tensor.data_ptr() is None")
    else:
        # 非src rank：修复send_ptr=0的问题 → 改用tensor.data_ptr()（底层忽略发送）
        tensor = torch.empty_like(tensor, device=tensor.device, requires_grad=False).contiguous()
        send_ptr = tensor.data_ptr()  # 替换0 → 有效CUDA指针（底层不使用）
        recv_ptr = tensor.data_ptr()
        # 校验非src rank的指针非空
        if recv_ptr is None:
            raise InfinicclError("NULL_POINTER: non-src rank recv_ptr is None")

    if stream is None:
        stream = create_stream()
        auto_stream = True
    else:
        auto_stream = False
    
    buffer_ptr = tensor.data_ptr()  
    count = tensor.numel()
    dtype = TORCH_2_INFINI_TYPE.get(tensor.dtype, None)
    if dtype is None:
        raise InfinicclError(f"Unsupported dtype {tensor.dtype}")

    
    status = ccl_lib.infinicclBroadcast(
        buffer_ptr, count, dtype.value, src, comm.comm_ptr, stream    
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
            ptr,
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
