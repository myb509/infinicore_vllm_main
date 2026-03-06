#include "infiniccl_cuda.h"

#include <cuda_runtime.h>
#include <iostream>
#include <nccl.h>
#include <vector>
#include <cstdlib>  // 用于abort

#include "../../utils.h"

#define CHECK_NCCL(API__) CHECK_INTERNAL(API__, ncclSuccess)

inline cudaStream_t getCudaStream(infinirtStream_t stream) {
    if (stream == nullptr) {
        return 0;
    }
    return static_cast<cudaStream_t>(stream);
}

inline ncclDataType_t getNcclDtype(infiniDtype_t datatype) {
    switch (datatype) {
    case INFINI_DTYPE_F32:
        return ncclFloat;
    case INFINI_DTYPE_F16:
        return ncclHalf;
    case INFINI_DTYPE_BF16:
        return ncclBfloat16;
    default:
        std::abort();
        return ncclHalf;
    }
}

inline ncclRedOp_t getNcclRedOp(infinicclReduceOp_t op) {
    switch (op) {
    case INFINICCL_SUM:
        return ncclSum;
    case INFINICCL_PROD:
        return ncclProd;
    case INFINICCL_MAX:
        return ncclMax;
    case INFINICCL_MIN:
        return ncclMin;
    case INFINICCL_AVG:
        return ncclAvg;
    default:
        std::abort();
        return ncclSum;
    }
}

inline ncclComm_t getNcclComm(infinicclComm_t comm) {
    return static_cast<ncclComm_t>(comm->comm);
}



namespace infiniccl::cuda {

infiniStatus_t getUniqueId(InfinicclUniqueId *id) {
    CHECK_NCCL(ncclGetUniqueId(reinterpret_cast<ncclUniqueId *>(id->data)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitRank(
    infinicclComm_t *comm,
    int nranks,
    InfinicclUniqueId uniqueId,
    int rank) {
    ncclComm_t nccl_comm;
    CHECK_NCCL(
        ncclCommInitRank(
            &nccl_comm,
            nranks,
            *(reinterpret_cast<ncclUniqueId *>(uniqueId.data)),
            rank));
    *comm = new InfinicclComm{INFINI_DEVICE_NVIDIA, rank, (void *)(nccl_comm)};

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitAll(
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {

    // 极简参数校验（只防空指针）
    if (comms == nullptr || device_ids == nullptr || ndevice <= 0) {
        return INFINI_STATUS_BAD_PARAM;
    }

    std::vector<ncclComm_t> nccl_comms(ndevice);
    CHECK_NCCL(ncclCommInitAll(nccl_comms.data(), ndevice, (int const *)device_ids));

    for (int i = 0; i < ndevice; i++) {
        comms[i] = new InfinicclComm{INFINI_DEVICE_NVIDIA, device_ids[i],(void *)(nccl_comms[i]), ndevice, i /*rank*/};
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commDestroy(infinicclComm_t comm) {
    CHECK_NCCL(ncclCommDestroy(getNcclComm(comm)));
    delete comm;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetRank(infinicclComm_t comm, int* rank) {
    if (comm == nullptr || rank == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (((struct InfinicclComm*)comm)->device_type != INFINI_DEVICE_NVIDIA) {
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
    *rank = ((struct InfinicclComm*)comm)->rank;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetSize(infinicclComm_t comm, int* size) {
    if (comm == nullptr || size == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (((struct InfinicclComm*)comm)->device_type != INFINI_DEVICE_NVIDIA) {
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
    *size = ((struct InfinicclComm*)comm)->world_size;
    return INFINI_STATUS_SUCCESS;
}
infiniStatus_t allReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    CHECK_NCCL(ncclAllReduce(sendbuf, recvbuf, count, getNcclDtype(datatype),
                             getNcclRedOp(op), getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t allGather(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    // NCCL allGather：sendbuf是单rank数据，recvbuf是聚合所有rank的数据（总大小=count*nranks）
    CHECK_NCCL(ncclAllGather(sendbuf, recvbuf, count, getNcclDtype(datatype),
                             getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t reduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclReduceOp_t op,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    // NCCL reduce：将所有rank的sendbuf归约到root rank的recvbuf
    CHECK_NCCL(ncclReduce(sendbuf, recvbuf, count, getNcclDtype(datatype),
                          getNcclRedOp(op), root, getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}


infiniStatus_t broadcast(
    void *buffer,
    size_t count,
    infiniDtype_t datatype,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    // NCCL Bcast：将root rank的buffer广播到所有rank
    CHECK_NCCL(ncclBcast(buffer, count, getNcclDtype(datatype),
                         root, getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupStart() {
    // NCCL分组开始：后续集合操作会批量执行
    ncclGroupStart();
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupEnd() {
    // NCCL分组结束：执行所有分组内的操作
    ncclGroupEnd();
    return INFINI_STATUS_SUCCESS;
}


infiniStatus_t reduceScatter(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t datatype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    // NCCL reduceScatter：先归约所有rank的sendbuf，再分散到各rank的recvbuf（recvbuf大小=count）
    CHECK_NCCL(ncclReduceScatter(sendbuf, recvbuf, count, getNcclDtype(datatype),
                                 getNcclRedOp(op), getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t send(
    void *buf,
    size_t count,
    infiniDtype_t datatype,
    int dst,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    // NCCL send：点对点发送数据到目标rank
    CHECK_NCCL(ncclSend(buf, count, getNcclDtype(datatype),
                        dst, getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t recv(
    void *buf,
    size_t count,
    infiniDtype_t datatype,
    int src,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    // NCCL recv：从源rank点对点接收数据
    CHECK_NCCL(ncclRecv(buf, count, getNcclDtype(datatype),
                        src, getNcclComm(comm), getCudaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infinicclCommWindow_t commWindowRegister(
    infinicclComm_t comm,
    void *ptr,
    size_t size,
    int flags) {
    // 说明：NCCL本身无"Window注册"概念，此处为Infiniccl抽象层实现
    // 核心逻辑：创建Window结构体，保存通信句柄、缓冲区信息
    if (comm == nullptr || ptr == nullptr || size == 0) {
        std::abort();  // 非法参数直接终止（或返回错误码）
    }

    InfinicclCommWindow* window = new InfinicclCommWindow{
        comm,    // 关联的通信句柄
        ptr,     // 注册的缓冲区地址
        size,    // 缓冲区字节大小
        flags    // 注册标志位
    };

    return static_cast<infinicclCommWindow_t>(window);
}

infiniStatus_t commWindowDeregister(
    infinicclComm_t comm,
    infinicclCommWindow_t window) {
    // 说明：释放Window结构体资源
    if (window == nullptr || comm == nullptr) {
        return INFINI_STATUS_BAD_PARAM;  // 返回参数错误码
    }

    InfinicclCommWindow* win_ptr = static_cast<InfinicclCommWindow*>(window);
    // 校验Window所属的通信句柄匹配
    if (win_ptr->comm != comm) {
        return INFINI_STATUS_BAD_PARAM;
    }

    delete win_ptr;  // 释放Window内存
    return INFINI_STATUS_SUCCESS;
}

} // namespace infiniccl::cuda
