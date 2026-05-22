#include "infiniccl_moore.h"

#include "../../utils.h"

#include <mccl.h>
#include <musa_runtime.h>

#include <iostream>
#include <vector>
#include <cstdlib> // 用于 abort

#define CHECK_MCCL(API__) CHECK_INTERNAL(API__, mcclSuccess)

inline musaStream_t getMusaStream(infinirtStream_t stream) {
    if (stream == nullptr) {
        return 0;
    }
    return static_cast<musaStream_t>(stream);
}

inline mcclDataType_t getMcclDtype(infiniDtype_t datatype) {
    switch (datatype) {
    case INFINI_DTYPE_F32:
        return mcclFloat;
    case INFINI_DTYPE_F16:
        return mcclHalf;
    default:
        std::cerr << "Unsupported data type: " << datatype << std::endl;
        std::abort();
        return mcclHalf;
    }
}

inline mcclRedOp_t getMcclRedOp(infinicclReduceOp_t op) {
    switch (op) {
    case INFINICCL_SUM:
        return mcclSum;
    case INFINICCL_PROD:
        return mcclProd;
    case INFINICCL_MAX:
        return mcclMax;
    case INFINICCL_MIN:
        return mcclMin;
    case INFINICCL_AVG:
        return mcclAvg;
    default:
        std::abort();
        return mcclSum;
    }
}

inline mcclComm_t getMcclComm(infinicclComm_t comm) {
    return static_cast<mcclComm_t>(comm->comm);
}

namespace infiniccl::moore {

infiniStatus_t getUniqueId(InfinicclUniqueId *id) {
    // MCCL 获取 Unique ID
    CHECK_MCCL(mcclGetUniqueId(reinterpret_cast<mcclUniqueId *>(id->data)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitRank(
    infinicclComm_t *comm,
    int nranks,
    InfinicclUniqueId uniqueId,
    int rank) {
    
    mcclComm_t mccl_comm;
    CHECK_MCCL(
        mcclCommInitRank(
            &mccl_comm,
            nranks,
            *(reinterpret_cast<mcclUniqueId *>(uniqueId.data)),
            rank));
            
    *comm = new InfinicclComm{INFINI_DEVICE_MOORE, rank, (void *)(mccl_comm), nranks, rank};
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitAll(
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {

    std::vector<mcclComm_t> mccl_comms(ndevice);
    CHECK_MCCL(mcclCommInitAll(mccl_comms.data(), ndevice, (int const *)device_ids));

    for (int i = 0; i < ndevice; i++) {
        comms[i] = new InfinicclComm{INFINI_DEVICE_MOORE, device_ids[i], (void *)(mccl_comms[i]), ndevice, i};
        // comms[i] = new InfinicclComm{INFINI_DEVICE_MOORE, device_ids[i], (void *)(mccl_comms[i])};
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commDestroy(infinicclComm_t comm) {
    CHECK_MCCL(mcclCommDestroy(getMcclComm(comm)));
    delete comm;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetRank(infinicclComm_t comm, int* rank) {
    if (comm == nullptr || rank == nullptr) return INFINI_STATUS_NULL_POINTER;
    if (comm->device_type != INFINI_DEVICE_MOORE) return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    *rank = comm->rank;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetSize(infinicclComm_t comm, int* size) {
    if (comm == nullptr || size == nullptr) return INFINI_STATUS_NULL_POINTER;
    if (comm->device_type != INFINI_DEVICE_MOORE) return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    *size = comm->world_size;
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

    if (datatype != INFINI_DTYPE_F32 && datatype != INFINI_DTYPE_F16) {
        return INFINI_STATUS_BAD_PARAM;
    }

    CHECK_MCCL(mcclAllReduce(sendbuf, recvbuf, count, getMcclDtype(datatype),
                             getMcclRedOp(op), getMcclComm(comm), getMusaStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t allGather(
    void *sendbuf, void *recvbuf, size_t count,
    infiniDtype_t datatype, infinicclComm_t comm,
    infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
    CHECK_MCCL(mcclAllGather(sendbuf, recvbuf, count, getMcclDtype(datatype),
                             getMcclComm(comm), getMusaStream(stream)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t broadcast(
    void *buffer, size_t count,
    infiniDtype_t datatype, int root,
    infinicclComm_t comm, infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
    CHECK_MCCL(mcclBcast(buffer, count, getMcclDtype(datatype), root,
                         getMcclComm(comm), getMusaStream(stream)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t reduce(
    void *sendbuf, void *recvbuf, size_t count,
    infiniDtype_t datatype, infinicclReduceOp_t op, int root,
    infinicclComm_t comm, infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
    CHECK_MCCL(mcclReduce(sendbuf, recvbuf, count, getMcclDtype(datatype),
                          getMcclRedOp(op), root, getMcclComm(comm), getMusaStream(stream)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t reduceScatter(
    void *sendbuf, void *recvbuf, size_t count,
    infiniDtype_t datatype, infinicclReduceOp_t op,
    infinicclComm_t comm, infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
    CHECK_MCCL(mcclReduceScatter(sendbuf, recvbuf, count, getMcclDtype(datatype),
                                 getMcclRedOp(op), getMcclComm(comm), getMusaStream(stream)));
    return INFINI_STATUS_SUCCESS;
}

// --- 点对点算子 ---

infiniStatus_t send(
    void *buf, size_t count, infiniDtype_t datatype, int dst,
    infinicclComm_t comm, infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
    CHECK_MCCL(mcclSend(buf, count, getMcclDtype(datatype), dst,
                        getMcclComm(comm), getMusaStream(stream)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t recv(
    void *buf, size_t count, infiniDtype_t datatype, int src,
    infinicclComm_t comm, infinirtStream_t stream) {

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);
    CHECK_MCCL(mcclRecv(buf, count, getMcclDtype(datatype), src,
                        getMcclComm(comm), getMusaStream(stream)));
    return INFINI_STATUS_SUCCESS;
}

// --- 组通信算子 ---

infiniStatus_t groupStart() {
    CHECK_MCCL(mcclGroupStart());
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupEnd() {
    CHECK_MCCL(mcclGroupEnd());
    return INFINI_STATUS_SUCCESS;
}

// --- Window 算子 (抽象层实现) ---

infinicclCommWindow_t commWindowRegister(
    infinicclComm_t comm, void *ptr, size_t size, int flags) {
    
    // MCCL 目前没有暴露原生的 WinCreate (类似 CUDA NCCL)
    // 所以这里使用我们设计好的抽象层“软注册”逻辑
    if (comm == nullptr || ptr == nullptr || size == 0) {
        std::abort(); 
    }

    InfinicclCommWindow* window = new InfinicclCommWindow{
        comm, ptr, size, flags, nullptr // internal_handle 留空
    };

    return static_cast<infinicclCommWindow_t>(window);
}

infiniStatus_t commWindowDeregister(
    infinicclComm_t comm, infinicclCommWindow_t window) {
    
    if (window == nullptr || comm == nullptr) return INFINI_STATUS_BAD_PARAM;

    InfinicclCommWindow* win_ptr = static_cast<InfinicclCommWindow*>(window);
    if (win_ptr->comm != comm) {
        return INFINI_STATUS_BAD_PARAM;
    }

    delete win_ptr; 
    return INFINI_STATUS_SUCCESS;
}



} // namespace infiniccl::moore