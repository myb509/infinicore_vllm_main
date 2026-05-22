#include "infiniccl_ascend.h"

#include "../../utils.h"

#include <acl/acl.h>
#include <hccl.h>

#include <iostream>
#include <vector>

#include <cstring> // 用于 std::memcpy

#define CHECK_HCCL(API__) CHECK_INTERNAL(API__, HCCL_SUCCESS)

inline aclrtStream getAscendStream(infinirtStream_t stream) {
    if (stream == nullptr) {
        return 0;
    }
    return static_cast<aclrtStream>(stream);
}

inline HcclComm getHcclComm(infinicclComm_t comm) {
    return static_cast<HcclComm>(comm->comm);
}

inline HcclDataType getAscendDtype(infiniDtype_t datatype) {
    switch (datatype) {
    case INFINI_DTYPE_F32:
        return HCCL_DATA_TYPE_FP32;
    case INFINI_DTYPE_F16:
        return HCCL_DATA_TYPE_FP16;
    case INFINI_DTYPE_BF16:
        return HCCL_DATA_TYPE_BFP16;
    default:
        std::cerr << "Unsupported data type: " << datatype << std::endl;
        std::abort();
        return HCCL_DATA_TYPE_FP16;
    }
}

inline HcclReduceOp getHcclRedOp(infinicclReduceOp_t op) {
    switch (op) {
    case INFINICCL_SUM:
        return HCCL_REDUCE_SUM;
    case INFINICCL_PROD:
        return HCCL_REDUCE_PROD;
    case INFINICCL_MAX:
        return HCCL_REDUCE_MAX;
    case INFINICCL_MIN:
        return HCCL_REDUCE_MIN;
    default:
        std::abort();
        return HCCL_REDUCE_SUM;
    }
}

namespace infiniccl::ascend {

infiniStatus_t getUniqueId(InfinicclUniqueId *id) {
    HcclRootInfo rootInfo;
    // CHECK_HCCL(HcclGetRootInfo(&rootInfo));
    // // 假设 InfinicclUniqueId 的 data 数组大小（如 128 字节）足够容纳 HcclRootInfo
    // std::memcpy(id->data, &rootInfo, sizeof(HcclRootInfo));
    // return INFINI_STATUS_SUCCESS;

    // 1. 调用华为原生接口
    HcclResult res = HcclGetRootInfo(&rootInfo);
    if (res != HCCL_SUCCESS) {
        printf("HcclGetRootInfo failed with ret: %d\n", res);
        return INFINI_STATUS_INTERNAL_ERROR;
    }

    // 2. 检查我们的容器是否够大（之前我们改成了 8192，这里 sizeof(HcclRootInfo) 通常是 4108）
    if (sizeof(rootInfo) > 4108) {
        printf("InfinicclUniqueId is too small!\n");
        return INFINI_STATUS_INTERNAL_ERROR;
    }
    std::memcpy(id->data, &rootInfo, sizeof(HcclRootInfo));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitRank(
    infinicclComm_t *comm,
    int nranks,
    InfinicclUniqueId uniqueId,
    int rank) {
    HcclComm hccl_comm;
    HcclRootInfo rootInfo;
    std::memcpy(&rootInfo, uniqueId.data, sizeof(HcclRootInfo));

    CHECK_HCCL(HcclCommInitRootInfo(nranks, &rootInfo, rank, &hccl_comm));
    
    *comm = new InfinicclComm{INFINI_DEVICE_ASCEND, rank, (void *)(hccl_comm), nranks, rank};
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitAll(
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {
    // Ascend requires all devices to be initialized before calling HcclCommInitAll.
    for (int i = ndevice - 1; i >= 0; i--) {
        aclrtSetDevice(device_ids[i]);
    }

    std::vector<HcclComm> hccl_comms(ndevice);
    CHECK_HCCL(HcclCommInitAll(ndevice, (int32_t *)device_ids, hccl_comms.data()));

    for (int i = 0; i < ndevice; i++) {
        comms[i] = new InfinicclComm{INFINI_DEVICE_ASCEND, device_ids[i], (void *)(hccl_comms[i])};
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commDestroy(infinicclComm_t comm) {
    CHECK_HCCL(HcclCommDestroy(getHcclComm(comm)));
    delete comm;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetRank(infinicclComm_t comm, int* rank) {
    if (comm == nullptr || rank == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (((struct InfinicclComm*)comm)->device_type != INFINI_DEVICE_ASCEND) {
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
    *rank = ((struct InfinicclComm*)comm)->rank;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetSize(infinicclComm_t comm, int* size) {
    if (comm == nullptr || size == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (((struct InfinicclComm*)comm)->device_type != INFINI_DEVICE_ASCEND) {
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

    CHECK_HCCL(HcclAllReduce(sendbuf, recvbuf, (uint64_t)count,
                             getAscendDtype(datatype), getHcclRedOp(op),
                             getHcclComm(comm), getAscendStream(stream)));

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

    CHECK_HCCL(HcclAllGather(sendbuf, recvbuf, (uint64_t)count, 
                             getAscendDtype(datatype), 
                             getHcclComm(comm), getAscendStream(stream)));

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

    CHECK_HCCL(HcclReduce(sendbuf, recvbuf, (uint64_t)count, 
                          getAscendDtype(datatype), getHcclRedOp(op), 
                          root, getHcclComm(comm), getAscendStream(stream)));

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

    CHECK_HCCL(HcclBroadcast(buffer, (uint64_t)count, 
                             getAscendDtype(datatype), root, 
                             getHcclComm(comm), getAscendStream(stream)));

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

    CHECK_HCCL(HcclReduceScatter(sendbuf, recvbuf, (uint64_t)count, 
                                 getAscendDtype(datatype), getHcclRedOp(op), 
                                 getHcclComm(comm), getAscendStream(stream)));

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

    CHECK_HCCL(HcclSend(buf, (uint64_t)count, getAscendDtype(datatype),
                        dst, getHcclComm(comm), getAscendStream(stream)));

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

    CHECK_HCCL(HcclRecv(buf, (uint64_t)count, getAscendDtype(datatype),
                        src, getHcclComm(comm), getAscendStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupStart() {
    // HCCL doesn't typically require explicit group start/end like NCCL
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupEnd() {
    // HCCL doesn't typically require explicit group start/end like NCCL
    return INFINI_STATUS_SUCCESS;
}

infinicclCommWindow_t commWindowRegister(
    infinicclComm_t comm,
    void *ptr,
    size_t size,
    int flags) {
    if (comm == nullptr || ptr == nullptr || size == 0) {
        std::abort();
    }

    InfinicclCommWindow* window = new InfinicclCommWindow{
        comm, 
        ptr, 
        size, 
        flags 
    };

    return static_cast<infinicclCommWindow_t>(window);
}

infiniStatus_t commWindowDeregister(
    infinicclComm_t comm,
    infinicclCommWindow_t window) {
    if (window == nullptr || comm == nullptr) {
        return INFINI_STATUS_BAD_PARAM; 
    }

    InfinicclCommWindow* win_ptr = static_cast<InfinicclCommWindow*>(window);
    if (win_ptr->comm != comm) {
        return INFINI_STATUS_BAD_PARAM;
    }

    delete win_ptr; 
    return INFINI_STATUS_SUCCESS;
}

} // namespace infiniccl::ascend
