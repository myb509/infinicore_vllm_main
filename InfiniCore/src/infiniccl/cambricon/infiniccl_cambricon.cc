#include "infiniccl_cambricon.h"

#include "../../utils.h"
#include <cncl.h>
#include <cnrt.h>
#include <iostream>
#include <vector>
#include <cstdlib> // 用于 abort

#define CHECK_CNCL(API__) CHECK_INTERNAL(API__, CNCL_RET_SUCCESS)

inline cnrtQueue_t getCambriconStream(infinirtStream_t stream) {
    if (stream == nullptr) {
        return (cnrtQueue_t)(0);
    }
    return static_cast<cnrtQueue_t>(stream);
}

inline cnclComm_t getCnclComm(infinicclComm_t comm) {
    return static_cast<cnclComm_t>(comm->comm);
}

inline cnclDataType_t getCnclDtype(infiniDtype_t datatype) {
    switch (datatype) {
    case INFINI_DTYPE_F32:
        return cnclFloat32;
    case INFINI_DTYPE_F16:
        return cnclFloat16;
    case INFINI_DTYPE_BF16:
        return cnclBfloat16;
    default:
        std::cerr << "Unsupported data type: " << datatype << std::endl;
        std::abort();
        return cnclFloat16;
    }
}

inline cnclReduceOp_t getCnclRedOp(infinicclReduceOp_t op) {
    switch (op) {
    case INFINICCL_SUM:
        return cnclSum;
    case INFINICCL_PROD:
        return cnclProd;
    case INFINICCL_MAX:
        return cnclMax;
    case INFINICCL_MIN:
        return cnclMin;
    default:
        std::abort();
        return cnclSum;
    }
}

namespace infiniccl::cambricon {

infiniStatus_t getUniqueId(InfinicclUniqueId *id) {
    CHECK_CNCL(cnclGetUniqueId(reinterpret_cast<cnclUniqueId *>(id->data)));
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitRank(
    infinicclComm_t *comm,
    int nranks,
    InfinicclUniqueId uniqueId,
    int rank) {
    
    cnclComm_t cncl_comm;
    CHECK_CNCL(
        cnclCommInitRank(
            &cncl_comm,
            nranks,
            *(reinterpret_cast<cnclUniqueId *>(uniqueId.data)),
            rank));
            
    // 假设当前进程已通过 cnrtSetDevice 绑定了对应的卡
    *comm = new InfinicclComm{INFINI_DEVICE_CAMBRICON, rank, (void *)(cncl_comm), nranks, rank};
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commInitAll(
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {

    std::vector<cnclComm_t> cncl_comms(ndevice);
    std::vector<int> rank_list(ndevice);

    for (int i = 0; i < ndevice; i++) {
        rank_list[i] = i;
        CHECK_INTERNAL(cnrtSetDevice(device_ids[i]), CNRT_RET_SUCCESS);
    }

    CHECK_CNCL(cnclInitComms(cncl_comms.data(), ndevice,
                             (int const *)device_ids, rank_list.data(),
                             ndevice, nullptr));

    for (int i = 0; i < ndevice; i++) {
        // comms[i] = new InfinicclComm{INFINI_DEVICE_CAMBRICON, device_ids[i], (void *)(cncl_comms[i])};
        comms[i] = new InfinicclComm{INFINI_DEVICE_CAMBRICON, device_ids[i], (void *)(cncl_comms[i]), ndevice, i};
    }

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commDestroy(infinicclComm_t comm) {
    CHECK_CNCL(cnclFreeComm(getCnclComm(comm)));
    delete comm;
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t commGetRank(infinicclComm_t comm, int* rank) {
    if (comm == nullptr || rank == nullptr) return INFINI_STATUS_NULL_POINTER;
    if (comm->device_type != INFINI_DEVICE_CAMBRICON) return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    *rank = comm->rank;
    return INFINI_STATUS_SUCCESS;
}

// 【新增】：获取 World Size
infiniStatus_t commGetSize(infinicclComm_t comm, int* size) {
    if (comm == nullptr || size == nullptr) return INFINI_STATUS_NULL_POINTER;
    if (comm->device_type != INFINI_DEVICE_CAMBRICON) return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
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

    CHECK_DTYPE(datatype, INFINI_DTYPE_F32, INFINI_DTYPE_F16, INFINI_DTYPE_BF16);

    CHECK_CNCL(cnclAllReduce(sendbuf, recvbuf, count, getCnclDtype(datatype),
                             getCnclRedOp(op), getCnclComm(comm),
                             getCambriconStream(stream)));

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

    CHECK_CNCL(cnclReduceScatter(sendbuf, recvbuf, count, getCnclDtype(datatype),
                                 getCnclRedOp(op), getCnclComm(comm),
                                 getCambriconStream(stream)));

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

    CHECK_CNCL(cnclBroadcast(buffer, count, getCnclDtype(datatype), root,
                             getCnclComm(comm), getCambriconStream(stream)));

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

    CHECK_CNCL(cnclAllGather(sendbuf, recvbuf, count, getCnclDtype(datatype),
                             getCnclComm(comm), getCambriconStream(stream)));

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

    CHECK_CNCL(cnclReduce(sendbuf, recvbuf, count, getCnclDtype(datatype),
                          getCnclRedOp(op), root, getCnclComm(comm),
                          getCambriconStream(stream)));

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

    CHECK_CNCL(cnclSend(buf, count, getCnclDtype(datatype), dst,
                        getCnclComm(comm), getCambriconStream(stream)));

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

    CHECK_CNCL(cnclRecv(buf, count, getCnclDtype(datatype), src,
                        getCnclComm(comm), getCambriconStream(stream)));

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupStart() {
    CHECK_CNCL(cnclGroupStart());
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t groupEnd() {
    CHECK_CNCL(cnclGroupEnd());
    return INFINI_STATUS_SUCCESS;
}

// --- 内存窗口算子 (Cambricon 特色原生支持) ---

infinicclCommWindow_t commWindowRegister(
    infinicclComm_t comm, void *ptr, size_t size, int flags) {
    
    if (comm == nullptr || ptr == nullptr || size == 0) std::abort();

    cnclWin_t cncl_win;
    // 使用寒武纪原生窗口创建接口，实现真正的 RMA 支持
    CHECK_CNCL(cnclWinCreate(ptr, size, getCnclComm(comm), &cncl_win));

    InfinicclCommWindow* window = new InfinicclCommWindow{
        comm, ptr, size, flags, (void*)cncl_win
    };

    return static_cast<infinicclCommWindow_t>(window);
}

infiniStatus_t commWindowDeregister(
    infinicclComm_t comm, infinicclCommWindow_t window) {
    
    if (window == nullptr || comm == nullptr) return INFINI_STATUS_BAD_PARAM;

    InfinicclCommWindow* win_ptr = static_cast<InfinicclCommWindow*>(window);
    
    // 释放寒武纪原生窗口资源
    cnclWin_t cncl_win = (cnclWin_t)(win_ptr->internal_handle);
    CHECK_CNCL(cnclWinFree(cncl_win));

    delete win_ptr;
    return INFINI_STATUS_SUCCESS;
}

} // namespace infiniccl::cambricon
