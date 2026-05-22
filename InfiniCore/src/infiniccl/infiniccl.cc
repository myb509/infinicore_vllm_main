#include "infiniccl.h"

#include "./ascend/infiniccl_ascend.h"
#include "./cambricon/infiniccl_cambricon.h"
#include "./cuda/infiniccl_cuda.h"
#include "./kunlun/infiniccl_kunlun.h"
#include "./metax/infiniccl_metax.h"
#include "./moore/infiniccl_moore.h"

__C infiniStatus_t infinicclGetUniqueId(
    infiniDevice_t device_type,
    InfinicclUniqueId *id) {
#define GET_UNIQUE_ID(CASE_, NAMESPACE_) \
    case CASE_:                          \
        return infiniccl::NAMESPACE_::getUniqueId(id)
    switch (device_type) {
        GET_UNIQUE_ID(INFINI_DEVICE_NVIDIA, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_ILUVATAR, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_QY, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_HYGON, cuda);
        GET_UNIQUE_ID(INFINI_DEVICE_ASCEND, ascend); // 补充昇腾
        GET_UNIQUE_ID(INFINI_DEVICE_CAMBRICON, cambricon);
        GET_UNIQUE_ID(INFINI_DEVICE_METAX, metax);
        GET_UNIQUE_ID(INFINI_DEVICE_MOORE, moore);
        GET_UNIQUE_ID(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
}

__C infiniStatus_t infinicclCommInitRank(infiniDevice_t device_type, infinicclComm_t *comm, int nranks, InfinicclUniqueId uniqueId, int rank) {
#define COMM_INIT_RANK(CASE_, NAMESPACE_) \
    case CASE_:                           \
        return infiniccl::NAMESPACE_::commInitRank(comm, nranks, uniqueId, rank);
    switch (device_type) {
        COMM_INIT_RANK(INFINI_DEVICE_NVIDIA, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_QY, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_HYGON, cuda);
        COMM_INIT_RANK(INFINI_DEVICE_ASCEND, ascend); // 补充昇腾
        COMM_INIT_RANK(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_INIT_RANK(INFINI_DEVICE_METAX, metax);
        COMM_INIT_RANK(INFINI_DEVICE_MOORE, moore);
        COMM_INIT_RANK(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
}

__C infiniStatus_t infinicclCommInitAll(
    infiniDevice_t device_type,
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids) {

#define COMM_INIT_ALL(CASE_, NAMESPACE_) \
    case CASE_:                          \
        return infiniccl::NAMESPACE_::commInitAll(comms, ndevice, device_ids)

    switch (device_type) {
        COMM_INIT_ALL(INFINI_DEVICE_NVIDIA, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_QY, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_HYGON, cuda);
        COMM_INIT_ALL(INFINI_DEVICE_ASCEND, ascend);
        COMM_INIT_ALL(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_INIT_ALL(INFINI_DEVICE_METAX, metax);
        COMM_INIT_ALL(INFINI_DEVICE_MOORE, moore);
        COMM_INIT_ALL(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }

#undef COMM_INIT_ALL
}

__C infiniStatus_t infinicclCommDestroy(infinicclComm_t comm) {
    if (comm == nullptr) {
        return INFINI_STATUS_SUCCESS;
    }

#define COMM_DESTROY(CASE_, NAMESPACE_) \
    case CASE_:                         \
        return infiniccl::NAMESPACE_::commDestroy(comm)

    switch (comm->device_type) {
        COMM_DESTROY(INFINI_DEVICE_NVIDIA, cuda);
        COMM_DESTROY(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_DESTROY(INFINI_DEVICE_QY, cuda);
        COMM_DESTROY(INFINI_DEVICE_HYGON, cuda);
        COMM_DESTROY(INFINI_DEVICE_ASCEND, ascend);
        COMM_DESTROY(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_DESTROY(INFINI_DEVICE_METAX, metax);
        COMM_DESTROY(INFINI_DEVICE_MOORE, moore);
        COMM_DESTROY(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef COMM_DESTROY
}


__C infiniStatus_t infinicclAllReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define ALL_REDUCE(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::allReduce(sendbuf, recvbuf, count, dataype, op, comm, stream)

    switch (comm->device_type) {
        ALL_REDUCE(INFINI_DEVICE_NVIDIA, cuda);
        ALL_REDUCE(INFINI_DEVICE_ILUVATAR, cuda);
        ALL_REDUCE(INFINI_DEVICE_QY, cuda);
        ALL_REDUCE(INFINI_DEVICE_HYGON, cuda);
        ALL_REDUCE(INFINI_DEVICE_ASCEND, ascend);
        ALL_REDUCE(INFINI_DEVICE_CAMBRICON, cambricon);
        ALL_REDUCE(INFINI_DEVICE_METAX, metax);
        ALL_REDUCE(INFINI_DEVICE_MOORE, moore);
        ALL_REDUCE(INFINI_DEVICE_KUNLUN, kunlun);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef ALL_REDUCE
}
__C infiniStatus_t infinicclCommGetSize(
    infinicclComm_t comm,
    int* size) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (size == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define COMM_GET_SIZE(CASE_, NAMESPACE_) \
    case CASE_:                          \
        return infiniccl::NAMESPACE_::commGetSize(comm, size)

    switch (comm->device_type) {
        COMM_GET_SIZE(INFINI_DEVICE_NVIDIA, cuda);
        COMM_GET_SIZE(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_GET_SIZE(INFINI_DEVICE_QY, cuda);
        COMM_GET_SIZE(INFINI_DEVICE_HYGON, cuda);
        COMM_GET_SIZE(INFINI_DEVICE_ASCEND, ascend);
        COMM_GET_SIZE(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_GET_SIZE(INFINI_DEVICE_METAX, metax);
        COMM_GET_SIZE(INFINI_DEVICE_MOORE, moore);
        COMM_GET_SIZE(INFINI_DEVICE_KUNLUN, kunlun);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef COMM_GET_SIZE
}

__C infiniStatus_t infinicclCommGetRank(
    infinicclComm_t comm,
    int* rank) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }
    if (rank == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define COMM_GET_RANK(CASE_, NAMESPACE_) \
    case CASE_:                          \
        return infiniccl::NAMESPACE_::commGetRank(comm, rank)

    switch (comm->device_type) {
        COMM_GET_RANK(INFINI_DEVICE_NVIDIA, cuda);
        COMM_GET_RANK(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_GET_RANK(INFINI_DEVICE_QY, cuda);
        COMM_GET_RANK(INFINI_DEVICE_HYGON, cuda);
        COMM_GET_RANK(INFINI_DEVICE_ASCEND, ascend);
        COMM_GET_RANK(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_GET_RANK(INFINI_DEVICE_METAX, metax);
        COMM_GET_RANK(INFINI_DEVICE_MOORE, moore);
        COMM_GET_RANK(INFINI_DEVICE_KUNLUN, kunlun);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef COMM_GET_RANK
}

__C infiniStatus_t infinicclAllGather(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define ALL_GATHER(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::allGather(sendbuf, recvbuf, count, dataype, comm, stream)

    switch (comm->device_type) {
        ALL_GATHER(INFINI_DEVICE_NVIDIA, cuda);
        ALL_GATHER(INFINI_DEVICE_ILUVATAR, cuda);
        ALL_GATHER(INFINI_DEVICE_QY, cuda);
        ALL_GATHER(INFINI_DEVICE_HYGON, cuda);
        ALL_GATHER(INFINI_DEVICE_ASCEND, ascend);
        ALL_GATHER(INFINI_DEVICE_CAMBRICON, cambricon);
        ALL_GATHER(INFINI_DEVICE_METAX, metax);
        ALL_GATHER(INFINI_DEVICE_MOORE, moore);
        ALL_GATHER(INFINI_DEVICE_KUNLUN, kunlun);

    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef ALL_GATHER
}
__C infiniStatus_t infinicclReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define REDUCE(CASE_, NAMESPACE_) \
    case CASE_:                   \
        return infiniccl::NAMESPACE_::reduce(sendbuf, recvbuf, count, dataype, op, root, comm, stream)

    switch (comm->device_type) {
        REDUCE(INFINI_DEVICE_NVIDIA, cuda);
        REDUCE(INFINI_DEVICE_ILUVATAR, cuda);
        REDUCE(INFINI_DEVICE_QY, cuda);
        REDUCE(INFINI_DEVICE_HYGON, cuda);
        REDUCE(INFINI_DEVICE_ASCEND, ascend);
        REDUCE(INFINI_DEVICE_CAMBRICON, cambricon);
        REDUCE(INFINI_DEVICE_METAX, metax);
        REDUCE(INFINI_DEVICE_MOORE, moore);
        REDUCE(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef REDUCE
}

__C infiniStatus_t infinicclBroadcast(
    void *buffer,
    size_t count,
    infiniDtype_t datatype,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define BROADCAST(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::broadcast(buffer, count, datatype, root, comm, stream)

    switch (comm->device_type) {
        BROADCAST(INFINI_DEVICE_NVIDIA, cuda);
        BROADCAST(INFINI_DEVICE_ILUVATAR, cuda);
        BROADCAST(INFINI_DEVICE_QY, cuda);
        BROADCAST(INFINI_DEVICE_HYGON, cuda);
        BROADCAST(INFINI_DEVICE_ASCEND, ascend);
        BROADCAST(INFINI_DEVICE_CAMBRICON, cambricon);
        BROADCAST(INFINI_DEVICE_METAX, metax);
        BROADCAST(INFINI_DEVICE_MOORE, moore);
        BROADCAST(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef BROADCAST
}

__C infiniStatus_t infinicclGroupStart() {
    // 注：GroupStart无comm参数，默认优先支持CUDA（可扩展为"获取当前设备类型"逻辑）
    // 若需多设备支持，需补充 get_current_device_type() 函数
    // return infiniccl::cuda::groupStart();

    // 完整多设备版本（需实现 get_current_device_type）：
    /*
    infiniDevice_t curr_dev = get_current_device_type();
#define GROUP_START(CASE_, NAMESPACE_) \
    case CASE_:                         \
        return infiniccl::NAMESPACE_::groupStart()
    switch (curr_dev) {
        GROUP_START(INFINI_DEVICE_NVIDIA, cuda);
        GROUP_START(INFINI_DEVICE_ILUVATAR, cuda);
        // 其他设备扩展
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef GROUP_START
    */
   #if defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API) || defined(ENABLE_QY_API) || defined(ENABLE_HYGON_API)
    return infiniccl::cuda::groupStart();
#else
    return INFINI_STATUS_SUCCESS; // 纯国产机器编译时，直接 bypass
#endif
}

__C infiniStatus_t infinicclGroupEnd() {
    // 注：GroupEnd无comm参数，默认优先支持CUDA（可扩展为"获取当前设备类型"逻辑）
    // 若需多设备支持，需补充 get_current_device_type() 函数
    // return infiniccl::cuda::groupEnd();

    // 完整多设备版本（需实现 get_current_device_type）：
    /*
    infiniDevice_t curr_dev = get_current_device_type();
#define GROUP_END(CASE_, NAMESPACE_) \
    case CASE_:                       \
        return infiniccl::NAMESPACE_::groupEnd()
    switch (curr_dev) {
        GROUP_END(INFINI_DEVICE_NVIDIA, cuda);
        GROUP_END(INFINI_DEVICE_ILUVATAR, cuda);
        // 其他设备扩展
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef GROUP_END
    */
   #if defined(ENABLE_NVIDIA_API) || defined(ENABLE_ILUVATAR_API) || defined(ENABLE_QY_API) || defined(ENABLE_HYGON_API)
    return infiniccl::cuda::groupEnd();
#else
    return INFINI_STATUS_SUCCESS;
#endif
}   

__C infiniStatus_t infinicclReduceScatter(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define REDUCE_SCATTER(CASE_, NAMESPACE_) \
    case CASE_:                           \
        return infiniccl::NAMESPACE_::reduceScatter(sendbuf, recvbuf, count, dataype, op, comm, stream)

    switch (comm->device_type) {
        REDUCE_SCATTER(INFINI_DEVICE_NVIDIA, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_ILUVATAR, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_QY, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_HYGON, cuda);
        REDUCE_SCATTER(INFINI_DEVICE_ASCEND, ascend);
        REDUCE_SCATTER(INFINI_DEVICE_CAMBRICON, cambricon);
        REDUCE_SCATTER(INFINI_DEVICE_METAX, metax);
        REDUCE_SCATTER(INFINI_DEVICE_MOORE, moore);
        REDUCE_SCATTER(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef REDUCE_SCATTER
}

__C infiniStatus_t infinicclSend(
    void *buf,
    size_t count,
    infiniDtype_t dataype,
    int dst,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define SEND(CASE_, NAMESPACE_) \
    case CASE_:                 \
        return infiniccl::NAMESPACE_::send(buf, count, dataype, dst, comm, stream)

    switch (comm->device_type) {
        SEND(INFINI_DEVICE_NVIDIA, cuda);
        SEND(INFINI_DEVICE_ILUVATAR, cuda);
        SEND(INFINI_DEVICE_QY, cuda);
        SEND(INFINI_DEVICE_HYGON, cuda);
        SEND(INFINI_DEVICE_ASCEND, ascend);
        SEND(INFINI_DEVICE_CAMBRICON, cambricon);
        SEND(INFINI_DEVICE_METAX, metax);
        SEND(INFINI_DEVICE_MOORE, moore);
        SEND(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef SEND
}

__C infiniStatus_t infinicclRecv(
    void *buf,
    size_t count,
    infiniDtype_t dataype,
    int src,
    infinicclComm_t comm,
    infinirtStream_t stream) {

    if (comm == nullptr) {
        return INFINI_STATUS_NULL_POINTER;
    }

#define RECV(CASE_, NAMESPACE_) \
    case CASE_:                 \
        return infiniccl::NAMESPACE_::recv(buf, count, dataype, src, comm, stream)

    switch (comm->device_type) {
        RECV(INFINI_DEVICE_NVIDIA, cuda);
        RECV(INFINI_DEVICE_ILUVATAR, cuda);
        RECV(INFINI_DEVICE_QY, cuda);
        RECV(INFINI_DEVICE_HYGON, cuda);
        RECV(INFINI_DEVICE_ASCEND, ascend);
        RECV(INFINI_DEVICE_CAMBRICON, cambricon);
        RECV(INFINI_DEVICE_METAX, metax);
        RECV(INFINI_DEVICE_MOORE, moore);
        RECV(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef RECV
}

__C infinicclCommWindow_t infinicclCommWindowRegister(
    infinicclComm_t comm,
    void *ptr,
    size_t size,
    int flags) {

    if (comm == nullptr) {
        return nullptr; // 空指针表示参数错误
    }

#define COMM_WINDOW_REGISTER(CASE_, NAMESPACE_) \
    case CASE_:                                 \
        return infiniccl::NAMESPACE_::commWindowRegister(comm, ptr, size, flags)

    switch (comm->device_type) {
        COMM_WINDOW_REGISTER(INFINI_DEVICE_NVIDIA, cuda);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_QY, cuda);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_HYGON, cuda);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_ASCEND, ascend);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_METAX, metax);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_MOORE, moore);
        COMM_WINDOW_REGISTER(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return nullptr;
    }
#undef COMM_WINDOW_REGISTER
}

__C infiniStatus_t infinicclCommWindowDeregister(
    infinicclComm_t comm,
    infinicclCommWindow_t window) {

    if (comm == nullptr || window == nullptr) {
        return INFINI_STATUS_BAD_PARAM;
    }

#define COMM_WINDOW_DEREGISTER(CASE_, NAMESPACE_) \
    case CASE_:                                   \
        return infiniccl::NAMESPACE_::commWindowDeregister(comm, window)

    switch (comm->device_type) {
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_NVIDIA, cuda);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_ILUVATAR, cuda);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_QY, cuda);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_HYGON, cuda);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_ASCEND, ascend);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_CAMBRICON, cambricon);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_METAX, metax);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_MOORE, moore);
        COMM_WINDOW_DEREGISTER(INFINI_DEVICE_KUNLUN, kunlun);
    default:
        return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
    }
#undef COMM_WINDOW_DEREGISTER
}