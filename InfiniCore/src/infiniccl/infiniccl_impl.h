// #ifndef INFINICCL_IMPL_H
// #define INFINICCL_IMPL_H

// #include "infiniccl.h"
// // // 必须包含此头文件，用于判断IMPL是否为空
// // #include <type_traits>

// struct InfinicclComm {
//     infiniDevice_t device_type;
//     int device_id; // the actual device ID, not rank number
//     void *comm;    // the actual communicator
//     int world_size;      // 新增：存储通信域大小
//     int rank;            // 新增：存储当前rank
// };

// struct InfinicclCommWindow {
//     infinicclComm_t comm;       // 关联的通信句柄
//     void* ptr;                  // 注册的缓冲区地址
//     size_t size;                // 缓冲区字节大小
//     int flags;                  // 注册标志位
// };

// #define INFINICCL_DEVICE_API(NAMSPACE, IMPL)                                            \
//     namespace infiniccl::NAMSPACE {                                                   \
//     infiniStatus_t commInitAll(                                                         \
//         infinicclComm_t *comms,                                                         \
//         int ndevice,                                                                    \
//         const int *device_ids) IMPL;                                                    \
//                                                                                         \
//     infiniStatus_t commDestroy(infinicclComm_t comm) IMPL;                              \
//                                                                                         \
//     infiniStatus_t allReduce(                                                           \
//         void *sendbuf,                                                                  \
//         void *recvbuf,                                                                  \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         infinicclReduceOp_t op,                                                         \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//                                                                                         \
//     infiniStatus_t getUniqueId(InfinicclUniqueId *id) IMPL;                             \
//                                                                                         \
//     infiniStatus_t commInitRank(infinicclComm_t *comm,                                  \
//                                 int nranks, InfinicclUniqueId uniqueId, int rank) IMPL; \
//                                                                                         \
//     infiniStatus_t allGather(                                                           \
//         void *sendbuf,                                                                  \
//         void *recvbuf,                                                                  \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//                                                                                         \
//     infiniStatus_t reduceScatter(                                                       \
//         void *sendbuf,                                                                  \
//         void *recvbuf,                                                                  \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         infinicclReduceOp_t op,                                                         \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//                                                                                         \
//     infiniStatus_t groupStart() IMPL;                                                   \
//     infiniStatus_t groupEnd() IMPL;                                                     \
//                                                                                         \
//                                                                                         \
//     infiniStatus_t broadcast(                                                           \
//         void *buffer,                                                                   \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         int root,                                                                       \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//                                                                                         \
//     infiniStatus_t commGetRank(infinicclComm_t comm, int* rank) IMPL;                   \
//     infiniStatus_t commGetSize(infinicclComm_t comm, int* size) IMPL;                   \
//     infiniStatus_t send(                                                                \
//         void *buf,                                                                      \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         int dst,                                                                        \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//                                                                                         \
//     infiniStatus_t recv(                                                                \
//         void *buf,                                                                      \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         int src,                                                                        \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//                                                                                         \
//     infiniStatus_t reduce(                                                              \
//         void *sendbuf,                                                                  \
//         void *recvbuf,                                                                  \
//         size_t count,                                                                   \
//         infiniDtype_t datatype,                                                         \
//         infinicclReduceOp_t op,                                                         \
//         int root,                                                                       \
//         infinicclComm_t comm,                                                           \
//         infinirtStream_t stream) IMPL;                                                  \
//     infinicclCommWindow_t commWindowRegister(                                           \
//         infinicclComm_t comm,                                                           \
//         void *ptr,                                                                      \
//         size_t size,                                                                    \
//         int flags) IMPL;                                                                \
//     infiniStatus_t commWindowDeregister(                                                \
//         infinicclComm_t comm,                                                           \
//         infinicclCommWindow_t window) IMPL;                                             \
//     };
    

// #define INFINICCL_DEVICE_API_IMPL(NAMSPACE) \
//     INFINICCL_DEVICE_API(NAMSPACE,)

// #define INFINICCL_DEVICE_API_NOOP(NAMSPACE) \
//     INFINICCL_DEVICE_API(NAMSPACE, { return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED; }); \
//     namespace infiniccl::NAMSPACE { infinicclCommWindow_t commWindowRegister(...) { return nullptr; } }

//     // INFINICCL_DEVICE_API(NAMSPACE, { return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED; })




// #endif // INFINICCL_IMPL_H



#ifndef INFINICCL_IMPL_H
#define INFINICCL_IMPL_H

#include "infiniccl.h"

struct InfinicclComm {
    infiniDevice_t device_type;
    int device_id;
    void *comm;
    int world_size;
    int rank;
};

struct InfinicclCommWindow {
    infinicclComm_t comm;
    void* ptr;
    size_t size;
    int flags;
};

// ========== 改动1：拆分通用宏为「基础函数+window函数」 ==========
#define INFINICCL_BASE_API(NAMSPACE, IMPL) \
    namespace infiniccl::NAMSPACE { \
    infiniStatus_t commInitAll(infinicclComm_t *comms, int ndevice, const int *device_ids) IMPL; \
    infiniStatus_t commDestroy(infinicclComm_t comm) IMPL; \
    infiniStatus_t allReduce(void *sendbuf, void *recvbuf, size_t count, infiniDtype_t datatype, infinicclReduceOp_t op, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t getUniqueId(InfinicclUniqueId *id) IMPL; \
    infiniStatus_t commInitRank(infinicclComm_t *comm, int nranks, InfinicclUniqueId uniqueId, int rank) IMPL; \
    infiniStatus_t allGather(void *sendbuf, void *recvbuf, size_t count, infiniDtype_t datatype, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t reduceScatter(void *sendbuf, void *recvbuf, size_t count, infiniDtype_t datatype, infinicclReduceOp_t op, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t groupStart() IMPL; \
    infiniStatus_t groupEnd() IMPL; \
    infiniStatus_t broadcast(void *buffer, size_t count, infiniDtype_t datatype, int root, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t commGetRank(infinicclComm_t comm, int* rank) IMPL; \
    infiniStatus_t commGetSize(infinicclComm_t comm, int* size) IMPL; \
    infiniStatus_t send(void *buf, size_t count, infiniDtype_t datatype, int dst, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t recv(void *buf, size_t count, infiniDtype_t datatype, int src, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t reduce(void *sendbuf, void *recvbuf, size_t count, infiniDtype_t datatype, infinicclReduceOp_t op, int root, infinicclComm_t comm, infinirtStream_t stream) IMPL; \
    infiniStatus_t commWindowDeregister(infinicclComm_t comm, infinicclCommWindow_t window) IMPL; \
    };

// window函数单独宏（返回指针）
#define INFINICCL_WINDOW_API(NAMSPACE, IMPL) \
    namespace infiniccl::NAMSPACE { \
    infinicclCommWindow_t commWindowRegister(infinicclComm_t comm, void *ptr, size_t size, int flags) IMPL; \
    };

// 保留原有宏名，合并两个子宏（兼容原有调用）
#define INFINICCL_DEVICE_API(NAMSPACE, IMPL) \
    INFINICCL_BASE_API(NAMSPACE, IMPL) \
    INFINICCL_WINDOW_API(NAMSPACE, IMPL)

// ========== 改动2：调整IMPL/NOOP宏，适配不同返回类型 ==========
#define INFINICCL_DEVICE_API_IMPL(NAMSPACE) \
    INFINICCL_BASE_API(NAMSPACE, ;) \
    INFINICCL_WINDOW_API(NAMSPACE, ;)

#define INFINICCL_DEVICE_API_NOOP(NAMSPACE) \
    INFINICCL_BASE_API(NAMSPACE, { return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED; }) \
    INFINICCL_WINDOW_API(NAMSPACE, { return nullptr; })

#endif // INFINICCL_IMPL_H