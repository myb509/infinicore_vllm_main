#ifndef __INFINICCL_API_H__
#define __INFINICCL_API_H__

#include "infinirt.h"

typedef enum {
    INFINICCL_SUM = 0,
    INFINICCL_PROD = 1,
    INFINICCL_MAX = 2,
    INFINICCL_MIN = 3,
    INFINICCL_AVG = 4,
} infinicclReduceOp_t;

struct InfinicclComm;

typedef struct InfinicclComm *infinicclComm_t;

struct InfinicclCommWindow;

typedef struct InfinicclCommWindow *infinicclCommWindow_t;

struct InfinicclUniqueId {
    // char data[128];
    char data[4108];
};

__C __export infiniStatus_t infinicclGetUniqueId(
    infiniDevice_t device_type,
    InfinicclUniqueId *id);

__C __export infiniStatus_t infinicclCommInitRank(
    infiniDevice_t device_type,
    infinicclComm_t *comm,
    int nranks,
    InfinicclUniqueId uniqueId,
    int rank);

__C __export infiniStatus_t infinicclCommInitAll(
    infiniDevice_t device_type,
    infinicclComm_t *comms,
    int ndevice,
    const int *device_ids);

__C __export infiniStatus_t infinicclCommDestroy(infinicclComm_t comm);

__C __export infiniStatus_t infinicclCommGetSize(infinicclComm_t comm, int* size);

__C __export infiniStatus_t infinicclCommGetRank(infinicclComm_t comm, int* rank);

__C __export infiniStatus_t infinicclAllReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream);

__C __export infiniStatus_t infinicclAllGather(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,
    infinicclComm_t comm,
    infinirtStream_t stream);


__C __export infiniStatus_t infinicclReduce(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,  
    infinicclReduceOp_t op,
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream);

__C __export infiniStatus_t infinicclBroadcast(
    void *buffer,
    size_t count,
    infiniDtype_t datatype, 
    int root,
    infinicclComm_t comm,
    infinirtStream_t stream);
__C __export infiniStatus_t infinicclGroupStart();
__C __export infiniStatus_t infinicclGroupEnd();

__C __export infiniStatus_t infinicclReduceScatter(
    void *sendbuf,
    void *recvbuf,
    size_t count,
    infiniDtype_t dataype,  
    infinicclReduceOp_t op,
    infinicclComm_t comm,
    infinirtStream_t stream);

__C __export infiniStatus_t infinicclSend(
    void *buf,
    size_t count,
    infiniDtype_t dataype,  
    int dst,
    infinicclComm_t comm,
    infinirtStream_t stream);

__C __export infiniStatus_t infinicclRecv(
    void *buf,
    size_t count,
    infiniDtype_t dataype,  
    int src,
    infinicclComm_t comm,
    infinirtStream_t stream);

__C __export infinicclCommWindow_t infinicclCommWindowRegister(
    infinicclComm_t comm,        // 通信上下文句柄
    void *ptr,                   // 待注册的缓冲区地址
    size_t size,                 // 缓冲区字节大小
    int flags);                  // 注册标志位（如1表示可读写）

__C __export infiniStatus_t infinicclCommWindowDeregister(
    infinicclComm_t comm,        // 通信上下文句柄
    infinicclCommWindow_t window);// 已注册的Window句柄

#endif
