#ifndef INFINICCL_ASCEND_H_
#define INFINICCL_ASCEND_H_

#include "../infiniccl_impl.h"

// Windows does not support Ascend CANN/HCCL
#if defined(ENABLE_ASCEND_API) && defined(ENABLE_CCL) && !defined(_WIN32)
INFINICCL_DEVICE_API_IMPL(ascend)
#else
// INFINICCL_WINDOW_NOOP(ascend)
INFINICCL_DEVICE_API_NOOP(ascend)
#endif

#endif /* INFINICCL_ASCEND_H_ */



