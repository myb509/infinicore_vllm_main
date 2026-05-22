import infinicore
import torch
import logging
import os
from .utils import print_once


def from_torch(torch_tensor):
    print_once(f"\033[93mUsing Custom from torch\033[0m")
    infini_type = infinicore.utils.to_infinicore_dtype(torch_tensor.dtype)
    # infini_device = infinicore.device(torch_tensor.device.type, 0)
   # 2. 动态获取张量所在的设备类型 (如 "npu") 和设备号 (如 0, 1)
    device_type_str = torch_tensor.device.type
    device_index = torch_tensor.device.index if torch_tensor.device.index is not None else 0
  

    infini_device = infinicore.device(device_type_str, device_index)
    return infinicore.Tensor(
        infinicore.lib._infinicore.strided_from_blob(
            torch_tensor.data_ptr(),
            list(torch_tensor.shape),
            list(torch_tensor.stride()),
            dtype=infini_type._underlying,
            device=infini_device._underlying,
        ),
        _torch_ref=torch_tensor,
    )


infinicore.from_torch = from_torch
infinicore.Tensor.from_torch = from_torch
