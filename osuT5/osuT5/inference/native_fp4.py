"""Optional compiled SM120 NVFP4 operator, loaded once per process."""
from functools import lru_cache
from pathlib import Path
import sys
import warnings

import torch


@lru_cache(maxsize=1)
def kernel():
    path = Path(__file__).with_name("nvfp4") / "build" / "p6_nvfp4.dll"
    if sys.platform != "win32" or not path.is_file():
        return None
    try:
        torch.ops.load_library(str(path))
    except OSError as exc:
        warnings.warn(f"NVFP4 extension could not load; rebuild against this PyTorch installation: {exc}",
                      RuntimeWarning)
        return None
    return torch.ops.p6_nvfp4.linear.default


def matmul(x, weight, scales, bias, alpha, out_features):
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    return kernel()(x, weight, scales, bias, alpha, out_features)
