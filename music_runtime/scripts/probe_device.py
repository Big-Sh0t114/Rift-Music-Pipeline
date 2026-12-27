"""Run in an isolated child. Keep driver and Torch imports out of the API process."""

import ctypes
import os
import sys


def cuda_visible() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "auto").strip() in {"", "-1"}:
        return False
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        return (
            driver.cuInit(0) == 0
            and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0
        )
    except (OSError, AttributeError):
        return False


def check_torch(component: str, device: str) -> str:
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    if (torch.version.cuda is not None) != (device == "cuda"):
        return "wrong_build"
    if component == "rift":
        import torchaudio  # noqa: F401
    else:
        import onnxruntime
        import torchvision  # noqa: F401

        if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
            return "invalid"
    try:
        if device == "cuda" and not torch.cuda.is_available():
            return "cuda_unusable"
        dtype = torch.float16 if component == "rift" and device == "cuda" else torch.float32
        x = torch.ones((16, 16), dtype=dtype, device=device)
        # Reading a result also synchronizes the CUDA kernel, catching unsupported architectures.
        if (x @ x).sum().item() != 4096:
            return "invalid"
        return "ok"
    except torch.OutOfMemoryError:
        return "busy"
    except RuntimeError:
        return "cuda_unusable" if device == "cuda" else "invalid"


if __name__ == "__main__":
    if sys.argv[1] == "hardware":
        print("cuda" if cuda_visible() else "cpu")
    else:
        print(check_torch(sys.argv[1], sys.argv[2]))
