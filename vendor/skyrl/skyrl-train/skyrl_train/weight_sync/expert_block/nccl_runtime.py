"""Check the actual NCCL shared library in a running CUDA worker."""

import ctypes
import os
from importlib.metadata import version
from pathlib import Path


def shared_nccl_path(maps: str) -> str:
    """Require one live mapping across all CUDA consumers in this worker."""
    paths = {line.split(maxsplit=5)[5] for line in maps.splitlines() if "/libnccl.so" in line}
    if len(paths) != 1:
        raise RuntimeError(f"Expected one mapped NCCL library, got {sorted(paths)}")
    return paths.pop()


def nccl_runtime() -> dict:
    """Read the loaded ABI without loading another copy. Torch reports its build headers."""
    path = shared_nccl_path(Path("/proc/self/maps").read_text())
    library = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
    code = ctypes.c_int()
    status = library.ncclGetVersion(ctypes.byref(code))
    if status:
        raise RuntimeError(f"ncclGetVersion failed with status {status} for {path}")
    major, remainder = divmod(code.value, 10000)
    minor, patch = divmod(remainder, 100)
    actual = f"{major}.{minor}.{patch}"
    expected = version("nvidia-nccl-cu13")
    if actual != expected:
        raise RuntimeError(f"Loaded NCCL {actual} at {path}, expected {expected}")
    return {"version": actual, "path": path}
