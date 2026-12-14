"""Check the actual NCCL shared library in a running CUDA worker."""

import ctypes
import os
from pathlib import Path


def shared_nccl_path(maps: str) -> str:
    """Require one live mapping across all CUDA consumers in this worker."""
    paths = {line.split(maxsplit=5)[5] for line in maps.splitlines() if "/libnccl.so" in line}
    if len(paths) != 1:
        raise RuntimeError(f"Expected one mapped NCCL library, got {sorted(paths)}")
    return paths.pop()


def nccl_runtime(*, expected_version: str) -> dict[str, str]:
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
    if actual != expected_version:
        raise RuntimeError(f"Loaded NCCL {actual} at {path}, expected {expected_version}")
    return {"version": actual, "path": path}
