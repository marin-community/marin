# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU compilation and process isolation for fast_track parity tests."""

import multiprocessing
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import jax

# The optimization flag itself is not a JIT cache key. Keep these executables
# separate from code compiled with the process defaults.
_cpu_test_context = jax.make_user_context()


@contextmanager
def fast_cpu_compile() -> Iterator[None]:
    """Limit compiler work for small CPU programs that run only once or twice."""
    if jax.default_backend() != "cpu":
        yield
        return

    flag = "jax_disable_most_optimizations"
    previous = jax.config.read(flag)
    with _cpu_test_context(True):
        try:
            jax.config.update(flag, True)
            yield
        finally:
            jax.config.update(flag, previous)


def _init_cpu_worker() -> None:
    # XLA fixes the device count when it first initializes the CPU backend.
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_disable_most_optimizations", True)


def cpu_case_pool() -> ProcessPoolExecutor:
    """Reuse one four-device CPU runtime across a module's parity checks."""
    return ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=_init_cpu_worker
    )


def run_case(run: Callable[[str, str], None], case: str, tmp_path: Path, worker: ProcessPoolExecutor | None) -> Path:
    """Propagate CPU exceptions to pytest. Each ragged GPU executable needs a fresh process."""
    out = tmp_path / f"{case}.npz"
    if worker is not None:
        worker.submit(run, case, str(out)).result()
    else:
        result = subprocess.run(
            [sys.executable, "-m", run.__module__, case, str(out)], text=True, capture_output=True, check=False
        )
        assert result.returncode == 0, result.stderr[-4000:]
    return out
