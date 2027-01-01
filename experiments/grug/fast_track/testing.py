# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU compilation and process isolation for fast_track parity tests."""

import gc
import multiprocessing
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

# The optimization flag itself is not a JIT cache key. Keep these executables
# separate from code compiled with the process defaults.
_cpu_test_context = jax.make_user_context()


@contextmanager
def fast_cpu_compile() -> Iterator[None]:
    """Limit compiler work for small CPU programs that run only once or twice."""
    flag = "jax_disable_most_optimizations"
    # The isolated test process already uses this setting.
    if jax.default_backend() != "cpu" or jax.config.read(flag):
        yield
        return

    with _cpu_test_context(True):
        try:
            jax.config.update(flag, True)
            yield
        finally:
            jax.config.update(flag, False)


def _init_cpu_worker() -> None:
    # XLA reads these flags at backend startup. Keep them in this child process.
    # Wrapping individual instructions in loop fusions costs extra compilation
    # on these short CPU runs. Ordinary multi-op fusion stays enabled.
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_backend_extra_options" not in flags:
        option = "--xla_backend_extra_options=xla_cpu_disable_new_fusion_emitters=true"
        os.environ["XLA_FLAGS"] = f"{flags} {option}".strip()

    # Tracing a layer stack creates thousands of short-lived objects. Collect
    # less often while building the trace, without disabling cyclic GC.
    gen0, gen1, gen2 = gc.get_threshold()
    gc.set_threshold(10 * gen0, gen1, gen2)

    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", 4)
    jax.config.update("jax_disable_most_optimizations", True)


_cpu_pool = pytest.StashKey[ProcessPoolExecutor]()


def cpu_case_pool(session: pytest.Session) -> ProcessPoolExecutor:
    """Share one four-device JAX runtime across the CPU parity tests in this pytest worker."""
    if _cpu_pool not in session.stash:
        pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=_init_cpu_worker
        )
        session.stash[_cpu_pool] = pool
        session.addfinalizer(pool.shutdown)
    return session.stash[_cpu_pool]


# Both GatedNorm and dispatch compare against the same plain and scanned models.
@eqx.filter_jit
@eqx.filter_value_and_grad
def expert_loss_and_grads(model, tokens, dtype):
    return model.next_token_loss(tokens, jnp.ones(tokens.shape, dtype))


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
