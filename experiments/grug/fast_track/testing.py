# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU compilation and process isolation for fast_track parity tests."""

import gc
import multiprocessing
import os
import runpy
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from experiments.grug.fast_track.model import Block

_GEN0_THRESHOLD_MULTIPLIER = 10
_DISABLE_OPTIMIZATIONS = "jax_disable_most_optimizations"

# The optimization flag itself is not a JIT cache key. Keep these executables
# separate from code compiled with the process defaults.
_cpu_test_context = jax.make_user_context()


@contextmanager
def fast_cpu_compile() -> Iterator[None]:
    """Limit compiler work for small CPU programs that run only once or twice."""
    # The isolated test process already uses this setting.
    if jax.default_backend() != "cpu" or jax.config.read(_DISABLE_OPTIMIZATIONS):
        yield
        return

    gen0, gen1, gen2 = gc.get_threshold()
    with _cpu_test_context(True):
        try:
            gc.set_threshold(_GEN0_THRESHOLD_MULTIPLIER * gen0, gen1, gen2)
            jax.config.update(_DISABLE_OPTIMIZATIONS, True)
            yield
        finally:
            jax.config.update(_DISABLE_OPTIMIZATIONS, False)
            gc.set_threshold(gen0, gen1, gen2)


def _init_cpu_worker() -> None:
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", 4)
    # XLA reads these flags at backend startup. Keep them in this child process.
    # Wrapping individual instructions in loop fusions costs extra compilation
    # on these short CPU runs. Ordinary multi-op fusion stays enabled.
    flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_backend_extra_options" not in flags:
        option = "--xla_backend_extra_options=xla_cpu_disable_new_fusion_emitters=true"
        flags = f"{flags} {option}"
    # Pytest workers already compile in parallel. Avoid splitting each small
    # executable across LLVM modules and linking them back together.
    if "--xla_cpu_parallel_codegen_split_count" not in flags:
        flags += " --xla_cpu_parallel_codegen_split_count=1"
    os.environ["XLA_FLAGS"] = flags.strip()

    # Tracing a layer stack creates thousands of short-lived objects. Collect
    # less often while building the trace, without disabling cyclic GC.
    gen0, gen1, gen2 = gc.get_threshold()
    gc.set_threshold(_GEN0_THRESHOLD_MULTIPLIER * gen0, gen1, gen2)

    jax.config.update(_DISABLE_OPTIMIZATIONS, True)

    # Each unrolled layer repeats these two branches. Trace them once per
    # signature in this child, keeping the outer loss and its gradient jitted.
    Block.attn_branch = eqx.filter_jit(Block.attn_branch)
    Block.mlp_branch = eqx.filter_jit(Block.mlp_branch)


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


def run_model_check(request: pytest.FixtureRequest, check: Callable, *args) -> None:
    """Share CPU compilation across tests that build a one-device mesh. Run accelerator checks in place."""
    if jax.default_backend() == "cpu":
        cpu_case_pool(request.session).submit(check, *args).result()
    else:
        check(*args)


# Pytest can collect tests outside Python packages. Import by file path
# once per child so those tests can reuse their module-level JITs.
@cache
def _test_module(path: str) -> dict:
    return runpy.run_path(path)


def run_cpu_test(path: str, name: str, *args) -> None:
    _test_module(path)[name](*args)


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
