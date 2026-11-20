# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Planner q0167 (infra j7834): the batched Newton-Schulz's path switch (``GRUG_NS_GRAM``) and its compare log, on CPU.
Off-GPU the trained path is XLA, so ``compare`` must leave the update bitwise unchanged, log quack_vs_xla = 0 and a
bf16-sized distance from the all-f32 iteration; ``xla`` must equal ``auto``; an unknown mode is refused."""

import json

import jax
import jax.numpy as jnp
import pytest

from experiments.grug.fast_track import grugmuon_stacked as gm


def _x(shape=(4, 64, 96)):
    return jax.random.normal(jax.random.PRNGKey(3), shape, jnp.float32)


@pytest.mark.skipif(jax.default_backend() == "gpu", reason="checks the off-GPU path")
def test_modes_agree_off_gpu_and_compare_logs(monkeypatch, tmp_path):
    out = tmp_path / "ns.jsonl"
    monkeypatch.setenv("GRUG_NS_COMPARE_OUT", str(out))
    results = {}
    for mode in ("auto", "xla", "compare"):
        monkeypatch.setenv("GRUG_NS_GRAM", mode)
        results[mode] = jax.jit(lambda x: gm._newtonschulz_batched_syrk(x, 5, 1e-7, "quintic"))(_x())
        jax.effects_barrier()
    assert bool(jnp.all(results["auto"] == results["xla"]))
    assert bool(jnp.all(results["auto"] == results["compare"]))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["shape"] == [4, 64, 96]
    assert rows[0]["quack_vs_xla"] == [0.0] * 4
    assert all(0.0 < v < 0.05 for v in rows[0]["quack_vs_f32"])
    assert rows[0]["quack_vs_f32"] == rows[0]["xla_vs_f32"]


def test_f32_reference_is_the_same_iteration():
    """The f32 reference of the compare log is the quintic iteration itself: close to the per-matrix bf16 NS."""
    x = _x((2, 96, 64))
    f32 = gm._newtonschulz_batched_core(
        x, 5, 1e-7, "quintic", gm._f32_symmetric_gemm, dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST
    )
    local = jnp.stack([gm._zeropower_via_newtonschulz_local(m, 5, 1e-7, "quintic") for m in x])
    assert f32.shape == x.shape
    assert float(jnp.max(gm._relative_frobenius(local, f32))) < 0.05


def test_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv("GRUG_NS_GRAM", "cutlass")
    with pytest.raises(ValueError, match="GRUG_NS_GRAM"):
        gm._newtonschulz_batched_syrk(_x(), 5, 1e-7, "quintic")
