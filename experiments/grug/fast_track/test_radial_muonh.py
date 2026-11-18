# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``radial_muonh`` (nonsi / softcap): routing, the scale-invariant frozen set, the radius rule, and flag-off identity."""

import dataclasses
import functools
import json
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from experiments.grug.fast_track import model as model_module
from experiments.grug.fast_track.heuristic import MoeHeuristic
from experiments.grug.fast_track.model import GrugModelConfig, LocalMixer, Transformer
from experiments.grug.fast_track.optimizer import RADIAL_FROZEN, scale_with_grug_muonh
from experiments.grug.fast_track.radial_muonh import radial_muonh
from experiments.grug.moe.kda import chunk_kda

_HIDDEN = 64
_SEQ = 128
_BATCH = 2
_MUONH_LABELS = {"muonh", "muonh_radial", "kda_beta", "kda_beta_radial"}


def _config() -> GrugModelConfig:
    """Tiny model with the recipe's switches that decide scale invariance: MLA global layers with weightless q/k
    norms (``mla_q_norm``, ``mla_k_norm``, no ``qk_norm``) and SConv on k, KDA local layers, latent MoE, GatedNorms."""
    return GrugModelConfig(
        vocab_size=128,
        hidden_dim=_HIDDEN,
        intermediate_dim=_HIDDEN // 2,
        shared_expert_intermediate_dim=_HIDDEN // 2,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_token=2,
        latent_dim=_HIDDEN // 2,
        dense_mlp=False,
        num_layers=4,
        num_heads=2,
        num_kv_heads=2,
        local_kv_heads=None,
        global_kv_heads=None,
        head_dim=16,
        max_seq_len=_SEQ,
        sliding_window=_SEQ,
        global_every=2,
        capacity_factor=8.0,
        pooled_transport_capacity_factor=8.0,
        initializer_std=0.5 / math.sqrt(_HIDDEN),
        qk_norm=False,
        mla_q_norm=True,
        mla_k_norm=True,
        qk_mult=1.0,
        sconv_sites=("attn", "mlp"),
        mla=True,
        mla_kv_latent_dim=32,
        inkling_relpos=True,
        rel_dim=4,
        rel_extent=8,
        attn_res=True,
        attn_res_num_blocks=2,
        local_mixer=LocalMixer.KDA,
    )


@pytest.fixture
def fp32_kda_kernel(monkeypatch):
    monkeypatch.setattr(model_module, "chunk_kda", functools.partial(chunk_kda, matmul_dtype=jnp.float32))


@pytest.fixture
def mesh() -> Mesh:
    return Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )


def _optimizer(**settings):
    base = MoeHeuristic().build_optimizer_config(num_train_steps=100, batch_size=8, hidden_dim=_HIDDEN, seq_len=_SEQ)
    return dataclasses.replace(base, **settings)


def _labels(optimizer, params) -> dict[str, str]:
    mask = optimizer.create_mask(params)
    return {jax.tree_util.keystr(path): label for path, label in jax.tree_util.tree_flatten_with_path(mask)[0]}


def _dotted(keystr_name: str) -> str:
    return keystr_name.lstrip(".").replace("['", "").replace("']", "").lower()


def _model(mesh):
    with jax.set_mesh(mesh):
        return Transformer.init(_config(), key=jax.random.key(0))


def test_flag_off_keeps_the_recipe_groups(mesh):
    params = eqx.filter(_model(mesh), eqx.is_array)
    off = _optimizer()
    assert off.radial_muonh is None and off.radial_muonh_cap == 0.0
    labels = _labels(off, params)
    assert labels == {
        jax.tree_util.keystr(p): label
        for p, label in jax.tree_util.tree_flatten_with_path(off._base_mask(params))[0]
    }
    assert not {"muonh_radial", "kda_beta_radial"} & set(labels.values())


def test_config_validation():
    with pytest.raises(ValueError):
        _optimizer(radial_muonh="bogus")
    with pytest.raises(ValueError):
        _optimizer(radial_muonh="softcap")  # needs a cap
    with pytest.raises(ValueError):
        _optimizer(radial_muonh="nonsi", radial_muonh_cap=2.0)


def test_routing(mesh):
    """nonsi: every MuonH sphere but the frozen set learns a radius, kda_beta included. softcap: kda_beta stays plain."""
    params = eqx.filter(_model(mesh), eqx.is_array)
    base = _labels(_optimizer(), params)
    nonsi = _labels(_optimizer(radial_muonh="nonsi"), params)
    softcap = _labels(_optimizer(radial_muonh="softcap", radial_muonh_cap=2.0), params)
    table = []
    for name, label in base.items():
        frozen = bool(RADIAL_FROZEN.search(_dotted(name)))
        if label == "muonh":
            expect_nonsi = expect_softcap = "muonh" if frozen else "muonh_radial"
        elif label == "kda_beta":
            expect_nonsi, expect_softcap = "kda_beta_radial", "kda_beta"
        else:
            expect_nonsi = expect_softcap = label
        assert nonsi[name] == expect_nonsi, name
        assert softcap[name] == expect_softcap, name
        if label in _MUONH_LABELS:
            table.append((name, label, nonsi[name], softcap[name]))
    print("radial_muonh routing (leaf, recipe group, nonsi, softcap):")
    for row in table:
        print("  " + " | ".join(row))
    frozen_names = {_dotted(n) for n, base_label, *_ in table if base_label == "muonh" and RADIAL_FROZEN.search(_dotted(n))}
    assert frozen_names == {
        "stacked_blocks.stacked.attn.w_dkv",
        "stacked_blocks.stacked.attn.w_q",
        "stacked_blocks.stacked.attn.w_uk",
        "stacked_blocks.stacked.mlp.w_latent_down",
        "kda_blocks.stacked.mlp.w_latent_down",
    }, frozen_names


@pytest.mark.timeout(1200)
def test_frozen_set_is_exactly_the_scale_invariant_muonh_set(mesh, fp32_kda_kernel):
    """Scale each MuonH leaf by 1.7: the model's output must be unchanged for exactly the frozen leaves."""
    model = _model(mesh)
    params = eqx.filter(model, eqx.is_array)
    labels = _labels(_optimizer(), params)
    tokens = jax.random.randint(jax.random.key(2), (_BATCH, _SEQ), 0, _config().vocab_size)

    with jax.set_mesh(mesh):

        @eqx.filter_jit
        def output(m):
            return m(tokens)[0].astype(jnp.float32)

        reference = output(model)
        flat, treedef = jax.tree_util.tree_flatten_with_path(model)
        changes = {}
        for i, (path, leaf) in enumerate(flat):
            name = jax.tree_util.keystr(path)
            if labels.get(name) not in _MUONH_LABELS:
                continue
            leaves = [x for _, x in flat]
            leaves[i] = leaf * 1.7
            scaled = output(jax.tree_util.tree_unflatten(treedef, leaves))
            changes[_dotted(name)] = float(jnp.linalg.norm(scaled - reference) / jnp.linalg.norm(reference))
    print("relative output change when the leaf is scaled by 1.7:")
    print(json.dumps(changes, indent=1, sort_keys=True))
    invariant = {name for name, change in changes.items() if change < 1e-5}
    frozen = {name for name in changes if RADIAL_FROZEN.search(name)}
    assert invariant == frozen, {"invariant_not_frozen": invariant - frozen, "frozen_not_invariant": frozen - invariant}


def _toy_params(mesh):
    key1, key2 = jax.random.split(jax.random.key(0))
    params = {
        "w2": jax.random.normal(key1, (16, 8), jnp.float32) * 0.1,
        "w3": jax.random.normal(key2, (3, 16, 8), jnp.float32) * 0.1,
    }
    return {k: jax.device_put(v, NamedSharding(mesh, P(*([None] * v.ndim)))) for k, v in params.items()}


def _sphere_norms(x):
    axes = (0, 1) if x.ndim == 2 else tuple(range(1, x.ndim))
    return jnp.sqrt(jnp.sum(jnp.square(x), axis=axes))


def _run(mesh, cap, lr, steps, target_scale):
    """Loss 0.5 |W - target_scale * W0|^2 per leaf: a consistent radial pull outward (target_scale > 1)."""
    with jax.set_mesh(mesh):
        return _run_in_mesh(mesh, cap, lr, steps, target_scale)


def _run_in_mesh(mesh, cap, lr, steps, target_scale):
    params = _toy_params(mesh)
    targets = jax.tree.map(lambda p: target_scale * p, params)
    base = scale_with_grug_muonh(
        momentum=0.95, nesterov=True, steps=5, muon_eps=1e-8, learning_rate=lr, coefficient_type="quintic", pre_norm="none"
    )
    tx = radial_muonh(base, learning_rate=lr, cap=cap)
    state = tx.init(params)
    norms0 = jax.tree.map(_sphere_norms, params)

    @jax.jit
    def step(params, state):
        grads = jax.tree.map(lambda p, t: p - t, params, targets)
        updates, state = tx.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    for _ in range(steps):
        params, state = step(params, state)
    ratios = jax.tree.map(lambda p, n0: _sphere_norms(p) / n0, params, norms0)
    return params, state, ratios


@pytest.mark.timeout(1200)
def test_nonsi_radius_follows_the_radial_pull(mesh):
    _, state, ratios = _run(mesh, cap=0.0, lr=0.02, steps=50, target_scale=3.0)
    for leaf, ratio in ratios.items():
        assert bool(jnp.all(ratio > 1.5)), (leaf, ratio)
        # The norm equals exp(s) r0 (the sphere step keeps the norm; the radius step multiplies it).
        np.testing.assert_allclose(np.asarray(ratio), np.exp(np.asarray(state.s[leaf])).reshape(-1), rtol=1e-4)


@pytest.mark.timeout(1200)
def test_softcap_bounds_the_radius_and_matches_nonsi_at_first(mesh):
    cap = 0.5
    _, state, ratios = _run(mesh, cap=cap, lr=0.2, steps=150, target_scale=50.0)
    for leaf, ratio in ratios.items():
        assert bool(jnp.all(ratio < math.exp(cap))), (leaf, ratio)
        assert bool(jnp.all(ratio > math.exp(0.8 * cap))), (leaf, ratio)
        assert bool(jnp.all(jnp.abs(state.s[leaf]) < cap))
    one_cap, _, _ = _run(mesh, cap=cap, lr=0.02, steps=1, target_scale=3.0)
    one_free, _, _ = _run(mesh, cap=0.0, lr=0.02, steps=1, target_scale=3.0)
    for leaf in one_cap:
        np.testing.assert_array_equal(np.asarray(one_cap[leaf]), np.asarray(one_free[leaf]))


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mode", ["nonsi", "softcap"])
def test_optimizer_step_on_the_tiny_model(mesh, fp32_kda_kernel, mode):
    """Two steps of the built optimizer: frozen spheres keep their norm, radius spheres move, all finite."""
    settings = {"radial_muonh": mode, **({"radial_muonh_cap": 2.0} if mode == "softcap" else {})}
    optimizer = _optimizer(**settings)
    model = _model(mesh)
    params = eqx.filter(model, eqx.is_array)
    labels = _labels(optimizer, params)
    tokens = jax.random.randint(jax.random.key(2), (_BATCH, _SEQ), 0, _config().vocab_size)
    cotangent = jax.random.normal(jax.random.key(3), (_BATCH, _SEQ, _HIDDEN), jnp.float32)
    with jax.set_mesh(mesh):
        tx = optimizer.build(100)

        def loss(m):
            return jnp.sum(m(tokens)[0].astype(jnp.float32) * cotangent) / cotangent.size

        state = tx.init(params)
        current = model
        grad_fn = eqx.filter_jit(eqx.filter_grad(loss))
        update_fn = jax.jit(tx.update)
        for _ in range(2):
            grads = grad_fn(current)
            updates, state = update_fn(eqx.filter(grads, eqx.is_array), state, eqx.filter(current, eqx.is_array))
            current = eqx.apply_updates(current, updates)
    before = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(params)[0]}
    after = {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(eqx.filter(current, eqx.is_array))[0]}
    moved = 0
    for name, label in labels.items():
        assert bool(jnp.all(jnp.isfinite(after[name]))), name
        if label == "muonh":
            np.testing.assert_allclose(_sphere_norms(after[name]), _sphere_norms(before[name]), rtol=1e-4, err_msg=name)
        if label in ("muonh_radial", "kda_beta_radial"):
            change = float(jnp.max(jnp.abs(_sphere_norms(after[name]) / _sphere_norms(before[name]) - 1)))
            moved += change > 1e-4
    assert moved > 0
