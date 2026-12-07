# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Activation-gradient clipping (``act_grad_clip``, operator-optimizer direction 2026-12-06): the op is the identity
in the forward; its backward clips each token's gradient row to k x the RMS row norm and leaves every other token
bitwise; huge k is plain autodiff; the model threads it through the AttnRes blocks (and optionally the sublayer
inputs); the train-step stats, their microbatch merge and the env knob. No training loop: single gradients only."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from experiments.grug.fast_track.model import (
    GrugModelConfig,
    LocalMixer,
    Transformer,
    act_grad_clip,
    act_grad_clip_sites,
)

_SEQ = 24
_VOCAB = 32
_LAYERS = 6


def _clip_vjp(h, g, k):
    """``act_grad_clip``'s backward at ``h`` for cotangent ``g``: (h's cotangent, the probe's cotangent)."""
    probe = jnp.zeros(h.shape[:-1], jnp.float32)
    _, vjp = jax.vjp(lambda x, p: act_grad_clip(x, p, k), h, probe)
    return vjp(g)


def _rows(seed=0, shape=(2, 8, 16), dtype=jnp.float32):
    return jax.random.normal(jax.random.PRNGKey(seed), shape, jnp.float32).astype(dtype)


def test_forward_is_exact_identity():
    h = _rows(1, dtype=jnp.bfloat16)
    out = jax.jit(lambda x: act_grad_clip(x, jnp.zeros(x.shape[:-1]), 2.0))(h)
    assert out.dtype == h.dtype
    np.testing.assert_array_equal(np.asarray(out), np.asarray(h))


def test_huge_k_is_plain_autodiff():
    """With k huge nothing is clipped: the gradient through the op equals plain autodiff bitwise."""
    h, w = _rows(2), _rows(3)

    def f(x):
        return jnp.sum(jnp.sin(x) * w) + jnp.sum(x**2) * 0.1

    plain = jax.grad(f)(h)
    clipped = jax.grad(lambda x: f(act_grad_clip(x, jnp.zeros(x.shape[:-1]), 1e9)))(h)
    np.testing.assert_array_equal(np.asarray(clipped), np.asarray(plain))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_planted_outlier_is_clipped_to_tau_and_others_untouched(dtype):
    """One token's gradient 100x the rest: it comes out with norm exactly tau = k * RMS (RMS over the pre-clip
    norms, the outlier included), every other token is bitwise unchanged, and the probe reads the pre-clip norms."""
    k = 2.0
    g = _rows(4, dtype=dtype)
    g = g.at[1, 5].multiply(100.0)
    h = _rows(5)
    dh, norms = _clip_vjp(h.astype(dtype), g, k)
    g32 = np.asarray(g, np.float32)
    want_norms = np.sqrt((g32**2).sum(-1))
    np.testing.assert_allclose(np.asarray(norms), want_norms, rtol=1e-6)
    tau = k * math.sqrt(float(np.mean(want_norms**2)))
    assert want_norms[1, 5] > tau and (np.delete(want_norms.reshape(-1), 1 * 8 + 5) < tau).all()
    out = np.asarray(dh, np.float32)
    assert dh.dtype == dtype
    rtol = 1e-6 if dtype == jnp.float32 else 1e-2
    np.testing.assert_allclose(np.linalg.norm(out[1, 5]), tau, rtol=rtol)
    direction = out[1, 5] / np.linalg.norm(out[1, 5])
    np.testing.assert_allclose(direction, g32[1, 5] / want_norms[1, 5], rtol=rtol, atol=1e-6)
    keep = np.ones(want_norms.shape, bool)
    keep[1, 5] = False
    np.testing.assert_array_equal(np.asarray(dh)[keep], np.asarray(g)[keep])


def test_zero_gradient_site_stays_finite():
    h = _rows(6)
    g = jnp.zeros_like(h).at[0, 0].set(1.0)
    dh, _ = _clip_vjp(h, g, 1.0)  # one nonzero token, the rest zero: no NaN from 0/0
    assert np.isfinite(np.asarray(dh)).all()
    dh, norms = _clip_vjp(h, jnp.zeros_like(h), 1.0)  # an all-zero site
    assert np.isfinite(np.asarray(dh)).all() and not np.asarray(dh).any() and not np.asarray(norms).any()


def test_threshold_is_scale_free():
    """Scaling every token's gradient by c scales the clipped gradient by c (tau is relative to the batch RMS), so
    the clip does not depend on the loss's batch-size normalization."""
    g = _rows(7).at[0, 3].multiply(30.0)
    h = _rows(8)
    a, _ = _clip_vjp(h, g, 2.0)
    b, _ = _clip_vjp(h, 1e-3 * g, 2.0)
    np.testing.assert_allclose(np.asarray(b), 1e-3 * np.asarray(a), rtol=1e-5)


def check_sharded_matches_unsharded():
    """Under a 2-device mesh, with the tokens' batch axis sharded on ``data`` and the hidden axis on ``model``, the op
    reduces the norms across devices and matches the single-device result."""
    k = 2.0
    g = _rows(9, shape=(4, 8, 16)).at[2, 1].multiply(50.0)
    h = _rows(10, shape=(4, 8, 16))
    ref_dh, ref_norms = _clip_vjp(h, g, k)
    for spec in (P("data", None, None), P(None, None, "model")):
        axes = ("data", "model")
        shape = (2, 1) if spec[0] == "data" else (1, 2)
        mesh = Mesh(np.asarray(jax.devices()[:2]).reshape(shape), axes, axis_types=(AxisType.Explicit,) * 2)
        with jax.set_mesh(mesh):
            sh, sg = (jax.device_put(x, NamedSharding(mesh, spec)) for x in (h, g))
            dh, norms = jax.jit(lambda a, b: _clip_vjp(a, b, k))(sh, sg)
        np.testing.assert_allclose(np.asarray(dh), np.asarray(ref_dh), rtol=1e-6, atol=1e-7, err_msg=str(spec))
        np.testing.assert_allclose(np.asarray(norms), np.asarray(ref_norms), rtol=1e-6, err_msg=str(spec))
    print("sharded check ok")


def test_sharded_matches_unsharded():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    run_on_cpu_devices(
        f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "import test_act_grad_clip as t; t.check_sharded_matches_unsharded()",
        device_count=2,
    )


# --- the model ---------------------------------------------------------------------------------------------------


def _config(**overrides) -> GrugModelConfig:
    kwargs = dict(
        vocab_size=_VOCAB,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_token=2,
        latent_dim=16,
        num_layers=_LAYERS,
        num_heads=2,
        num_kv_heads=1,
        local_kv_heads=1,
        global_kv_heads=1,
        head_dim=16,
        max_seq_len=_SEQ,
        sliding_window=_SEQ,
        global_every=4,
        local_mixer=LocalMixer.KDA,
        attn_res=True,
        attn_res_num_blocks=3,
    )
    kwargs.update(overrides)
    return GrugModelConfig(**kwargs)


def _mesh() -> Mesh:
    return Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )


def _loss_grads(cfg: GrugModelConfig, with_probes: bool):
    """Loss, param grads and (with ``with_probes``) each site's probe gradient (per-token norms) of one batch."""
    mesh = _mesh()
    tokens = jax.random.randint(jax.random.PRNGKey(3), (2, _SEQ), 0, _VOCAB)
    weights = jnp.ones(tokens.shape, jnp.float32)
    with jax.set_mesh(mesh):
        model = Transformer.init(cfg, key=jax.random.PRNGKey(0))
        probes = {s: jnp.zeros(tokens.shape, jnp.float32) for s in act_grad_clip_sites(cfg)} if with_probes else None

        def loss(model_and_probes):
            m, p = model_and_probes
            return m.next_token_loss(tokens, weights, act_grad_probes=p)

        value, (grads, probe_grads) = eqx.filter_jit(eqx.filter_value_and_grad(loss))((model, probes))
    return value, grads, probe_grads


def test_sites_are_the_blocks_the_final_output_and_optionally_the_branches():
    assert act_grad_clip_sites(_config()) == ()
    assert act_grad_clip_sites(_config(act_grad_clip_k=4.0)) == ("blk00", "blk01", "blk02", "final")
    branches = act_grad_clip_sites(_config(act_grad_clip_k=4.0, act_grad_clip_branches=True))
    assert branches[:4] == ("blk00", "blk01", "blk02", "final") and len(branches) == 4 + 2 * _LAYERS
    assert branches[4:6] == ("L0_attn", "L0_mlp")


def test_config_validation():
    with pytest.raises(ValueError, match="attn_res"):
        _config(act_grad_clip_k=4.0, attn_res=False, local_mixer=LocalMixer.SLIDING_WINDOW)
    with pytest.raises(ValueError, match="positive"):
        _config(act_grad_clip_k=0.0)
    with pytest.raises(ValueError, match="needs act_grad_clip_k"):
        _config(act_grad_clip_branches=True)


@pytest.mark.parametrize("branches", [False, True])
def test_model_huge_k_matches_off_and_probes_read_every_site(branches):
    """k huge: the loss and every param gradient match the model without the op; every site's probe gradient is a
    finite, nonnegative per-token norm, nonzero somewhere."""
    loss_off, grads_off, _ = _loss_grads(_config(), with_probes=False)
    cfg = _config(act_grad_clip_k=1e9, act_grad_clip_branches=branches)
    loss_on, grads_on, norms = _loss_grads(cfg, with_probes=True)
    np.testing.assert_allclose(float(loss_on), float(loss_off), rtol=1e-6)
    for got, want in zip(jax.tree.leaves(grads_on), jax.tree.leaves(grads_off), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=2e-5, atol=1e-7)
    assert set(norms) == set(act_grad_clip_sites(cfg))
    for site, n in norms.items():
        n = np.asarray(n)
        assert n.shape == (2, _SEQ) and np.isfinite(n).all() and (n >= 0).all() and n.max() > 0, site


def test_model_small_k_changes_gradients_not_the_loss():
    loss_off, grads_off, _ = _loss_grads(_config(), with_probes=False)
    loss_on, grads_on, _ = _loss_grads(_config(act_grad_clip_k=0.5), with_probes=True)
    np.testing.assert_allclose(float(loss_on), float(loss_off), rtol=1e-6)
    diffs = [
        float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        for a, b in zip(jax.tree.leaves(grads_on), jax.tree.leaves(grads_off), strict=True)
    ]
    assert max(diffs) > 1e-6


# --- train-step stats ----------------------------------------------------------------------------------------------


def test_stats_find_the_planted_token():
    from experiments.grug.fast_track.train import ACT_GRAD_CLIP_TOP, _act_grad_clip_log, _act_grad_clip_stats

    # blk00 is uniform, so each of its tokens has ratio 1 / k = 0.5; final's (0, 1) = 15 ranks above that (0.86)
    # without being clipped
    norms = {"blk00": jnp.ones((4, 6)), "final": jnp.ones((4, 6)).at[2, 3].set(40.0).at[0, 1].set(15.0)}
    tokens = jnp.arange(24, dtype=jnp.int32).reshape(4, 6)
    with jax.set_mesh(_mesh()):  # the train step always runs under its mesh
        stats = _act_grad_clip_stats(norms, 2.0, tokens)
    assert float(stats["blk00/frac_clipped"]) == 0.0 and float(stats["blk00/clipped_scale"]) == 1.0
    tau = 2.0 * math.sqrt((22 + 40**2 + 15**2) / 24)
    assert 0.5 < 15.0 / tau < 1.0
    assert float(stats["final/frac_clipped"]) == pytest.approx(1 / 24)
    assert float(stats["final/clipped_scale"]) == pytest.approx(tau / 40.0, rel=1e-5)
    assert float(stats["final/max_ratio"]) == pytest.approx(40.0 / tau, rel=1e-5)
    assert float(stats["frac_any_clipped"]) == pytest.approx(1 / 24)
    assert (int(stats["top_row"][0]), int(stats["top_pos"][0]), int(stats["top_token"][0])) == (2, 3, 15)
    assert (int(stats["top_row"][1]), int(stats["top_pos"][1])) == (0, 1)
    logged = _act_grad_clip_log(stats)
    assert logged["train/act_grad_clip/top0_row"] == stats["top_row"][0]
    assert sum(k.startswith("train/act_grad_clip/top") for k in logged) == 4 * ACT_GRAD_CLIP_TOP


def test_microbatch_merge_offsets_rows_and_takes_maxima():
    from experiments.grug.fast_track.train import _act_grad_clip_merge, _act_grad_clip_stats

    tokens = jnp.arange(12, dtype=jnp.int32).reshape(2, 6)
    with jax.set_mesh(_mesh()):
        first = _act_grad_clip_stats({"final": jnp.ones((2, 6)).at[1, 2].set(9.0)}, 2.0, tokens)
        second = _act_grad_clip_stats({"final": jnp.ones((2, 6)).at[0, 4].set(30.0)}, 2.0, tokens + 100)
        stacked = jax.tree.map(lambda a, b: jnp.stack([a, b]), first, second)
        merged = _act_grad_clip_merge(stacked, rows_per_microbatch=2)
    assert float(merged["final/max_ratio"]) == pytest.approx(float(second["final/max_ratio"]))
    assert float(merged["final/frac_clipped"]) == pytest.approx(
        (float(first["final/frac_clipped"]) + float(second["final/frac_clipped"])) / 2
    )
    # the top token is the second microbatch's row 0, i.e. row 2 of the whole batch
    assert (int(merged["top_row"][0]), int(merged["top_pos"][0]), int(merged["top_token"][0])) == (2, 4, 104)
    assert (int(merged["top_row"][1]), int(merged["top_pos"][1]), int(merged["top_token"][1])) == (1, 2, 8)


def _batch(cfg):
    from levanter.data.text.examples import GrugLmExample
    from levanter.grug.attention import AttentionMask

    tokens = jax.random.randint(jax.random.PRNGKey(5), (4, _SEQ), 0, cfg.vocab_size)
    return GrugLmExample(
        tokens=tokens, loss_weight=jnp.ones(tokens.shape, jnp.float32), attn_mask=AttentionMask(is_causal=True)
    )


def test_loss_and_grads_returns_stats_and_accumulation_merges_them():
    """The train step's gradient function (no optimizer step): ``_loss_and_grads`` with act_grad_clip returns the raw
    stats; ``_accumulated_loss_and_grads`` over 2 microbatches returns merged stats with rows of the whole batch."""
    import jmp

    from experiments.grug.fast_track.train import (
        ACT_GRAD_CLIP_KEY,
        _accumulated_loss_and_grads,
        _loss_and_grads,
    )

    cfg = _config(act_grad_clip_k=1.5)
    agc = (1.5, act_grad_clip_sites(cfg))
    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    with jax.set_mesh(_mesh()):
        model = Transformer.init(cfg, key=jax.random.PRNGKey(0))
        batch = _batch(cfg)
        (loss, metrics), _ = eqx.filter_jit(lambda m, b: _loss_and_grads(m, b, mp, None, act_grad_clip=agc))(
            model, batch
        )
        (acc_loss, acc_metrics), _ = eqx.filter_jit(
            lambda m, b: _accumulated_loss_and_grads(2, m, b, mp, None, act_grad_clip=agc)
        )(model, batch)
    stats, acc_stats = metrics[ACT_GRAD_CLIP_KEY], acc_metrics[ACT_GRAD_CLIP_KEY]
    for site in agc[1]:
        assert 0.0 <= float(stats[f"{site}/frac_clipped"]) <= 1.0
        assert 0.0 < float(acc_stats[f"{site}/clipped_scale"]) <= 1.0
    assert np.isfinite(float(loss)) and np.isfinite(float(acc_loss))
    assert 0 <= int(acc_stats["top_row"].max()) < 4 and int(acc_stats["top_pos"].max()) < _SEQ
    tokens = np.asarray(batch.tokens)
    for j in range(len(acc_stats["top_row"])):
        assert int(acc_stats["top_token"][j]) == tokens[int(acc_stats["top_row"][j]), int(acc_stats["top_pos"][j])]


# --- the knob ------------------------------------------------------------------------------------------------------


def test_env_knob():
    from experiments.belay_loop.speedrun_arm import act_grad_clip_env
    from experiments.grug.fast_track import launch

    assert act_grad_clip_env({}) == ((), "", {})
    sets, label, metrics = act_grad_clip_env({"ACT_GRAD_CLIP": "4"})
    assert sets == ("act_grad_clip_k=4.0",) and label == "-agc4" and metrics["act_grad_clip_branches"] == 0.0
    sets, label, _ = act_grad_clip_env({"ACT_GRAD_CLIP": "4", "ACT_GRAD_CLIP_SITES": "branches"})
    assert sets == ("act_grad_clip_k=4.0", "act_grad_clip_branches=true") and label == "-agc4br"
    cfg = _config()
    for setting in sets:
        name, text = setting.split("=", 1)
        value = launch._typed_setting(cfg, name, text)
        assert value == {"act_grad_clip_k": 4.0, "act_grad_clip_branches": True}[name]
    bad_envs = (
        {"ACT_GRAD_CLIP": "0"},
        {"ACT_GRAD_CLIP_SITES": "blocks"},
        {"ACT_GRAD_CLIP": "2", "ACT_GRAD_CLIP_SITES": "x"},
    )
    for bad in bad_envs:
        with pytest.raises(ValueError):
            act_grad_clip_env(bad)
