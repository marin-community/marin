# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""EMA-threshold activation-gradient clipping (``act_grad_clip_mode`` ``ema_token`` / ``ema_batch``, operator
2026-12-07): the op clips against a per-site reference passed with the probe (per token, or the whole site when its
batch RMS spikes); no reference (step 0) clips nothing; the stats agree with the op; the bias-corrected EMA, its
update in the train step and its round trip through a checkpoint; the env knob. No training loop: the train-step
test uses an optimizer whose update is zero, so the params never move."""

from datetime import timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.model import act_grad_clip, act_grad_clip_sites
from experiments.grug.fast_track.test_act_grad_clip import _batch, _config, _mesh, _rows


def _ema_vjp(h, g, k, mode, ref):
    """``act_grad_clip``'s backward in an ema mode: (h's cotangent, (the probe's, the ref's cotangent))."""
    probe = (jnp.zeros(h.shape[:-1], jnp.float32), jnp.float32(ref))
    _, vjp = jax.vjp(lambda x, p: act_grad_clip(x, p, k, mode), h, probe)
    return vjp(g)


def _norms(g):
    return np.linalg.norm(np.asarray(g, np.float64), axis=-1)


def test_ema_token_clips_against_k_times_ref_and_leaves_the_rest_bitwise():
    h, g = _rows(0), _rows(1)
    g = g.at[1, 3].multiply(20.0)
    norms = _norms(g)
    ref = float(np.median(norms))
    k = 2.0
    gh, (gp, gref) = _ema_vjp(h, g, k, "ema_token", ref)
    out_norms = _norms(gh)
    over = norms > k * ref
    assert over.any() and not over.all()
    np.testing.assert_allclose(out_norms[over], k * ref, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(gh)[~over], np.asarray(g)[~over])
    np.testing.assert_allclose(np.asarray(gp), norms, rtol=1e-5)  # the probe reads the pre-clip norms
    assert float(gref) == 0.0


@pytest.mark.parametrize("mode", ["ema_token", "ema_batch"])
def test_no_history_clips_nothing(mode):
    """ref 0 (step 0): the backward is plain autodiff, bitwise."""
    h, g = _rows(0), _rows(1).at[0, 0].multiply(50.0)
    gh, _ = _ema_vjp(h, g, 0.5, mode, 0.0)
    np.testing.assert_array_equal(np.asarray(gh), np.asarray(g))


def test_ema_batch_scales_the_whole_site_only_on_a_spike():
    h, g = _rows(0), _rows(1)
    rms = float(np.sqrt(np.mean(_norms(g) ** 2)))
    k = 2.0
    # quiet: batch RMS below k x ref -> bitwise
    gh, _ = _ema_vjp(h, g, k, "ema_batch", rms)
    np.testing.assert_array_equal(np.asarray(gh), np.asarray(g))
    # spike: ref so low that RMS = 4 x (k x ref) -> every token scaled by 1/4, directions unchanged
    ref = rms / (4 * k)
    gh, _ = _ema_vjp(h, g, k, "ema_batch", ref)
    np.testing.assert_allclose(np.asarray(gh), np.asarray(g) / 4.0, rtol=1e-5)


@pytest.mark.parametrize("mode", ["batch", "ema_token", "ema_batch"])
def test_stats_count_exactly_the_tokens_the_op_scales(mode):
    from experiments.grug.fast_track.train import _act_grad_clip_stats

    h, g = _rows(0, shape=(4, 6, 16)), _rows(1, shape=(4, 6, 16))
    g = g.at[2, 3].multiply(30.0)
    norms = _norms(g)
    ref = float(np.sqrt(np.mean(norms**2))) / 3.0  # a spike for ema_batch at k = 2
    k = 2.0
    if mode == "batch":
        gh, gp = jax.vjp(lambda x, p: act_grad_clip(x, p, k), h, jnp.zeros((4, 6), jnp.float32))[1](g)
        refs = None
    else:
        gh, (gp, _) = _ema_vjp(h, g, k, mode, ref)
        refs = {"final": jnp.float32(ref)}
    changed = np.any(np.asarray(gh) != np.asarray(g), axis=-1)
    tokens = jnp.arange(24, dtype=jnp.int32).reshape(4, 6)
    with jax.set_mesh(_mesh()):
        stats = _act_grad_clip_stats({"final": gp}, k, tokens, mode, refs)
    assert float(stats["final/frac_clipped"]) == pytest.approx(changed.mean())
    assert float(stats["final/mean_sq"]) == pytest.approx(float(np.mean(norms**2)), rel=1e-5)
    if mode == "ema_batch":
        assert float(stats["final/spike"]) == 1.0 and changed.all()
        assert float(stats["final/max_ratio"]) == pytest.approx(3.0 / k, rel=1e-5)
    if mode != "batch":
        assert float(stats["final/ref"]) == pytest.approx(ref)
    # the top token is the planted one in every mode
    assert (int(stats["top_row"][0]), int(stats["top_pos"][0])) == (2, 3)


def test_bias_corrected_ref_and_update():
    from experiments.grug.fast_track.train import _act_grad_clip_next_ema, _act_grad_clip_refs

    beta = 0.9
    ema = {"final": jnp.float32(0.0)}
    with jax.set_mesh(_mesh()):
        assert float(_act_grad_clip_refs(ema, jnp.int32(0), beta)["final"]) == 0.0
        ema = _act_grad_clip_next_ema(ema, {"final/mean_sq": jnp.float32(9.0)}, beta)  # RMS 3
        assert float(_act_grad_clip_refs(ema, jnp.int32(1), beta)["final"]) == pytest.approx(3.0)
        ema = _act_grad_clip_next_ema(ema, {"final/mean_sq": jnp.float32(25.0)}, beta)  # RMS 5
        want = (beta * (1 - beta) * 3.0 + (1 - beta) * 5.0) / (1 - beta**2)
        assert float(_act_grad_clip_refs(ema, jnp.int32(2), beta)["final"]) == pytest.approx(want, rel=1e-6)


def test_config_validation():
    with pytest.raises(ValueError, match="act_grad_clip_mode must be"):
        _config(act_grad_clip_k=4.0, act_grad_clip_mode="ema")
    with pytest.raises(ValueError, match="needs act_grad_clip_k"):
        _config(act_grad_clip_mode="ema_token")
    with pytest.raises(ValueError, match="beta"):
        _config(act_grad_clip_k=4.0, act_grad_clip_mode="ema_token", act_grad_clip_ema_beta=1.0)


def _state_and_step(cfg, grad_accum):
    import jmp
    import optax

    from experiments.grug.fast_track.train import ActGradClip, _make_train_step, initial_state

    mp = jmp.get_policy("params=float32,compute=float32,output=float32")
    zero = optax.set_to_zero()  # no parameter ever moves: the EMA logic only
    agc = ActGradClip(cfg.act_grad_clip_k, act_grad_clip_sites(cfg), cfg.act_grad_clip_mode, cfg.act_grad_clip_ema_beta)
    state = jax.jit(lambda key: initial_state(cfg, optimizer=zero, mp=mp, key=key))(jax.random.PRNGKey(0))
    step = jax.jit(_make_train_step(zero, mp, z_loss_weight=0.0, grad_accum_microbatches=grad_accum, act_grad_clip=agc))
    return state, step


@pytest.mark.parametrize("grad_accum", [1, 2])
def test_train_step_updates_the_ema_and_clips_nothing_on_step_zero(grad_accum):
    cfg = _config(act_grad_clip_k=0.5, act_grad_clip_mode="ema_token", act_grad_clip_ema_beta=0.9)
    sites = act_grad_clip_sites(cfg)
    with jax.set_mesh(_mesh()):
        state, step = _state_and_step(cfg, grad_accum)
        assert set(state.act_grad_clip_ema) == set(sites)
        assert all(float(v) == 0.0 for v in state.act_grad_clip_ema.values())
        batch = _batch(cfg)
        state1, m1, _ = step(state, batch)
        state2, m2, _ = step(state1, batch)
    for site in sites:
        rms0 = float(m1[f"train/act_grad_clip/{site}/batch_rms"])
        assert float(m1[f"train/act_grad_clip/{site}/frac_clipped"]) == 0.0  # no history at step 0
        assert float(m1[f"train/act_grad_clip/{site}/ref"]) == 0.0
        assert float(state1.act_grad_clip_ema[site]) == pytest.approx(0.1 * rms0, rel=1e-5)
        # step 1 clips against the bias-corrected EMA: exactly step 0's RMS
        assert float(m2[f"train/act_grad_clip/{site}/ref"]) == pytest.approx(rms0, rel=1e-5)
    # the params never moved, so step 1 sees step 0's gradients: with k = 0.5 x the same RMS some tokens clip
    assert max(float(m2[f"train/act_grad_clip/{s}/frac_clipped"]) for s in sites) > 0.0
    assert int(state2.step) == 2


def test_batch_mode_state_has_no_ema_leaves():
    cfg = _config(act_grad_clip_k=4.0)
    with jax.set_mesh(_mesh()):
        state, _ = _state_and_step(cfg, 1)
    assert state.act_grad_clip_ema is None


def _save(root: Path, state) -> None:
    from levanter.checkpoint import Checkpointer, CheckpointInterval

    checkpointer = Checkpointer(
        base_path=str(root), save_interval=timedelta(seconds=1), step_policies=[CheckpointInterval(every=1)]
    )
    checkpointer.on_step(tree=state, step=int(state.step), force=True)
    checkpointer.wait_until_finished()


def test_ema_state_round_trips_through_a_checkpoint(tmp_path: Path):
    """The EMA (and the step its bias correction uses) restore exactly; a state without it restores unchanged."""
    import dataclasses

    from experiments.grug.checkpointing import restore_grug_state_from_checkpoint

    cfg = _config(act_grad_clip_k=4.0, act_grad_clip_mode="ema_batch")
    with jax.set_mesh(_mesh()):
        state, _ = _state_and_step(cfg, 1)
        planted = {s: jnp.float32(0.25 * (i + 1)) for i, s in enumerate(state.act_grad_clip_ema)}
        saved = dataclasses.replace(state, step=jnp.int32(7), act_grad_clip_ema=planted)
        _save(tmp_path / "ema", saved)
        fresh, _ = _state_and_step(cfg, 1)
        restored = restore_grug_state_from_checkpoint(
            fresh,
            checkpoint_search_paths=[str(tmp_path / "ema")],
            load_checkpoint_setting=True,
            mesh=None,
            allow_partial=False,
        )
        assert int(restored.step) == 7
        for site, value in planted.items():
            assert float(restored.act_grad_clip_ema[site]) == float(value)

        plain_cfg = _config(act_grad_clip_k=4.0)
        plain, _ = _state_and_step(plain_cfg, 1)
        _save(tmp_path / "plain", dataclasses.replace(plain, step=jnp.int32(3)))
        fresh_plain, _ = _state_and_step(plain_cfg, 1)
        back = restore_grug_state_from_checkpoint(
            fresh_plain,
            checkpoint_search_paths=[str(tmp_path / "plain")],
            load_checkpoint_setting=True,
            mesh=None,
            allow_partial=False,
        )
    assert back.act_grad_clip_ema is None and int(back.step) == 3


def test_env_knob_modes():
    from experiments.belay_loop.speedrun_arm import act_grad_clip_env
    from experiments.grug.fast_track import launch

    sets, label, metrics = act_grad_clip_env({"ACT_GRAD_CLIP": "4", "ACT_GRAD_CLIP_MODE": "ema_token"})
    assert sets == ("act_grad_clip_k=4.0", "act_grad_clip_mode=ema_token") and label == "-agc4e"
    assert metrics["act_grad_clip_ema_batch"] == 0.0 and metrics["act_grad_clip_ema_beta"] == 0.99
    sets, label, _ = act_grad_clip_env(
        {"ACT_GRAD_CLIP": "2", "ACT_GRAD_CLIP_MODE": "ema_batch", "ACT_GRAD_CLIP_SITES": "branches"}
    )
    assert label == "-agc2ebbr" and "act_grad_clip_mode=ema_batch" in sets
    sets, label, _ = act_grad_clip_env(
        {"ACT_GRAD_CLIP": "4", "ACT_GRAD_CLIP_MODE": "ema_token", "ACT_GRAD_CLIP_BETA": "0.9"}
    )
    assert label == "-agc4eb0.9" and "act_grad_clip_ema_beta=0.9" in sets
    cfg = _config()
    for setting in sets:
        name, text = setting.split("=", 1)
        launch._typed_setting(cfg, name, text)
    for bad in (
        {"ACT_GRAD_CLIP_MODE": "ema_token"},
        {"ACT_GRAD_CLIP": "4", "ACT_GRAD_CLIP_MODE": "ema"},
        {"ACT_GRAD_CLIP": "4", "ACT_GRAD_CLIP_BETA": "0.9"},
        {"ACT_GRAD_CLIP": "4", "ACT_GRAD_CLIP_MODE": "ema_token", "ACT_GRAD_CLIP_BETA": "1.5"},
    ):
        with pytest.raises(ValueError):
            act_grad_clip_env(bad)
    # the batch-mode knob is unchanged
    assert act_grad_clip_env({"ACT_GRAD_CLIP": "4"})[1] == "-agc4"
