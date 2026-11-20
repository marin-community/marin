# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node lgs: ``logit_mult`` multiplies every lm_head logit by a fixed c, and 1.0 leaves the loss unchanged."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import experiments.grug.fast_track.test_kda_local as t

C = 2.2043346366086247


def _manual_ce(hidden, w_head, tokens, mult):
    """Reference CE in numpy (float64), off the mesh: mean over every position, the last one's label padded to 0."""
    h, w, tok = (np.asarray(jax.device_get(x), dtype=np.float64) for x in (hidden, w_head, tokens))
    logits = mult * np.einsum("bse,ev->bsv", h, w)
    labels = np.pad(tok[:, 1:], ((0, 0), (0, 1))).astype(np.int64)
    logits = logits - logits.max(axis=-1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    return -np.mean(np.take_along_axis(logp, labels[..., None], axis=-1))


def test_logit_mult_scales_the_logits():
    mesh, model = t._model()
    _, scaled = t._model(logit_mult=C)  # same init key: identical weights, only the multiplier differs
    tokens = jax.random.randint(jax.random.PRNGKey(1), (2, t._SEQ), 0, t._VOCAB)
    weights = jnp.ones(tokens.shape)
    with jax.set_mesh(mesh):
        hidden = eqx.filter_jit(lambda m, x: m(x)[0])(model, tokens)
        base = eqx.filter_jit(lambda m: m.next_token_loss(tokens, weights))(model)
        loss_c, grads_c = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: m.next_token_loss(tokens, weights)))(scaled)
    ref1 = _manual_ce(hidden, model.output_proj, tokens, 1.0)
    ref_c = _manual_ce(hidden, model.output_proj, tokens, C)
    np.testing.assert_allclose(float(base), float(ref1), rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(float(loss_c), float(ref_c), rtol=2e-3, atol=2e-3)
    assert abs(float(loss_c) - float(base)) > 1e-4, "the multiplier did not change the loss"
    assert np.isfinite(float(loss_c))
    assert float(jnp.abs(grads_c.output_proj).max()) > 0


def test_logit_mult_one_is_unchanged():
    mesh, model = t._model()
    _, same = t._model(logit_mult=1.0)
    tokens = jax.random.randint(jax.random.PRNGKey(2), (2, t._SEQ), 0, t._VOCAB)
    weights = jnp.ones(tokens.shape)
    with jax.set_mesh(mesh):
        a = eqx.filter_jit(lambda m: m.next_token_loss(tokens, weights))(model)
        b = eqx.filter_jit(lambda m: m.next_token_loss(tokens, weights))(same)
    assert float(a) == float(b)


def test_lgs_variant_and_labels():
    from experiments.belay_loop import lgs, speedrun_arm as sa

    opt, model_sets = sa.VARIANTS["nonsi-tld-lgs"]
    assert opt == sa.VARIANTS["nonsi-tld"][0]
    assert model_sets == (f"logit_mult={C!r}",) and sa.LGS_LOGIT_MULT == C
    assert lgs.CELLS["int"][0] == "nonsi-tld-lgs-m1-r1-i2.82843"
    assert lgs.CELLS["ctrl"][0] == "nonsi-tld-m1-r1-i2.82843"
    assert lgs.CELLS["bar"][0] == "muonc-tld-m1-w0.4-a0.05"
    assert lgs.CELLS["int"][1] == lgs.CELLS["ctrl"][1]


def test_recorder_keeps_head_and_gain_norms():
    from experiments.belay_loop import lgs, speedrun_arm as sa

    rec = sa.Recorder()
    rec.record(None, {"params/norm/output_proj": 3.0, "params/norm/final_norm/weight": 2.0,
                      "params/norm/stacked_blocks/stacked/attn/w_q": 1.0}, 10)  # fmt: skip
    assert rec.series == {"lgs/head_norm": {10: 3.0}, "lgs/final_norm_gain": {10: 2.0}}
    summary = {"logit_mult": C, "num_steps": 3030,
               "lgs_series": {k: {str(s): v for s, v in rows.items()} for k, rows in rec.series.items()}}
    rep = lgs.scale_report(summary)
    assert abs(rep["effective_logit_scale_end"] - C * 6.0) < 1e-12
