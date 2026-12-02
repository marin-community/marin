# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node pin: learned radii with a pinned total (``radial_muonh(pin=...)``). No training: the optimizer
transform alone on a small parameter tree with the recipe's writer names, a zero sphere step and random gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.grug.fast_track.radial_muonh import pin_groups, pinned_steps, radial_muonh, sphere_axes


def _tree(key):
    shapes = {
        "stacked_blocks": {
            "stacked": {
                "attn": {"w_o": (3, 8, 6), "w_uv": (3, 6, 8)},
                "mlp": {"expert_mlp": {"w_down": (3, 4, 5, 6), "w_up": (3, 4, 6, 5)}, "w_latent_up": (3, 6, 8)},
                "shared": [{"w_down": (3, 5, 8), "w_up": (3, 8, 5)}],
            }
        },
        "kda_blocks": {"stacked": {"attn": {"w_o": (2, 8, 6), "w_q": (2, 6, 8)}}},
        "final_gated_norm": {"w_down": (8, 4)},
    }
    leaves, treedef = jax.tree.flatten(shapes, is_leaf=lambda x: isinstance(x, tuple))
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(treedef, [jax.random.normal(k, s) * 0.3 for k, s in zip(keys, leaves, strict=True)])


def _zero_sphere_step():
    return optax.GradientTransformation(lambda p: optax.EmptyState(), lambda g, s, p=None: (jax.tree.map(jnp.zeros_like, g), s))


def _slice_sq(p):
    return np.asarray(jnp.sum(jnp.square(p), axis=sphere_axes(p)))


def _run(pin, cap=2.0, steps=40, lr=0.05):
    params = _tree(jax.random.PRNGKey(0))
    opt = radial_muonh(_zero_sphere_step(), learning_rate=lr, cap=cap, pin=pin)
    state = opt.init(params)
    key = jax.random.PRNGKey(1)
    history = [params]
    for _ in range(steps):
        key, sub = jax.random.split(key)
        # Biased gradients: every slice is pushed outward (dL/ds < 0), as the drifting radii at d1536 were.
        grads = jax.tree.map(lambda p, k: -p * 0.5 + 0.05 * jax.random.normal(k, p.shape),
                             params, jax.tree.unflatten(jax.tree.structure(params), jax.random.split(sub, len(jax.tree.leaves(params)))))
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        history.append(params)
    return history, state


def _writers(tree):
    t = tree["stacked_blocks"]["stacked"]
    return [t["attn"]["w_o"], t["mlp"]["expert_mlp"]["w_down"], t["mlp"]["w_latent_up"], t["shared"][0]["w_down"],
            tree["kda_blocks"]["stacked"]["attn"]["w_o"]]


def test_pinned_steps_keep_the_total():
    rng = np.random.default_rng(0)
    s = [jnp.asarray(rng.normal(size=(3, 1, 1)) * 0.3), jnp.asarray(rng.normal(size=(2, 1, 1)) * 0.3)]
    a = [jnp.asarray(rng.normal(size=(3, 1, 1)) * 0.1), jnp.asarray(rng.normal(size=(2, 1, 1)) * 0.1)]
    r0sq = [jnp.asarray(rng.uniform(1, 5, size=(3, 1, 1))), jnp.asarray(rng.uniform(1, 5, size=(2, 1, 1)))]
    out = pinned_steps(s, a, r0sq, [0, 0])
    total = sum(float(jnp.sum(r * jnp.exp(2 * (si + d)))) for r, si, d in zip(r0sq, s, out, strict=True))
    assert total == pytest.approx(sum(float(jnp.sum(r)) for r in r0sq), rel=1e-5)
    # The shift is common: differences between slices are the raw steps' differences.
    assert np.allclose(np.asarray(out[0] - a[0]), float((out[1] - a[1])[0, 0, 0]), atol=1e-6)
    # An unpinned leaf is untouched.
    assert pinned_steps(s, a, r0sq, [0, None])[1] is a[1]


def test_writers_pin_holds_the_writers_total_and_leaves_the_rest():
    history, _ = _run("writers")
    start = sum(_slice_sq(w).sum() for w in _writers(history[0]))
    for params in history[1:]:
        assert sum(_slice_sq(w).sum() for w in _writers(params)) == pytest.approx(start, rel=1e-4)
    # Shares still move: individual writer slices changed.
    assert not np.allclose(_slice_sq(_writers(history[-1])[1]), _slice_sq(_writers(history[0])[1]), rtol=1e-3)
    # Non-writers are not pinned: pushed outward, they grow (softcap barrier still bounds them below e^2).
    up0 = _slice_sq(history[0]["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"])
    up1 = _slice_sq(history[-1]["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"])
    assert np.all(up1 > up0 * 1.5) and np.all(up1 < up0 * np.exp(4.0))


def test_unpinned_writers_grow_without_the_pin():
    history, _ = _run("")
    start = sum(_slice_sq(w).sum() for w in _writers(history[0]))
    assert sum(_slice_sq(w).sum() for w in _writers(history[-1])) > 1.5 * start


def test_family_pin_holds_each_stacked_leaf():
    history, _ = _run("family")
    first, last = history[0], history[-1]
    for path, leaf in jax.tree_util.tree_leaves_with_path(first):
        end = _get(last, path)
        if leaf.ndim > 2 and leaf.shape[0] > 1:
            assert _slice_sq(end).sum() == pytest.approx(_slice_sq(leaf).sum(), rel=1e-4)
    # The single 2-D leaf keeps the softcap and grows.
    assert _slice_sq(last["final_gated_norm"]["w_down"]) > 1.5 * _slice_sq(first["final_gated_norm"]["w_down"])


def test_global_pin_holds_the_whole_group():
    history, _ = _run("global")
    tot = [sum(_slice_sq(p).sum() for p in jax.tree.leaves(h)) for h in history]
    assert max(abs(t / tot[0] - 1) for t in tot) < 1e-4


def test_writers_pin_refuses_a_tree_without_writers():
    with pytest.raises(ValueError, match="found no"):
        pin_groups(["stacked_blocks.stacked.attn.w_uv"], [(3, 6, 8)], "writers")


def test_pin_jits():
    params = _tree(jax.random.PRNGKey(0))
    opt = radial_muonh(_zero_sphere_step(), learning_rate=0.05, cap=2.0, pin="writers")
    state = opt.init(params)
    grads = jax.tree.map(lambda p: -p, params)
    updates, _ = jax.jit(opt.update)(grads, state, params)
    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree.leaves(updates))


def _get(tree, path):
    for k in path:
        tree = tree[getattr(k, "key", getattr(k, "idx", None))]
    return tree
