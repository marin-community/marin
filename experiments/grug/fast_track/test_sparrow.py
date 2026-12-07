# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node sparrow: the Sparrow direction (arXiv 2611.31513, Algorithm 1) in ``_grug_scale_with_muon``.
No training: the Muon transform alone on leaves named and shaped like the S7 recipe's, on CPU with no mesh."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.grug.fast_track.grugmuon_stacked import _grug_scale_with_muon, sparrow_mode


def _tree():
    rng = np.random.default_rng(0)
    g = lambda *s: jnp.asarray(rng.standard_normal(s) * rng.uniform(0.2, 5.0, size=s[:-1] + (1,)), jnp.float32)
    return {
        "stacked_blocks": {"stacked": {
            "mlp": {"expert_mlp": {"w_up": g(2, 3, 16, 24), "w_down": g(2, 3, 24, 16)}},  # [L, E, in, out], tall up
            "shared": [{"w_up": g(2, 32, 24), "w_down": g(2, 24, 32)}],  # wide shared up: no row bound
            "attn": {"w_o": g(2, 32, 32)},
        }},
        "kda_blocks": {"stacked": {"attn": {"w_g": g(2, 32, 48), "w_q": g(2, 32, 32)}}},
    }


def _step(sparrow, grads):
    opt = _grug_scale_with_muon(momentum=0.0, nesterov=False, steps=5, sparrow=sparrow)
    state = opt.init(grads)
    out, _ = opt.update(grads, state, grads)
    return out


def _cols(x):
    return np.asarray(jnp.sqrt(jnp.sum(jnp.square(x), axis=-2)))


def test_modes_follow_names_and_shapes():
    assert sparrow_mode("stacked_blocks.stacked.mlp.expert_mlp.w_up", (2, 3, 16, 24)) == "rowspec"
    assert sparrow_mode("stacked_blocks.stacked.mlp.expert_mlp.w_up", (2, 3, 24, 16)) == "spectral"  # wide: redundant
    assert sparrow_mode("kda_blocks.stacked.shared.0.w_up", (2, 16, 24)) == "rowspec"
    assert sparrow_mode("kda_blocks.stacked.attn.w_g", (2, 32, 48)) == "row"
    assert sparrow_mode("stacked_blocks.stacked.attn.w_o", (2, 32, 32)) == "spectral"
    assert sparrow_mode("stacked_blocks.stacked.mlp.expert_mlp.w_down", (2, 3, 24, 16)) == "spectral"


def test_off_is_muon_and_spectral_leaves_are_unchanged():
    grads = _tree()
    muon, sp = _step(False, grads), _step(True, grads)
    t = lambda d: d["stacked_blocks"]["stacked"]
    for a, b in [(t(muon)["attn"]["w_o"], t(sp)["attn"]["w_o"]), (t(muon)["mlp"]["expert_mlp"]["w_down"], t(sp)["mlp"]["expert_mlp"]["w_down"]),
                 (t(muon)["shared"][0]["w_up"], t(sp)["shared"][0]["w_up"]),
                 (muon["kda_blocks"]["stacked"]["attn"]["w_q"], sp["kda_blocks"]["stacked"]["attn"]["w_q"])]:
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_rowspec_is_rowclip_of_muon_of_row_normalized_momentum():
    grads = _tree()
    sp = _step(True, grads)["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"]
    g = grads["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"]
    row = g / jnp.sqrt(jnp.sum(jnp.square(g), axis=-2, keepdims=True))
    ref = _step(False, {"x": row})["x"]  # Muon on Row(G), with Muon's sqrt(fan_out / fan_in) scale
    ref = ref / jnp.maximum(1.0, jnp.sqrt(jnp.sum(jnp.square(ref), axis=-2, keepdims=True)))
    assert np.allclose(np.asarray(sp), np.asarray(ref), atol=1e-4)
    cols = _cols(sp)
    assert cols.max() <= 1.0 + 1e-4  # every output unit inside the row ball (r/s = sqrt(16/24) of the polar factor)
    assert (cols > 0.999).mean() > 0.2 and (cols < 0.98).any()  # the bound binds on some columns, not all


def test_row_leaf_is_unit_output_columns_of_the_momentum():
    grads = _tree()
    sp = _step(True, grads)["kda_blocks"]["stacked"]["attn"]["w_g"]
    g = grads["kda_blocks"]["stacked"]["attn"]["w_g"]
    assert np.allclose(_cols(sp), 1.0, atol=1e-5)
    cos = jnp.sum(sp * g, axis=-2) / (jnp.sqrt(jnp.sum(g * g, axis=-2)) * jnp.sqrt(jnp.sum(sp * sp, axis=-2)))
    assert np.allclose(np.asarray(cos), 1.0, atol=1e-5)


def test_sparrow_combines_with_pre_norm():
    """Operator-optimizer directions: pre-norm now applies to the Muon leaves beside Sparrow (test_directions)."""
    grads = _tree()
    opt = _grug_scale_with_muon(pre_norm="out", sparrow=True)
    out, _ = opt.update(grads, opt.init(grads), grads)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out))


def test_sparrow_jits():
    grads = _tree()
    opt = _grug_scale_with_muon(sparrow=True)
    out, _ = jax.jit(opt.update)(grads, opt.init(grads), grads)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out))


def test_scope_modes():
    from experiments.grug.fast_track.grugmuon_stacked import SPARROW_SCOPES

    up, g, q = ("x.mlp.expert_mlp.w_up", (2, 3, 16, 24)), ("kda_blocks.stacked.attn.w_g", (2, 32, 48)), ("x.attn.w_q", (2, 32, 32))
    want = {"up": ("rowspec", "spectral", "spectral"), "up_g": ("rowspec", "row", "spectral"),
            "up_g_attn": ("rowspec", "row", "rowspec")}
    assert set(want) == set(SPARROW_SCOPES)
    for scope, modes in want.items():
        assert tuple(sparrow_mode(n, s, scope) for n, s in (up, g, q)) == modes, scope
    assert sparrow_mode("x.attn.w_o", (2, 32, 32), "up_g_attn") == "spectral"
    assert sparrow_mode("x.attn.w_dkv", (2, 32, 16), "up_g_attn") == "rowspec"
    with pytest.raises(ValueError, match="scope"):
        sparrow_mode(*up, "attn")
    with pytest.raises(ValueError, match="sparrow_scope"):
        _grug_scale_with_muon(sparrow=True, sparrow_scope="all")


def test_scope_up_keeps_gate_on_muon_and_attn_row_normalizes_q():
    grads = _tree()
    muon = _step(False, grads)
    opt = lambda scope: _grug_scale_with_muon(momentum=0.0, nesterov=False, steps=5, sparrow=True, sparrow_scope=scope)
    run = lambda scope: opt(scope).update(grads, opt(scope).init(grads), grads)[0]
    up, attn, default = run("up"), run("up_g_attn"), _step(True, grads)
    k = lambda d: d["kda_blocks"]["stacked"]["attn"]
    e = lambda d: d["stacked_blocks"]["stacked"]["mlp"]["expert_mlp"]["w_up"]
    assert np.array_equal(np.asarray(k(up)["w_g"]), np.asarray(k(muon)["w_g"]))
    assert np.array_equal(np.asarray(e(up)), np.asarray(e(default)))
    assert np.array_equal(np.asarray(k(attn)["w_g"]), np.asarray(k(default)["w_g"]))
    gq = k(grads)["w_q"]
    row = gq / jnp.sqrt(jnp.sum(jnp.square(gq), axis=-2, keepdims=True))
    ref = _step(False, {"x": row})["x"]  # Muon(Row(G)); square, so only the columns Newton-Schulz leaves above 1 clip
    ref = ref / jnp.maximum(1.0, jnp.sqrt(jnp.sum(jnp.square(ref), axis=-2, keepdims=True)))
    assert np.allclose(np.asarray(k(attn)["w_q"]), np.asarray(ref), atol=1e-4)
    assert not np.allclose(np.asarray(k(attn)["w_q"]), np.asarray(k(muon)["w_q"]), atol=1e-3)


def test_scope_on_the_recipe_model():
    """The recipe's tiny model (MLA global, KDA local, latent MoE with a tall expert w_up as at d512: latent 256 ->
    384): every leaf a scope changes is on a MuonH sphere group, and the scopes nest as documented."""
    import dataclasses

    import equinox as eqx
    from jax.sharding import AxisType, Mesh

    from experiments.grug.fast_track.grugmuon_stacked import _is_matrix_stack, _leaf_name
    from experiments.grug.fast_track.model import Transformer
    from experiments.grug.fast_track.test_radial_muonh import _MUONH_LABELS, _config, _optimizer

    cfg = dataclasses.replace(_config(), intermediate_dim=48, shared_expert_intermediate_dim=48)
    mesh = Mesh(np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
                ("replica_dcn", "data", "expert", "model"), axis_types=(AxisType.Explicit,) * 4)
    with jax.set_mesh(mesh):
        params = eqx.filter(Transformer.init(cfg, key=jax.random.key(0)), eqx.is_array)
    labels = {_leaf_name(p): v for p, v in jax.tree_util.tree_flatten_with_path(_optimizer().create_mask(params))[0]}
    leaves = {_leaf_name(p): x for p, x in jax.tree_util.tree_flatten_with_path(params)[0]}
    modes = {sc: {n: sparrow_mode(n, x.shape, sc) for n, x in leaves.items()
                  if _is_matrix_stack(x) and sparrow_mode(n, x.shape, sc) != "spectral"}
             for sc in ("up", "up_g", "up_g_attn")}
    print({sc: sorted(m.items()) for sc, m in modes.items()})
    assert modes["up"] and all(n.endswith("expert_mlp.w_up") and m == "rowspec" for n, m in modes["up"].items())
    g = {n: m for n, m in modes["up_g"].items() if n not in modes["up"]}
    assert g and all(n.endswith("attn.w_g") and m == "row" for n, m in g.items())
    a = {n: m for n, m in modes["up_g_attn"].items() if n not in modes["up_g"]}
    assert any(".w_dkv" in n for n in a) and any("kda" in n and n.endswith(".w_k") for n in a)
    assert all(m == "rowspec" for m in a.values())
    for n in modes["up_g_attn"]:
        assert labels[n] in _MUONH_LABELS, (n, labels[n])


def test_scope_env_and_config():
    from experiments.belay_loop.speedrun_arm import sparrow_scope_extras

    assert sparrow_scope_extras(("a",), True, {}) == (("a",), "")
    assert sparrow_scope_extras(("a",), True, {"MUON_SPARROW_SCOPE": "up_g"}) == (("a",), "")
    assert sparrow_scope_extras(("a",), True, {"MUON_SPARROW_SCOPE": "up"}) == (("a", "muon_sparrow_scope=up"), "-spsup")
    assert sparrow_scope_extras((), True, {"MUON_SPARROW_SCOPE": "up_g_attn"})[1] == "-spsupgattn"
    with pytest.raises(ValueError, match="MUON_SPARROW=1"):
        sparrow_scope_extras((), False, {"MUON_SPARROW_SCOPE": "up"})
    with pytest.raises(ValueError, match="must be one of"):
        sparrow_scope_extras((), True, {"MUON_SPARROW_SCOPE": "attn"})

    import dataclasses

    from experiments.grug.fast_track.test_radial_muonh import _optimizer

    with pytest.raises(ValueError, match="needs muon_sparrow"):
        dataclasses.replace(_optimizer(), muon_sparrow_scope="up").build(10)
    with pytest.raises(ValueError, match="matrix_direction"):
        dataclasses.replace(_optimizer(), muon_sparrow=True, matrix_direction="okls").build(10)


def _mesh_tree():
    """Recipe-named leaves whose dims shard over data=2 and expert=2: tall expert w_up (rowspec), transposed MLA
    w_dkv (32 -> 16: its output units are rows of the wide copy), KDA w_g (row), the rest Muon."""
    rng = np.random.default_rng(1)
    g = lambda *s: jnp.asarray(rng.standard_normal(s) * rng.uniform(0.2, 5.0, size=s[:-1] + (1,)), jnp.float32)
    return {
        "stacked_blocks": {"stacked": {
            "mlp": {"expert_mlp": {"w_up": g(2, 4, 16, 24), "w_down": g(2, 4, 24, 16)}},
            "shared": [{"w_up": g(2, 32, 24), "w_down": g(2, 24, 32)}],
            "attn": {"w_q": g(2, 32, 32), "w_dkv": g(2, 32, 16), "w_o": g(2, 32, 32)},
        }},
        "kda_blocks": {"stacked": {"attn": {"w_g": g(2, 32, 48), "w_q": g(2, 32, 32), "w_k": g(2, 32, 32),
                                            "w_v": g(2, 32, 32)}}},
    }


def check_fused_matches_reference(shape, chunk_bytes=None) -> None:
    """Under a CPU mesh (the bucketed route), the fused Sparrow path (column norm / clip inside the bucket, no
    Newton-Schulz for Row leaves) equals the reference path on every scope, to bf16 rounding."""
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from experiments.grug.fast_track import grugmuon_stacked as gm

    assert jax.default_backend() != "gpu"
    if chunk_bytes is not None:
        gm._NS_CHUNK_BYTES = chunk_bytes  # force the one-leaf-at-a-time (oversized bucket) routes
    n = int(np.prod(shape))
    mesh = Mesh(np.asarray(jax.devices()[:n]).reshape(shape), ("replica_dcn", "data", "expert", "model"),
                axis_types=(AxisType.Explicit,) * 4)
    assert gm._intra_rack_axes(mesh)
    raw = _mesh_tree()
    spec = lambda x: P(None, "expert", "data", "model") if x.ndim == 4 else P(None, "data", "model")
    def run(**kw):
        tx = gm._grug_scale_with_muon(**kw)
        with jax.set_mesh(mesh):
            params = jax.tree.map(lambda x: jax.device_put(x, NamedSharding(mesh, spec(x))), raw)
            upd, _ = jax.jit(tx.update)(params, tx.init(params), params)
        return {gm._leaf_name(p): np.asarray(x) for p, x in jax.tree_util.tree_flatten_with_path(upd)[0]}

    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    muon = run()
    for scope in gm.SPARROW_SCOPES:
        outs = {impl: run(sparrow=True, sparrow_scope=scope, sparrow_impl=impl) for impl in gm.SPARROW_IMPLS}
        for name, ref in outs["reference"].items():
            got = outs["fused"][name]
            mode = gm.sparrow_mode(name, ref.shape, scope)
            r = rel(got, ref)
            print(f"  {scope} {name} {mode}: fused vs reference {r:.4f}, muon vs reference {rel(muon[name], ref):.4f}")
            # bf16 Newton-Schulz: the fused pre-norm rounds the bf16 copy (the reference rounds the f32 quotient),
            # and r14257 measured 2.0% on an expert w_up from that alone; the mesh-route test allows atol 2e-2.
            assert r < 4e-2, (shape, chunk_bytes, scope, name, mode, r)
            if mode == "rowspec":  # and it is Sparrow's direction, not Muon's: far closer to the reference than Muon
                assert r < 0.5 * rel(muon[name], ref), (shape, chunk_bytes, scope, name, r, rel(muon[name], ref))
            if mode == "row":
                np.testing.assert_array_equal(got, ref, err_msg=f"{scope} {name}")
            if mode == "rowspec":
                assert np.sqrt((got.astype(np.float64) ** 2).sum(-2)).max() <= 1.0 + 1e-3, (scope, name)
        print(f"mesh {shape} chunk={chunk_bytes} {scope}: fused == reference", flush=True)


@pytest.mark.timeout(1800)
def test_fused_matches_reference_on_every_route():
    from pathlib import Path

    from levanter.testing.cpu_devices import run_on_cpu_devices

    head = f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import test_sparrow as t; "
    run_on_cpu_devices(head + "t.check_fused_matches_reference((1, 2, 2, 1)); "  # replicated stacks, expert batches
                       "t.check_fused_matches_reference((1, 2, 1, 1)); "  # 4D leaves without expert sharding
                       "t.check_fused_matches_reference((1, 2, 2, 1), chunk_bytes=0)",  # oversized-bucket routes
                       device_count=4)


def test_impl_validation():
    with pytest.raises(ValueError, match="sparrow_impl"):
        _grug_scale_with_muon(sparrow=True, sparrow_impl="fast")
