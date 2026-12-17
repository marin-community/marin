# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the MTP head trainer on a tiny random Hero (EP4 CPU mesh, ring MoE, reference attention)."""

import dataclasses
import itertools
import json
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, RotaryConfig
from levanter.testing.devices import use_test_devices
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from experiments.grug.moe_hero_ep import model as hm
from experiments.grug.moe_hero_ep.heuristic import HERO_MODEL
from experiments.grug.moe_hero_ep.mtp import export as ex
from experiments.grug.moe_hero_ep.mtp import head as hd
from experiments.grug.moe_hero_ep.mtp.chat_to_packs import ChatPackConfig, convert
from experiments.grug.moe_hero_ep.mtp.frozen import layer_kv, layer_slice, make_target_forward, target_pass
from experiments.grug.moe_hero_ep.mtp.hf_checkpoint import export_config, load_transformer, template
from experiments.grug.moe_hero_ep.mtp.lookup import document_drafts
from experiments.grug.moe_hero_ep.mtp.packs import PackedRows, write_packed_rows
from experiments.grug.moe_hero_ep.mtp.train import MtpTrainConfig, adam_update, loss_chunk_for, run
from experiments.grug.moe_hero_ep.ops.export_metadata import bf16_hf_config, split_expert_names

B, S, W, PAD_BACK = 4, 256, 64, 8  # one row per device of a 4-device mesh
KV_LAYER = 2
MLP_DIM = 192
MESH_AXES = ("replica_dcn", "data", "expert", "context", "model")


def tiny_config() -> hm.GrugModelConfig:
    # 4 layers: 0-2 sliding window (64), 3 global; the capacity factor drops nothing.
    return dataclasses.replace(
        HERO_MODEL,
        vocab_size=512,
        hidden_dim=256,
        intermediate_dim=128,
        shared_expert_intermediate_dim=128,
        num_experts=8,
        num_experts_per_token=2,
        latent_dim=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=1,
        head_dim=64,
        max_seq_len=1024,
        sliding_window=W,
        capacity_factor=8.0,
        attention_implementation="reference",
        moe_implementation="ring",
    )


def random_target(cfg, mesh, seed: int) -> hm.Transformer:
    """BF16 leaves at the exact shapes and shardings: norm gains 1, router bias 0, the rest random (ShortConv taps
    and attention gates too, so their paths matter)."""
    t, leaves = template(cfg, mesh)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    out = []
    for key, (path, leaf) in zip(keys, leaves.items(), strict=True):
        sharding = NamedSharding(mesh, leaf.sharding.spec)
        if path.endswith("router_bias"):
            value = jnp.zeros(leaf.shape, jnp.bfloat16)
        elif path.endswith("/weight") and ("norm" in path or "rms" in path):
            value = jnp.ones(leaf.shape, jnp.bfloat16)
        else:
            std = 0.1 if "sconv" in path else cfg.initializer_std
            value = jax.random.normal(key, leaf.shape, jnp.bfloat16) * jnp.bfloat16(std)
        out.append(jax.device_put(value, sharding))
    return jax.tree.unflatten(jax.tree.structure(t), out)


@pytest.fixture(scope="module")
def target():
    with use_test_devices(B) as devices:
        mesh = Mesh(np.asarray(devices).reshape(1, 1, B, 1, 1), MESH_AXES, axis_types=(AxisType.Explicit,) * 5)
        cfg = tiny_config()
        rng = np.random.default_rng(0)
        tok = rng.integers(0, cfg.vocab_size, (B, S)).astype(np.int32)
        seg = np.zeros((B, S), np.int32)
        seg[:, 150:] = 1  # two documents per row
        seg[:, 240:] = -1  # padding tail
        lw = (rng.random((B, S)) < 0.7).astype(np.float32)
        yield mesh, cfg, random_target(cfg, mesh, seed=1), tok, seg, lw


def _put(mesh, x):
    return jax.device_put(x, NamedSharding(mesh, P(hm._BATCH_AXES, None)))


def _f32(x):
    return np.asarray(jax.device_get(x), np.float32)


def _head_config(cfg) -> hd.HeadConfig:
    return hd.HeadConfig.for_target(cfg, mlp_dim=MLP_DIM, depths=3, kv_layer=KV_LAYER)


@pytest.mark.multidevice
@pytest.mark.parametrize("kv_layer", [1, 3])
def test_target_forward_matches_transformer_and_layer_attention(target, kv_layer, monkeypatch):
    mesh, cfg, model, tok, seg, _ = target
    valid = seg >= 0

    def mask(s):
        return AttentionMask(is_causal=True, segment_ids=(s, s))

    with jax.set_mesh(mesh):
        ref, _ = jax.jit(lambda m, t, s: m(t, mask=mask(s)))(model, _put(mesh, tok), _put(mesh, seg))
        out, overflow = make_target_forward(kv_layer, W, PAD_BACK)(model, _put(mesh, tok), _put(mesh, seg))
        hid = _f32(out.hidden)
        assert hid.shape == (B, W + S + PAD_BACK, cfg.hidden_dim)
        np.testing.assert_allclose(hid[:, W : W + S][valid], _f32(ref)[valid], atol=2e-2, rtol=2e-2)
        assert np.all(hid[:, :W] == 0) and np.all(hid[:, W + S :] == 0)
        np.testing.assert_array_equal(_f32(out.embed)[:, W : W + S], _f32(model.token_embed)[tok])
        assert float(overflow) == 0.0

        # The kept block input is the residual after the first kv_layer layers: its final norms equal the output of
        # the model truncated to those layers.
        _, _, x_in, q_seg, _ = jax.jit(lambda m, t, s: target_pass(m, t, s, kv_layer))(
            model, _put(mesh, tok), _put(mesh, seg)
        )
        first_layers = jax.tree.map(lambda a: a[:kv_layer], model.stacked_blocks.stacked)
        sub_leaves = jax.tree.leaves(eqx.tree_at(lambda m: m.stacked_blocks.stacked, model, first_layers))
        sub_template, _ = template(dataclasses.replace(cfg, num_layers=kv_layer), mesh)
        sub = jax.tree.unflatten(jax.tree.structure(sub_template), sub_leaves)
        ref_in, _ = jax.jit(lambda m, t, s: m(t, mask=mask(s)))(sub, _put(mesh, tok), _put(mesh, seg))
        got_in = jax.jit(lambda m, x: m.final_gated_norm(m.final_norm(x)))(model, x_in)
        np.testing.assert_allclose(_f32(got_in)[valid], _f32(ref_in)[valid], atol=2e-2, rtol=2e-2)

        # layer_kv is what the layer's own attention passes to the kernel (captured in a direct, unscanned call).
        captured = []
        kernel = hm.attention

        def spy(q, k, v, m_, **kw):
            captured.append((k, v))
            return kernel(q, k, v, m_, **kw)

        monkeypatch.setattr(hm, "attention", spy)
        is_global = hd.is_global_layer(cfg, kv_layer)
        block = layer_slice(model.stacked_blocks.stacked, kv_layer)

        def direct(m, b, x, s):
            captured.clear()
            am = AttentionMask(is_causal=True, sliding_window=None if is_global else W, segment_ids=(s, s))
            b.attn(b.attn_gated_norm(b.rms_attn(x)), am, disable_rope=is_global, is_global=is_global)
            k_ref, v_ref = captured[0]
            k, v = layer_kv(m, x, s, kv_layer)
            return k, v, k_ref, v_ref

        k, v, k_ref, v_ref = jax.jit(direct)(model, block, x_in, q_seg)
    assert np.abs(_f32(k) - _f32(k_ref))[valid].max() < 1e-2
    assert np.abs(_f32(v) - _f32(v_ref))[valid].max() < 1e-2
    np.testing.assert_allclose(_f32(out.k)[:, W : W + S][valid], _f32(k)[valid], atol=2e-2)


@pytest.mark.multidevice
def test_target_forward_with_moe_token_chunks_matches_unchunked(target):
    mesh, _, model, tok, seg, _ = target
    with jax.set_mesh(mesh):
        whole, _ = make_target_forward(KV_LAYER, W, PAD_BACK)(model, _put(mesh, tok), _put(mesh, seg))
        chunked, overflow = make_target_forward(KV_LAYER, W, PAD_BACK, moe_token_chunks=4)(
            model, _put(mesh, tok), _put(mesh, seg)
        )
    assert float(overflow) == 0.0
    for name in ("hidden", "embed", "k", "v"):
        np.testing.assert_array_equal(_f32(getattr(chunked, name)), _f32(getattr(whole, name)), err_msg=name)


def test_rope_at_positions_matches_target_rope():
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 300, 4, 128), jnp.float32)
    ref, _ = hm._apply_rotary_embedding_fused(
        x, x, seq_len=300, head_dim=128, rotary_dim=64, rope=RotaryConfig(theta=10000.0), disable_rope=False
    )
    np.testing.assert_allclose(np.asarray(hd.rope_at_positions(x, jnp.arange(300), 64, 10000.0)), ref, atol=1e-5)
    # A window starting at position 100 equals rows 100: of the full-row rotation.
    got = hd.rope_at_positions(x[:, 100:], jnp.arange(100, 300), 64, 10000.0)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref[:, 100:]), atol=1e-5)


def test_loss_chunks_tile_a_body_the_default_chunk_does_not_divide():
    # pack_len 10,000 over 4 windows: a 2,500-token body, which a 1,024-token chunk does not divide.
    body = 2500
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    yq = jax.random.normal(keys[0], (2, body, 8), jnp.float32)
    yt = jax.random.normal(keys[1], (2, body, 8), jnp.float32)
    w = (jax.random.uniform(keys[2], (2, body)) > 0.3).astype(jnp.float32)
    lm_head = jax.random.normal(keys[3], (8, 16), jnp.bfloat16)
    chunk = loss_chunk_for(body)
    assert chunk < body
    loss, met = hd.kl_and_stats(yq, yt, w, lm_head, chunk)
    ref_loss, ref_met = hd.kl_and_stats(yq, yt, w, lm_head, body)
    np.testing.assert_allclose(float(loss), float(ref_loss), rtol=1e-5)
    np.testing.assert_allclose(np.asarray(met["kl"]), np.asarray(ref_met["kl"]), rtol=1e-6, atol=1e-6)


def _window(fr, seg, lw, ws: hd.WindowSpec, j: int) -> hd.Window:
    """The trainer's window j of padded frozen activations (front padding = halo = W)."""
    segp = np.pad(seg, ((0, 0), (W, PAD_BACK)), constant_values=-1)
    lwp = np.pad(lw, ((0, 0), (W, PAD_BACK)))
    st = j * ws.body
    n = ws.length + ws.depths
    return hd.Window(
        hidden=fr.hidden[:, st : st + n],
        embed=fr.embed[:, st : st + n],
        segment=jnp.asarray(segp[:, st : st + n]),
        label_weight=jnp.asarray(lwp[:, st : st + n]),
        k=fr.k[:, st : st + ws.length],
        v=fr.v[:, st : st + ws.length],
        positions=jnp.asarray(np.arange(ws.length) + st - W),
    )


@pytest.mark.multidevice
def test_head_windows_match_full_row_and_adam_lowers_loss(target):
    mesh, cfg, model, tok, seg, lw = target
    hc = _head_config(cfg)
    dw = (1.0, 0.7, 0.5)
    with jax.set_mesh(mesh):
        fr, _ = make_target_forward(KV_LAYER, W, PAD_BACK)(model, _put(mesh, tok), _put(mesh, seg))
        tgt = hd.target_output(model)
        # The head's copy of the final norms equals the model's own, on the frozen layer input as on any residual.
        x = jax.random.normal(jax.random.PRNGKey(4), (B, S, cfg.hidden_dim), jnp.float32).astype(jnp.bfloat16)
        model_norms = jax.jit(lambda m, x: m.final_gated_norm(m.final_norm(x)))(model, x)
        np.testing.assert_array_equal(_f32(jax.jit(lambda t, x: t(x))(tgt, x)), _f32(model_norms))
        params = jax.tree.map(
            lambda x: jax.device_put(x, NamedSharding(mesh, P())), hd.MtpHead.init(hc, jax.random.PRNGKey(3))
        )
        # The full row as one window vs four windows: the halo covers the attention window.
        full = hd.WindowSpec(body=S, halo=W, depths=3, loss_chunk=128)
        quarter = hd.WindowSpec(body=S // 4, halo=W, depths=3, loss_chunk=32)
        f = jax.jit(
            lambda p, win, ws: hd.window_forward(p, tgt, hc, ws, win, "reference", dw, temps=(0.7,)),
            static_argnums=(2,),
        )
        tot_full, out_full = f(params, _window(fr, seg, lw, full, 0), full)
        sums_full = jax.device_get(hd.summarize(out_full))
        acc, tot_q = None, 0.0
        for j in range(4):
            t, o = f(params, _window(fr, seg, lw, quarter, j), quarter)
            tot_q += float(t)
            s = jax.device_get(hd.summarize(o))
            acc = s if acc is None else {k: acc[k] + s[k] for k in acc}
        np.testing.assert_allclose(tot_q, float(tot_full), rtol=2e-3)
        for k in sums_full:
            np.testing.assert_allclose(acc[k], sums_full[k], rtol=5e-3, atol=1e-3, err_msg=k)

        # The chunked KL equals a direct computation.
        yt = fr.hidden[:, W + 1 : W + 1 + S]
        y = jax.random.normal(jax.random.PRNGKey(5), (B, S, cfg.hidden_dim), jnp.float32).astype(jnp.bfloat16)
        w = jnp.asarray(np.random.default_rng(1).random((B, S)), jnp.float32)
        loss_c, _ = hd.kl_and_stats(y, yt, w, tgt.lm_head, 32)
        zq = jnp.einsum("bcd,dv->bcv", y, tgt.lm_head, preferred_element_type=jnp.float32)
        zt = jnp.einsum("bcd,dv->bcv", yt, tgt.lm_head, preferred_element_type=jnp.float32)
        lt, lq = jax.nn.log_softmax(zt, -1), jax.nn.log_softmax(zq, -1)
        np.testing.assert_allclose(float(loss_c), float(jnp.sum(jnp.sum(jnp.exp(lt) * (lt - lq), -1) * w)), rtol=1e-4)

        # The trainer's Adam steps on one window lower its loss.
        win = _window(fr, seg, lw, quarter, 1)
        g_fn = jax.jit(jax.value_and_grad(lambda p: hd.window_forward(p, tgt, hc, quarter, win, "reference", dw)[0]))
        m = jax.tree.map(jnp.zeros_like, params)
        v = jax.tree.map(jnp.zeros_like, params)
        l0 = None
        for t in range(1, 11):
            loss, g = g_fn(params)
            l0 = float(loss) if l0 is None else l0
            c1, c2 = jnp.float32(1 - 0.9**t), jnp.float32(1 - 0.95**t)
            params, m, v = adam_update(params, m, v, g, jnp.float32(1.0), jnp.float32(3e-3), c1, c2)
    assert float(loss) < 0.9 * l0


def _drafter_reference(W_, h, e, kk, vv, positions, fz: hd.TargetOutput, hc: hd.HeadConfig) -> np.ndarray:
    """The drafter's math in NumPy on the exported tensors: torch [out, in] weights, interleaved-pair half RoPE
    (vLLM's is_neox_style=False with partial_rotary_factor 0.5), sliding-window GQA over the given K/V and the
    target's final norms."""

    def b16(a):
        return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)

    def rms(x, w=None, eps=1e-5):
        x = x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)
        return b16(x * w if w is not None else x)

    def lin(x, w):
        return x @ w.T

    L, H, hdim, Hk, F = h.shape[0], hc.heads, hc.head_dim, hc.kv_heads, hc.mlp_dim
    x = np.concatenate([rms(e, W_["e_norm.weight"]), rms(h, W_["h_norm.weight"])], -1)
    u = b16(lin(x, W_["w_in.weight"]))
    a = rms(u, W_["a_norm.weight"])
    q = rms(b16(lin(a, W_["q_proj.weight"])).reshape(L, H, hdim), None, 1e-6).copy()
    rot = hc.rotary_dim
    inv = 1.0 / (hc.rope_theta ** (np.arange(0, rot, 2) / rot))
    ang = np.asarray(positions)[:, None] * inv[None]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = q[..., 0:rot:2].copy(), q[..., 1:rot:2].copy()
    q[..., 0:rot:2], q[..., 1:rot:2] = x1 * c - x2 * s, x2 * c + x1 * s
    q = b16(q * W_["q_gain"][None, :, None])
    o = np.zeros((L, H, hdim), np.float32)
    for t in range(L):
        lo = max(0, t - hc.window + 1)
        for hh in range(H):
            g = hh // (H // Hk)
            sc = kk[lo : t + 1, g] @ q[t, hh] / np.sqrt(hdim)
            p = np.exp(sc - sc.max())
            o[t, hh] = (p / p.sum()) @ vv[lo : t + 1, g]
    gate = 2 / (1 + np.exp(-lin(a, W_["gate.weight"])))
    o = b16(o * gate[..., None]).reshape(L, H * hdim)
    u = b16(u + lin(o, W_["o_proj.weight"]))
    gu = lin(rms(u, W_["m_norm.weight"]), W_["gate_up.weight"])
    gg, uu = gu[:, :F], gu[:, F:]
    u = b16(u + lin(b16(gg / (1 + np.exp(-gg)) * uu), W_["down.weight"]))
    yn = rms(u, _f32(fz.final_norm_weight))
    gt = lin(yn, _f32(fz.gated_down).T)
    gt = 1 / (1 + np.exp(-lin(gt / (1 + np.exp(-gt)), _f32(fz.gated_up).T)))
    return yn * gt


def test_export_writes_drafter_checkpoint_that_matches_head_block(tmp_path):
    hc = hd.HeadConfig(
        hidden=512,
        heads=4,
        kv_heads=2,
        head_dim=128,
        mlp_dim=384,
        window=16,
        rotary_dim=64,
        rope_theta=10000.0,
        qk_mult=1.66,
        eps=1e-5,
        depths=3,
        kv_layer=2,
        vocab=1000,
        max_positions=4096,
    )
    ks = jax.random.split(jax.random.PRNGKey(11), 12)
    p = hd.MtpHead.init(hc, ks[0])
    p = dataclasses.replace(
        p,
        w_gate=jax.random.normal(ks[1], p.w_gate.shape) * 0.05,
        q_gain=p.q_gain * (1 + 0.1 * jax.random.normal(ks[2], p.q_gain.shape)),
        e_norm=1 + 0.1 * jax.random.normal(ks[3], (512,)),
        m_norm=1 + 0.1 * jax.random.normal(ks[4], (512,)),
    )
    L = 48

    def bf(k, s):
        return jax.random.normal(k, s, jnp.float32).astype(jnp.bfloat16)

    fz = hd.TargetOutput(
        final_norm_weight=1 + 0.1 * jax.random.normal(ks[6], (512,)),
        gated_down=bf(ks[7], (512, 128)) * 0.05,
        gated_up=bf(ks[8], (128, 512)) * 0.05,
        lm_head=bf(ks[5], (512, 1000)) * 0.05,
        eps=1e-5,
    )
    h, e = bf(ks[9], (1, L, 512)), bf(ks[10], (1, L, 512))
    kk, vv = bf(ks[11], (1, L, 2, 128)), bf(jax.random.PRNGKey(99), (1, L, 2, 128))
    positions = jnp.arange(L) + 1000
    seg = jnp.zeros((1, L), jnp.int32)
    mask = AttentionMask(is_causal=True, sliding_window=hc.window, segment_ids=(seg, seg))
    y = _f32(hd.head_block(p, fz, hc, h, e, positions, kk, vv, mask, "reference", seg >= 0))[0]

    hd.save_head(tmp_path / "run" / "head0", p, hc)
    (tmp_path / "run" / ex.EVAL_LOG).write_text(json.dumps({"head": 0, "qmax": 10.0}) + "\n")
    config = ex.export(str(tmp_path / "run" / "head0"), str(tmp_path / "srv"))
    assert json.loads((tmp_path / "srv" / "config.json").read_text()) == {
        "model_type": "grug_moe_mtp",
        "architectures": ["GrugMoeMTPModel"],
        "hidden_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "intermediate_size": 384,
        "sliding_window": 16,
        "kv_layer": 2,
        "rope_theta": 10000.0,
        "rope_fused": True,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "vocab_size": 1000,
        "q_scale": 0.0625,
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    # The FP8 query scale: the next power of two >= 1.5 * qmax / 448.
    assert config["q_scale"] >= 1.5 * 10.0 / 448 > config["q_scale"] / 2
    tensors = load_file(tmp_path / "srv" / "model.safetensors")
    shapes = {name: tuple(t.shape) for name, t in tensors.items()}
    assert shapes == {
        "e_norm.weight": (512,),
        "h_norm.weight": (512,),
        "a_norm.weight": (512,),
        "m_norm.weight": (512,),
        "w_in.weight": (512, 1024),
        "q_proj.weight": (512, 512),
        "q_gain": (4,),
        "gate.weight": (4, 512),
        "o_proj.weight": (512, 512),
        "gate_up.weight": (768, 512),
        "down.weight": (512, 384),
    }
    assert {t.dtype for name, t in tensors.items() if name != "q_gain"} == {np.dtype(ml_dtypes.bfloat16)}
    assert tensors["q_gain"].dtype == np.float32
    tensors = {name: t.astype(np.float32) for name, t in tensors.items()}
    ref = _drafter_reference(tensors, _f32(h)[0], _f32(e)[0], _f32(kk)[0], _f32(vv)[0], positions, fz, hc)
    assert np.abs(ref - y).max() / np.abs(y).max() < 3e-2


def _write_export(model: hm.Transformer, root, shard_tensors: int) -> None:
    """`model` in the export layout: Marin's export mapping, routed experts split per expert, several shards."""
    tensors = {}
    for name, value in hm.grugmoe_inference_state_dict(model).items():
        value = np.asarray(jax.device_get(value)).astype(ml_dtypes.bfloat16)
        names = split_expert_names(name, model.config.num_experts)
        tensors.update({names[0]: value} if len(names) == 1 else {n: value[i] for i, n in enumerate(names)})
    names = list(tensors)
    weight_map = {}
    for i in range(0, len(names), shard_tensors):
        filename = f"model-{i // shard_tensors:05d}.safetensors"
        save_file({n: np.ascontiguousarray(tensors[n]) for n in names[i : i + shard_tensors]}, str(root / filename))
        weight_map.update({n: filename for n in names[i : i + shard_tensors]})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (root / "config.json").write_text(json.dumps(bf16_hf_config(model.config)))


@pytest.mark.multidevice
def test_load_transformer_round_trips_an_export(target, tmp_path):
    mesh, cfg, model, *_ = target
    with jax.set_mesh(mesh):
        _write_export(model, tmp_path, shard_tensors=40)
    loaded_cfg = export_config(str(tmp_path))
    runtime = ("capacity_factor", "attention_implementation", "moe_implementation", "report_capacity_overflow")
    runtime += ("pooled_transport_capacity_factor", "num_expert_waves")
    assert dataclasses.replace(loaded_cfg, **{f: getattr(cfg, f) for f in runtime}) == cfg
    loaded = load_transformer(str(tmp_path), cfg, mesh, threads=4)
    for a, b in zip(jax.tree.leaves(model), jax.tree.leaves(loaded), strict=True):
        assert a.sharding == b.sharding
        np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))


def _brute_force_drafts(doc: list[int], depths: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(doc)
    drafts, hit = np.zeros((n, depths), np.int32), np.zeros(n, bool)
    for i in range(n - 1):
        ctx = doc[: i + 2]
        draft = []
        for m in (4, 3, 2):
            if len(ctx) < m:
                continue
            ends = [j for j in range(m, len(ctx)) if ctx[j - m : j] == ctx[-m:]]
            if ends:
                draft, hit[i] = ctx[ends[-1] : ends[-1] + depths], True
                break
        drafts[i] = (draft + [ctx[-1]] * depths)[:depths]
    return drafts, hit


def test_document_drafts_match_brute_force_ngram_search():
    rng = np.random.default_rng(0)
    for _ in range(20):
        doc = rng.integers(0, 4, size=int(rng.integers(2, 60))).astype(np.int32)
        drafts, hit = document_drafts(doc, 3)
        ref_drafts, ref_hit = _brute_force_drafts(doc.tolist(), 3)
        np.testing.assert_array_equal(hit, ref_hit)
        np.testing.assert_array_equal(drafts, ref_drafts)


def test_packed_rows_reproduce_documents(tmp_path):
    rng = np.random.default_rng(0)
    docs = [
        (rng.integers(0, 100, n).astype(np.int32), (rng.random(n) < 0.5).astype(np.uint8))
        for n in rng.integers(2, 200, 40)
    ]
    rows = write_packed_rows(tmp_path, docs, pack_len=256, validation_documents=5, seed=0)
    seen = []
    for split in ("train", "val"):
        packed = PackedRows(tmp_path, split)
        assert len(packed) == rows[split]
        for i in range(len(packed)):
            r = packed.row(i)
            for d, doc in enumerate(packed.packs[i]):
                at = r.segment_ids == d
                tokens, mask = docs[doc]
                np.testing.assert_array_equal(r.tokens[at], tokens[:-1])
                np.testing.assert_array_equal(r.labels[at], tokens[1:])
                np.testing.assert_array_equal(r.loss_weight[at], mask[1:])
                seen.append(doc)
            assert r.loss_weight[r.segment_ids < 0].sum() == 0
    assert sorted(seen) == list(range(len(docs)))
    assert sum(len(pack) for pack in PackedRows(tmp_path, "val").packs) == 5


def test_chat_conversion_masks_assistant_tokens(tmp_path):
    hello, eot = 2, 1
    words = Tokenizer(WordLevel({"[UNK]": 0, "<|eot_id|>": eot, "hello": hello}, unk_token="[UNK]"))
    words.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words, unk_token="[UNK]", additional_special_tokens=["<|eot_id|>"]
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{% if message['role'] == 'assistant' %}{% generation %}"
        "{{ message['content'] }}<|eot_id|>{% endgeneration %}{% else %}{{ message['content'] }}<|eot_id|>"
        "{% endif %}{% endfor %}"
    )
    tokenizer.save_pretrained(tmp_path / "tok")
    chats = [
        {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello hello"}]},
        {"messages": [{"role": "user", "content": "hello hello"}]},  # no assistant token: skipped
        {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello"}]},
    ]
    (tmp_path / "chats.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chats))
    config = ChatPackConfig(str(tmp_path / "chats.jsonl"), str(tmp_path / "tok"), str(tmp_path / "data"), 1, 16)
    assert convert(config) == {"train": 1, "val": 1}
    tokens = np.load(tmp_path / "data" / "tokens.npy")
    mask = np.load(tmp_path / "data" / "loss_mask.npy")
    offsets = np.load(tmp_path / "data" / "seq_offsets.npy")
    docs = sorted((tokens[a:b].tolist(), mask[a:b].tolist()) for a, b in itertools.pairwise(offsets))
    assert docs == [
        ([hello, eot, hello, eot], [0, 0, 1, 1]),
        ([hello, eot, hello, hello, eot], [0, 0, 1, 1, 1]),
    ]


@pytest.mark.multidevice
def test_training_lowers_eval_kl_and_exports_the_head(target, tmp_path):
    mesh, _, model, *_ = target
    rng = np.random.default_rng(0)
    vocab = 16  # repetitive documents, so prompt lookup finds matches
    docs = [(rng.integers(0, vocab, n).astype(np.int32), np.ones(n, np.uint8)) for n in rng.integers(130, 250, 12)]
    write_packed_rows(tmp_path / "data", docs, pack_len=S, validation_documents=B, seed=0)
    config = MtpTrainConfig(
        checkpoint="",
        data=str(tmp_path / "data"),
        output=str(tmp_path / "out"),
        max_steps=2,
        windows=4,
        learning_rates=(3e-3,),
        warmup=1,
        mlp_dim=MLP_DIM,
        kv_layer=KV_LAYER,
        eval_packs=B,
        eval_every=1,
        save_every=0,
    )
    run(config, model, mesh)
    evals = [json.loads(line) for line in (tmp_path / "out" / "eval.jsonl").read_text().splitlines()]
    assert [e["step"] for e in evals] == [0, 1, 2]
    assert evals[-1]["d1/kl"] < evals[0]["d1/kl"]
    for name in ("chain/greedy", "chain/accept", "chain/lookup", "chain/hyb_greedy", "d1/top1", "d3/accept_t0.7"):
        assert all(math.isfinite(e[name]) for e in evals), name
    assert 1.0 <= evals[-1]["chain/lookup"] <= 1.0 + config.depths
    assert evals[-1]["chain/lkhit_frac"] > 0
    train_log = [json.loads(line) for line in (tmp_path / "out" / "log.jsonl").read_text().splitlines()]
    assert [r["updates"] for r in train_log] == [4, 8]
    exported = ex.export(str(tmp_path / "out" / "head0"), str(tmp_path / "srv"))
    assert exported["kv_layer"] == KV_LAYER and exported["sliding_window"] == W
    assert exported["q_scale"] >= 1.5 * max(e["qmax"] for e in evals) / 448
