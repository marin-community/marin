# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local attention probe of a dense ladder checkpoint.

Run ``python -m experiments.grug.fast_track.ark_probe DATA_DIR ROWS OUT.json SIZE K=V,K=V`` with DATA_DIR from
``ark_probe_extract`` the ladder size (d512, d768, ...) and the model settings the checkpoint was trained with.

Instrumented forward built from the model's own modules (norms, projections, q/k transform, MLP), with the
attention probabilities materialized explicitly and checked against the module outputs. Writes probe_out.json."""

import dataclasses
import json
import math
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh
from levanter.grug.attention import AttentionMask
from levanter.grug.attention._core import _rotary_cache

from experiments.grug.fast_track.ark_probe_analyses import run as run_analyses
from experiments.grug.fast_track.launch import V16384_VOCAB, _apply_settings, _h100_ladder_model, _h100_ladder_rung
from experiments.grug.fast_track.model import Transformer, _embedding_gather, _is_long_layer, rms_norm

DATA = sys.argv[1]
DOC_ROWS = [int(x) for x in sys.argv[2].split(",")]
OUT = sys.argv[3]
FAR = 64  # "distant" use: query at least this many tokens after the key
TAIL_EXCLUDE = 512  # keys this close to the end have too few downstream queries to call dormant
THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.1)
MAP_BINS = 128
CAND_CHUNK = 1024
EOS_ID = 1  # <|end_of_text|>; training starts a new attention segment after it

jax.config.update("jax_default_matmul_precision", "highest")
cfg = dataclasses.replace(_h100_ladder_model(_h100_ladder_rung(sys.argv[4]), dense=True), vocab_size=V16384_VOCAB)
cfg = _apply_settings(cfg, dict(item.split("=", 1) for item in sys.argv[5].split(",")))
L, H, D = cfg.num_layers, cfg.num_heads, cfg.inferred_head_dim
mesh = Mesh(
    np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
    ("replica_dcn", "data", "expert", "model"),
    axis_types=(AxisType.Explicit,) * 4,
)
with open(f"{DATA}/vocab_strings.json") as f:
    vocab = json.load(f)
assert vocab[EOS_ID] == "<|end_of_text|>", vocab[EOS_ID]
docs_npz = np.load(f"{DATA}/docs.npz")
cand_rows = list(docs_npz["candidate_rows"])
docs = np.stack([docs_npz["candidates"][cand_rows.index(r)] for r in DOC_ROWS])
S = docs.shape[1]


def load_model() -> Transformer:
    params = np.load(f"{DATA}/params.npz")
    model = Transformer.init(cfg, key=jax.random.PRNGKey(0))
    leaves, treedef = jax.tree_util.tree_flatten_with_path(model)
    new = []
    for path, leaf in leaves:
        key = jax.tree_util.keystr(path)
        if eqx.is_array(leaf):
            arr = params[key]
            assert arr.shape == leaf.shape, (key, arr.shape, leaf.shape)
            new.append(jnp.asarray(arr, leaf.dtype))
        else:
            new.append(leaf)
    return jax.tree_util.tree_unflatten(treedef, new)


def layer_mask(i: int, seg) -> AttentionMask:
    long = _is_long_layer(i, L, cfg.global_every)
    return AttentionMask(is_causal=True, sliding_window=None if long else cfg.sliding_window, segment_ids=(seg, seg))


def segment_ids(tokens: np.ndarray) -> np.ndarray:
    """Document ids as training builds them: a new segment starts after every end-of-text token."""
    starts = np.zeros(len(tokens), np.int32)
    starts[1:] = tokens[:-1] == EOS_ID
    return np.cumsum(starts, dtype=np.int32)


def final_logits(model, r):
    h = model.final_norm(r)
    if model.final_gated_norm is not None:
        h = model.final_gated_norm(h)
    return jnp.einsum("...d,dv->...v", h, model.output_proj, preferred_element_type=jnp.float32)


@eqx.filter_jit
def attn_parts(block, h, is_long, seg):
    """Explicit attention of one block on ``h [1,S,D]``: probabilities ``[H,S,S]``, the branch output, and the
    post-transform q/k/v (for the hypothetical-query decode)."""
    attn = block.attn
    attn_in = block.attn_input(h)
    q, k, v = attn._gqa_qkv(attn_in, None, is_long, None)
    q, k = attn._transform_qk(q, k, None, False)
    n = h.shape[1]
    scores = jnp.einsum("bqhd,bkd->bhqk", q.astype(jnp.float32), k[:, :, 0].astype(jnp.float32)) / math.sqrt(D)
    qi = jnp.arange(n)[:, None]
    ki = jnp.arange(n)[None, :]
    ok = (ki <= qi) & jnp.where(is_long, True, ki >= qi - (cfg.sliding_window - 1)) & (seg[None, :] == seg[:, None])
    scores = jnp.where(ok, scores, -jnp.inf)
    p = jax.nn.softmax(scores, axis=-1)
    o = jnp.einsum("bhqk,bkd->bqhd", p, v[:, :, 0].astype(jnp.float32))
    vv = v[:, :, 0][:, :, None, :].astype(jnp.float32)
    if cfg.attn_xsa:
        o = o - (jnp.sum(o * vv, -1, keepdims=True) / (jnp.sum(vv * vv, -1, keepdims=True) + 1e-6)) * vv
    if attn.attn_gate is not None:
        gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", attn_in, attn.attn_gate).astype(jnp.float32))
        o = gate[..., None] * o
    out = jnp.einsum("bsh,hd->bsd", o.reshape(1, n, H * D).astype(h.dtype), attn.w_o)
    return p[0], out, q[0], k[0, :, 0], v[0, :, 0], attn_in


def forward(model, tokens):
    """Residual stream after every component, per-layer attention probabilities and post-transform k/v."""
    tok = jnp.asarray(tokens)[None]
    seg = jnp.asarray(segment_ids(np.asarray(tokens)))[None]
    h = _embedding_gather(model.token_embed, tok)
    h = model.embed_norm(h)
    if model.embed_gated_norm is not None:
        h = model.embed_gated_norm(h)
    stages, names, probs, kv, deltas = [h[0]], ["embed"], [], [], []
    for i, block in enumerate(model.layers()):
        is_long = _is_long_layer(i, L, cfg.global_every)
        p, attn_out, _, k, v, _ = attn_parts(block, h, jnp.asarray(is_long), seg[0])
        ref, _ = block.attn_branch(h, layer_mask(i, seg), is_long, is_long)
        err = float(jnp.max(jnp.abs(ref - attn_out)) / (jnp.max(jnp.abs(ref)) + 1e-9))
        assert err < 2e-2, (i, err)
        h = h + ref
        stages.append(h[0])
        names.append(f"L{i}.attn")
        deltas.append(ref[0])
        mlp_out, _ = block.mlp_branch(h, layer_mask(i, seg))
        h = h + mlp_out
        stages.append(h[0])
        names.append(f"L{i}.mlp")
        deltas.append(mlp_out[0])
        probs.append(np.asarray(p, np.float16))
        kv.append((k, v))
    return stages, names, probs, kv


def token_loss(model, final_h, tokens):
    logits = final_logits(model, final_h)
    lp = jax.nn.log_softmax(logits, -1)
    tgt = jnp.asarray(tokens[1:])
    return np.asarray(-jnp.take_along_axis(lp[:-1], tgt[:, None], -1)[:, 0])


def model_loss_check(model, tokens) -> list[tuple[int, int, float]]:
    """The model's own loss on each document of the row, run alone with a plain causal mask: ``(start, n, mean
    loss of the document's first n predictions)``.

    RoPE and the window depend only on relative position, so a document run alone sees exactly what it sees inside
    the row under training's document masking. The CPU path drops the sliding window from the scan mask, so only
    predictions inside the first window are compared."""
    seg = segment_ids(np.asarray(tokens))
    loss_fn = eqx.filter_jit(lambda m, t, ww: m.next_token_loss(t, ww, mask=AttentionMask(is_causal=True)))
    out = []
    for s_id in np.unique(seg):
        pos = np.where(seg == s_id)[0]
        a, m = int(pos[0]), len(pos)
        n = min(m - 1, cfg.sliding_window - 1)
        if n < 1:
            continue
        tok = jnp.asarray(tokens[a : a + m])[None]
        w = jnp.zeros_like(tok, jnp.float32).at[:, :n].set(1.0)
        out.append((a, n, float(loss_fn(model, tok, w))))
    return out


def categorize(s: str) -> str:
    if s.strip() == "":
        return "newline" if "\n" in s else "whitespace"
    t = s.strip()
    if all(not c.isalnum() for c in t):
        return "punct/symbol"
    if t.isdigit():
        return "digits"
    if s[0] == " " or s[0] == "\n":
        return "word-start (cap)" if t[0].isupper() else "word-start"
    return "subword-continuation"


def main():
    t0 = time.time()
    with jax.set_mesh(mesh):
        model = load_model()
        out = {
            "config": {
                "layers": L,
                "heads": H,
                "head_dim": D,
                "window": cfg.sliding_window,
                "long_layers": [i for i in range(L) if _is_long_layer(i, L, cfg.global_every)],
                "xsa": cfg.attn_xsa,
                "seq": S,
            },
            "docs": [],
        }
        check = [model_loss_check(model, d) for d in docs]
        print("model loss per document (start, n, loss):", check, time.time() - t0)
        per_doc = []
        for di, tokens in enumerate(docs):
            stages, names, probs, kv = forward(model, tokens)
            loss = token_loss(model, stages[-1], tokens)
            for a, n, ref in check[di]:
                mine = float(np.mean(loss[a : a + n]))
                print(f"doc {di} document at {a}: instrumented loss {mine:.4f} vs model alone {ref:.4f} ({n} tokens)")
                assert abs(mine - ref) < 2e-3
            print(f"doc {di}: full-row loss {loss.mean():.4f}")
            per_doc.append((stages, names, probs, kv, loss))
            out["docs"].append(
                {
                    "row": int(DOC_ROWS[di]),
                    "ids": [int(x) for x in tokens],
                    "loss": [None] + [round(float(x), 4) for x in loss],
                }
            )
        out["stage_names"] = per_doc[0][1]
        analyses(model, per_doc, out)
    with open(OUT, "w") as f:
        json.dump(out, f)
    print("wrote", OUT, time.time() - t0)


def analyses(model, per_doc, out):
    run_analyses(
        model,
        per_doc,
        out,
        docs,
        vocab,
        cfg,
        final_logits,
        attn_parts,
        [segment_ids(d) for d in docs],
        categorize,
        dict(FAR=FAR, TAIL_EXCLUDE=TAIL_EXCLUDE, THRESHOLDS=THRESHOLDS, MAP_BINS=MAP_BINS, CAND_CHUNK=CAND_CHUNK),
        _rotary_cache,
        rms_norm,
        _embedding_gather,
        _is_long_layer,
    )


if __name__ == "__main__":
    main()
