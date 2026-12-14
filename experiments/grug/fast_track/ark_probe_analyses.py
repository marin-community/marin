# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyses for ark_probe.py: selected-token forward traces, head maps, global stats, key usage, dormant keys and
hypothetical next-token activators."""

import base64
import math
from collections import Counter, defaultdict

import jax
import jax.numpy as jnp
import numpy as np


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _q8(x: np.ndarray, lo: float = -5.0) -> np.ndarray:
    """log10 values in [lo, 0] -> uint8; 0 stays 0 (masked/zero)."""
    lx = np.log10(np.maximum(x, 1e-12))
    q = np.clip((lx - lo) / (-lo), 0, 1) * 254 + 1
    return np.where(x > 0, q, 0).astype(np.uint8)


def _ctx(vocab, ids, j, before=6, after=2):
    return {
        "pre": "".join(vocab[i] for i in ids[max(0, j - before) : j]),
        "tok": vocab[ids[j]],
        "post": "".join(vocab[i] for i in ids[j + 1 : j + 1 + after]),
    }


def _key_positions(seg: np.ndarray, tail_exclude: int) -> np.ndarray:
    """Positions followed by at least ``tail_exclude`` tokens of their own document (``seg`` is non-decreasing)."""
    seg_end = np.searchsorted(seg, seg, side="right")
    return np.where(seg_end - np.arange(len(seg)) >= tail_exclude)[0]


def _pool_max(p: np.ndarray, bins: int) -> np.ndarray:
    n = p.shape[-1]
    b = n // bins
    return p.reshape(bins, b, bins, b).max(axis=(1, 3))


def run(
    model,
    per_doc,
    out,
    docs,
    vocab,
    cfg,
    final_logits,
    attn_parts,
    segs,
    categorize,
    k,
    rotary_cache,
    rms_norm,
    embedding_gather,
    is_long_layer,
):
    L, H, D, S = cfg.num_layers, cfg.num_heads, cfg.inferred_head_dim, docs.shape[1]
    long_layers = [i for i in range(L) if is_long_layer(i, L, cfg.global_every)]
    n_stage = 2 * L + 1
    out["vocab_subset"] = {}

    # ---- logit lens over every stage for every token: log-prob and rank of the correct next token ----
    lens_lp = np.zeros((len(docs), n_stage, S - 1), np.float32)
    lens_rank = np.zeros((len(docs), n_stage, S - 1), np.int32)

    @jax.jit
    def lens(r, tgt):
        lp = jax.nn.log_softmax(final_logits(model, r), -1)
        lpt = jnp.take_along_axis(lp, tgt[:, None], -1)[:, 0]
        rank = jnp.sum(lp > lpt[:, None], -1)
        return lpt, rank

    for di, (stages, _, _, _, _) in enumerate(per_doc):
        tgt = jnp.asarray(docs[di][1:])
        for si, r in enumerate(stages):
            lpt, rank = lens(r[:-1], tgt)
            lens_lp[di, si] = np.asarray(lpt)
            lens_rank[di, si] = np.asarray(rank)
    out["lens_global"] = {
        "mean_logprob": [round(float(lens_lp[:, s].mean()), 4) for s in range(n_stage)],
        "top1": [round(float((lens_rank[:, s] == 0).mean()), 4) for s in range(n_stage)],
        "median_rank": [float(np.median(lens_rank[:, s])) for s in range(n_stage)],
    }

    # ---- choose ~10 tokens: long-range copies, local completions, surprises ----
    picks = []
    for di, tokens in enumerate(docs):
        loss = per_doc[di][4]
        last_seen = {}
        far_copy, local_easy, hard = [], [], []
        for t in range(1, S - 1):
            bigram = (int(tokens[t]), int(tokens[t + 1]))
            prev = last_seen.get(bigram)
            s = vocab[tokens[t + 1]]
            if prev is not None and t - prev > 800 and loss[t] < 0.3 and len(s.strip()) >= 3:
                far_copy.append((t - prev, t))
            elif prev is None and loss[t] < 0.05 and categorize(s) == "subword-continuation" and t > 500:
                local_easy.append(t)
            if loss[t] > 9 and t > 200:
                hard.append((loss[t], t))
            last_seen[bigram] = t
        far_copy.sort(reverse=True)
        hard.sort(reverse=True)
        rng = np.random.default_rng(di)
        picks += [(di, t, f"long-range copy (same bigram seen {d} tokens earlier)") for d, t in far_copy[:2]]
        if local_easy:
            picks.append((di, int(rng.choice(local_easy)), "local completion (subword, first occurrence)"))
        if hard and di < 1:
            picks.append((di, hard[0][1], "surprise (highest loss)"))
    picks = picks[:10]
    out["selected"] = [
        trace_token(model, per_doc, docs, vocab, final_logits, lens_lp, lens_rank, di, t, why, n_stage, L, H, D, S)
        for di, t, why in picks
    ]
    print("selected", [(p[0], p[1]) for p in picks])

    # ---- head maps: max-pooled full maps, and an exact zoom window, per doc / layer / head ----
    maps = []
    for _, _, probs, _, _ in per_doc:
        zoom0 = 1500
        doc_maps = {"full": [], "zoom": [], "zoom_start": zoom0, "zoom_len": 96}
        for li in range(L):
            for h in range(H):
                p = probs[li][h].astype(np.float32)
                doc_maps["full"].append(_b64(_q8(_pool_max(p, k["MAP_BINS"]))))
                doc_maps["zoom"].append(_b64(_q8(p[zoom0 : zoom0 + 96, zoom0 : zoom0 + 96])))
        maps.append(doc_maps)
    out["maps"] = {"bins": k["MAP_BINS"], "lo": -5.0, "docs": maps}

    # ---- global per-head stats ----
    dist = np.arange(S)[:, None] - np.arange(S)[None, :]
    buckets = [
        ("sink (pos 0)", None),
        ("self", (0, 0)),
        ("prev", (1, 1)),
        ("2-16", (2, 16)),
        ("17-256", (17, 256)),
        ("257-2047", (257, 2047)),
        ("2048+", (2048, S)),
    ]
    head_stats = []
    for li in range(L):
        for h in range(H):
            acc = defaultdict(float)
            nq = 0
            for di in range(len(docs)):
                p = per_doc[di][2][li][h].astype(np.float32)[1:]
                dd = dist[1:]
                nq += p.shape[0]
                ent = -np.sum(p * np.log(np.maximum(p, 1e-30)), -1)
                acc["entropy"] += ent.sum()
                acc["mean_dist"] += np.sum(p * np.maximum(dd, 0), -1).sum()
                acc["max_w"] += p.max(-1).sum()
                acc["sink (pos 0)"] += p[:, 0].sum()
                for name, rng_ in buckets[1:]:
                    m = (dd >= rng_[0]) & (dd <= rng_[1])
                    if name in ("2-16", "17-256", "257-2047", "2048+"):
                        m &= np.arange(S)[None, :] > 0
                    acc[name] += np.sum(p * m, -1).sum()
            row = {"layer": li, "head": h, **{kk: round(float(v / nq), 4) for kk, v in acc.items()}}
            row["eff_keys"] = round(float(math.exp(row["entropy"])), 2)
            head_stats.append(row)
    out["head_stats"] = head_stats

    allloss = np.stack([pd[4] for pd in per_doc])
    nb = 64
    out["loss_by_pos"] = [
        round(float(allloss[:, i * (S - 1) // nb : (i + 1) * (S - 1) // nb].mean()), 4) for i in range(nb)
    ]
    resid = []
    for si in range(n_stage):
        r = np.concatenate([np.asarray(per_doc[di][0][si], np.float32) for di in range(len(docs))])
        rms = np.sqrt((r**2).mean(-1))
        dim_absmean = np.abs(r).mean(0)
        top = np.argsort(-dim_absmean)[:5]
        resid.append(
            {
                "rms_mean": round(float(rms.mean()), 3),
                "rms_p99": round(float(np.percentile(rms, 99)), 3),
                "top_dims": [[int(d), round(float(dim_absmean[d]), 3)] for d in top],
                "dim_ratio": round(float(dim_absmean[top[0]] / np.median(dim_absmean)), 2),
                "max_abs": round(float(np.abs(r).max()), 2),
            }
        )
    out["resid"] = resid
    # Tokens whose residual has the largest norm at mid-depth (massive-activation tokens).
    mid = L  # after L{L/2} mlp
    big = []
    for di in range(len(docs)):
        r = np.asarray(per_doc[di][0][mid], np.float32)
        nrm = np.sqrt((r**2).mean(-1))
        for j in np.argsort(-nrm)[:4]:
            big.append({"doc": di, "pos": int(j), "rms": round(float(nrm[j]), 2), **_ctx(vocab, docs[di], int(j))})
    out["massive_tokens"] = big

    # ---- key usage downstream ----
    tail = S - k["TAIL_EXCLUDE"]
    # A key counts only if TAIL_EXCLUDE tokens of its own document follow it in the row: later documents cannot
    # attend to it (training blocks attention at document boundaries), so it would read as dormant by construction.
    key_idx = [_key_positions(segs[di], k["TAIL_EXCLUDE"]) for di in range(len(docs))]
    usage = {}  # (li, h) -> arrays over docs*keys
    for li in range(L):
        for h in range(H):
            umax, ufar, usum = [], [], []
            for di in range(len(docs)):
                p = per_doc[di][2][li][h].astype(np.float32)
                strict = np.tril(p, -1)  # queries strictly after the key
                far = np.tril(p, -k["FAR"])
                umax.append(strict.max(0)[key_idx[di]])
                ufar.append(far.max(0)[key_idx[di]])
                usum.append(strict.sum(0)[key_idx[di]])
            usage[(li, h)] = tuple(np.concatenate(x) for x in (umax, ufar, usum))
    edges = np.linspace(-5, 0, 51)
    key_usage = {"edges": edges.tolist(), "heads": []}
    for (li, h), (umax, ufar, usum) in usage.items():
        lorenz_x = np.concatenate([[0.001, 0.005], np.linspace(0.01, 1, 40)])
        srt = np.sort(usum)[::-1]
        cum = np.cumsum(srt) / srt.sum()
        lor = [round(float(cum[max(0, int(x * len(srt)) - 1)]), 4) for x in lorenz_x]
        key_usage["heads"].append(
            {
                "layer": li,
                "head": h,
                "hist_max": np.histogram(np.log10(np.maximum(umax, 1e-5)), edges)[0].tolist(),
                "hist_far": np.histogram(np.log10(np.maximum(ufar, 1e-5)), edges)[0].tolist(),
                "frac_below_max": [round(float((umax < t).mean()), 4) for t in k["THRESHOLDS"]],
                "frac_below_far": [round(float((ufar < t).mean()), 4) for t in k["THRESHOLDS"]],
                "lorenz_x": lorenz_x.round(4).tolist(),
                "lorenz": lor,
            }
        )
    key_usage["thresholds"] = list(k["THRESHOLDS"])

    # Per-layer usage = max over heads; dormant = never used (from FAR+ tokens away) above tau in a layer.
    tau = 0.01
    layer_far = np.stack([np.max(np.stack([usage[(li, h)][1] for h in range(H)]), 0) for li in range(L)])  # [L, N]
    layer_max = np.stack([np.max(np.stack([usage[(li, h)][0] for h in range(H)]), 0) for li in range(L)])
    key_ids = np.concatenate([docs[di][key_idx[di]] for di in range(len(docs))])
    key_doc = np.concatenate([np.full(len(key_idx[di]), di) for di in range(len(docs))])
    key_pos = np.concatenate(key_idx)
    cats = np.array([categorize(vocab[i]) for i in key_ids])
    dormant_far = layer_far < tau  # [L, N]
    key_usage["layer_frac_dormant_far"] = [
        [round(float((layer_far[li] < t).mean()), 4) for t in k["THRESHOLDS"]] for li in range(L)
    ]
    key_usage["layer_frac_dormant_any"] = [
        [round(float((layer_max[li] < t).mean()), 4) for t in k["THRESHOLDS"]] for li in range(L)
    ]
    glob = np.max(layer_far[long_layers], 0)
    key_usage["global_layers_dormant_far"] = [round(float((glob < t).mean()), 4) for t in k["THRESHOLDS"]]
    key_usage["all_layers_dormant_far"] = [round(float((layer_far.max(0) < t).mean()), 4) for t in k["THRESHOLDS"]]
    # By category and by position.
    cat_rows = []
    for c in sorted(set(cats)):
        m = cats == c
        cat_rows.append(
            {
                "cat": c,
                "n": int(m.sum()),
                "dormant_far_global": round(float((glob[m] < tau).mean()), 4),
                "per_layer": [round(float(dormant_far[li][m].mean()), 4) for li in range(L)],
            }
        )
    key_usage["by_category"] = cat_rows
    pos_bins = 16
    key_usage["by_position"] = [
        round(float((glob[(key_pos >= b * tail // pos_bins) & (key_pos < (b + 1) * tail // pos_bins)] < tau).mean()), 4)
        for b in range(pos_bins)
    ]
    # Frequent token strings: most dormant and most used (global layers, far use).
    by_tok = defaultdict(list)
    for i, g in zip(key_ids, glob, strict=True):
        by_tok[int(i)].append(g)
    freq = [(t, v) for t, v in by_tok.items() if len(v) >= 8]
    tok_rows = [
        {
            "tok": vocab[t],
            "n": len(v),
            "dormant": round(float(np.mean(np.array(v) < tau)), 3),
            "median_far_use": round(float(np.median(v)), 4),
        }
        for t, v in freq
    ]
    tok_rows.sort(key=lambda r: -r["dormant"])
    key_usage["tokens_most_dormant"] = tok_rows[:20]
    key_usage["tokens_least_dormant"] = sorted(tok_rows, key=lambda r: r["dormant"])[:20]
    # Rank-frequency: does dormancy track how common the token is in the doc?
    counts = Counter(int(i) for i in key_ids)
    fb = [(1, 1), (2, 3), (4, 10), (11, 50), (51, 10**9)]
    key_pairs = list(zip(key_ids, glob, strict=True))
    key_usage["by_doc_frequency"] = [
        {
            "range": f"{a}-{b if b < 10**9 else ''}",
            "dormant": round(float(np.mean([g < tau for i, g in key_pairs if a <= counts[int(i)] <= b])), 4),
        }
        for a, b in fb
    ]
    out["key_usage"] = key_usage

    # Examples: most used and dormant keys in the global layers.
    order = np.argsort(-glob)
    out["most_used_keys"] = [
        {
            "doc": int(key_doc[j]),
            "pos": int(key_pos[j]),
            "far_use": round(float(glob[j]), 4),
            **_ctx(vocab, docs[key_doc[j]], int(key_pos[j])),
        }
        for j in order[:25]
    ]

    # ---- hypothetical next tokens: every vocab token as the query at the last position ----
    act = hypothetical(
        model,
        per_doc,
        docs,
        vocab,
        cfg,
        final_logits,
        rotary_cache,
        rms_norm,
        embedding_gather,
        is_long_layer,
        segs,
        k["CAND_CHUNK"],
    )
    hyp = {"layers": long_layers, "docs": []}
    for di in range(len(docs)):
        best_w, best_tok, real_w = act[di]  # [L, H, S-1]
        p = S - 1
        rows = []
        # The hypothetical query at p sees only its own document's keys.
        same = segs[di][key_idx[di]] == segs[di][p]
        kp = key_idx[di][same]
        for li in long_layers:
            bw = best_w[li].max(0)[kp]
            bt = best_tok[li][best_w[li].argmax(0), np.arange(p)][kp]
            bh = best_w[li].argmax(0)[kp]
            rw = real_w[li].max(0)[kp]
            far_use = layer_far[li][key_doc == di][same]
            rows.append({"layer": li, "pos": kp, "best": bw, "tok": bt, "head": bh, "real": rw, "far_use": far_use})
        hyp["docs"].append(rows)
    summary = []
    examples = []
    for li_idx, li in enumerate(long_layers):
        bw = np.concatenate([hyp["docs"][di][li_idx]["best"] for di in range(len(docs))])
        fu = np.concatenate([hyp["docs"][di][li_idx]["far_use"] for di in range(len(docs))])
        rw = np.concatenate([hyp["docs"][di][li_idx]["real"] for di in range(len(docs))])
        dm = fu < tau
        summary.append(
            {
                "layer": li,
                "n_dormant": int(dm.sum()),
                "n_used": int((~dm).sum()),
                "hist_best_dormant": np.histogram(np.log10(np.maximum(bw[dm], 1e-5)), edges)[0].tolist(),
                "hist_best_used": np.histogram(np.log10(np.maximum(bw[~dm], 1e-5)), edges)[0].tolist(),
                "hist_real": np.histogram(np.log10(np.maximum(rw, 1e-5)), edges)[0].tolist(),
                "frac_dormant_activatable": [round(float((bw[dm] > t).mean()), 4) for t in (0.01, 0.05, 0.1, 0.3, 0.5)],
                "frac_used_activatable": [round(float((bw[~dm] > t).mean()), 4) for t in (0.01, 0.05, 0.1, 0.3, 0.5)],
            }
        )
        for di in range(len(docs)):
            r = hyp["docs"][di][li_idx]
            dm_idx = np.where(r["far_use"] < tau)[0]
            top = dm_idx[np.argsort(-r["best"][dm_idx])[:6]]
            for j in top:
                examples.append(
                    {
                        "layer": li,
                        "doc": di,
                        "pos": int(r["pos"][j]),
                        "head": int(r["head"][j]),
                        "far_use": round(float(r["far_use"][j]), 5),
                        "best": round(float(r["best"][j]), 4),
                        "real": round(float(r["real"][j]), 5),
                        "act_tok": vocab[int(r["tok"][j])],
                        **_ctx(vocab, docs[di], int(r["pos"][j]), before=10, after=3),
                    }
                )
            never = dm_idx[np.argsort(r["best"][dm_idx])[:3]]
            for j in never:
                examples.append(
                    {
                        "layer": li,
                        "doc": di,
                        "pos": int(r["pos"][j]),
                        "head": int(r["head"][j]),
                        "kind": "unreachable",
                        "far_use": round(float(r["far_use"][j]), 5),
                        "best": round(float(r["best"][j]), 6),
                        "real": round(float(r["real"][j]), 6),
                        "act_tok": vocab[int(r["tok"][j])],
                        **_ctx(vocab, docs[di], int(r["pos"][j]), before=10, after=3),
                    }
                )
    out["hypothetical"] = {
        "thresholds": [0.01, 0.05, 0.1, 0.3, 0.5],
        "layers": summary,
        "examples": examples,
        "edges": edges.tolist(),
    }


def trace_token(model, per_doc, docs, vocab, final_logits, lens_lp, lens_rank, di, t, why, n_stage, L, H, D, S):
    stages, _, probs, _, loss = per_doc[di]
    ids = docs[di]
    y = int(ids[t + 1])
    rs = np.stack([np.asarray(s[t], np.float32) for s in stages])  # [n_stage, Dm]
    logits = np.asarray(final_logits(model, jnp.asarray(rs)))
    lp = (
        logits
        - np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1, keepdims=True))
        - logits.max(-1, keepdims=True)
    )
    tops = []
    for s in range(n_stage):
        o = np.argsort(-lp[s])[:5]
        tops.append([[vocab[int(i)], round(float(np.exp(lp[s, i])), 4)] for i in o])
    final_order = np.argsort(-lp[-1])
    comp = int(final_order[0] if final_order[0] != y else final_order[1])
    centered = logits - logits.mean(-1, keepdims=True)
    plane = [[round(float(centered[s, y]), 3), round(float(centered[s, comp]), 3)] for s in range(n_stage)]
    x = rs - rs.mean(0)
    _, sv, vt = np.linalg.svd(x, full_matrices=False)
    pca = (x @ vt[:2].T).round(3).tolist()
    norms = np.sqrt((rs**2).mean(-1))
    deltas = np.diff(rs, axis=0)
    cos_prev = [None] + [
        round(float(np.dot(deltas[i], rs[i]) / (np.linalg.norm(deltas[i]) * np.linalg.norm(rs[i]) + 1e-9)), 3)
        for i in range(len(deltas))
    ]
    cos_final = [round(float(np.dot(r, rs[-1]) / (np.linalg.norm(r) * np.linalg.norm(rs[-1]) + 1e-9)), 3) for r in rs]
    attn = []
    for li in range(L):
        for h in range(H):
            w = probs[li][h][t].astype(np.float32)[: t + 1]
            order = np.argsort(-w)[:12]
            nb = 64
            edges = np.linspace(0, t + 1, nb + 1).astype(int)
            prof = [round(float(w[edges[i] : max(edges[i] + 1, edges[i + 1])].sum()), 4) for i in range(nb)]
            ent = float(-(w * np.log(np.maximum(w, 1e-30))).sum())
            attn.append(
                {
                    "layer": li,
                    "head": h,
                    "entropy": round(ent, 3),
                    "self": round(float(w[t]), 4),
                    "prev": round(float(w[t - 1]), 4),
                    "sink": round(float(w[0]), 4),
                    "profile": prof,
                    "top": [
                        {"pos": int(j), "w": round(float(w[j]), 4), **_ctx(vocab, ids, int(j), 4, 1)} for j in order
                    ],
                }
            )
    return {
        "doc": di,
        "pos": int(t),
        "why": why,
        "target": vocab[y],
        "loss": round(float(loss[t]), 4),
        "context": "".join(vocab[i] for i in ids[max(0, t - 40) : t + 1]),
        "query_tok": vocab[int(ids[t])],
        "stage_logprob": [round(float(lp[s, y]), 4) for s in range(n_stage)],
        "stage_rank": [int((lp[s] > lp[s, y]).sum()) for s in range(n_stage)],
        "tops": tops,
        "competitor": vocab[comp],
        "plane": plane,
        "pca": pca,
        "pca_var": (sv[:2] ** 2 / (sv**2).sum()).round(3).tolist(),
        "rms": norms.round(3).tolist(),
        "delta_rms": [None, *np.sqrt((deltas**2).mean(-1)).round(3).tolist()],
        "cos_delta_prev": cos_prev,
        "cos_final": cos_final,
        "attn": attn,
    }


def hypothetical(
    model,
    per_doc,
    docs,
    vocab,
    cfg,
    final_logits,
    rotary_cache,
    rms_norm,
    embedding_gather,
    is_long_layer,
    segs,
    chunk,
):
    """Put every vocab token at the last position (S-1) after the real context 0..S-2; return per layer/head/key the
    max attention any candidate pays, the arg-max candidate, and the real token's attention."""
    L, H, D, S, W = cfg.num_layers, cfg.num_heads, cfg.inferred_head_dim, docs.shape[1], cfg.sliding_window
    p = S - 1
    half = D // 2
    cos, sin = rotary_cache(S, half, cfg.rope)
    cos_p, sin_p = cos[p], sin[p]
    layers = model.layers()

    def rope(x):
        r = x[..., :half]
        a, b = jnp.split(r, 2, axis=-1)
        r = jnp.concatenate([a * cos_p - b * sin_p, b * cos_p + a * sin_p], axis=-1)
        return jnp.concatenate([r.astype(x.dtype), x[..., half:]], axis=-1)

    def step(cand, kctx, vctx, same_doc):
        h = embedding_gather(model.token_embed, cand[:, None])
        h = model.embed_norm(h)
        if model.embed_gated_norm is not None:
            h = model.embed_gated_norm(h)
        ws = []
        for li, block in enumerate(layers):
            is_long = is_long_layer(li, L, cfg.global_every)
            attn = block.attn
            attn_in = block.attn_input(h)
            q, kk, v = attn._gqa_qkv(attn_in, None, is_long, None)
            if cfg.qk_norm:
                q, kk = rms_norm(q), rms_norm(kk)
            q, kk = rope(q), rope(kk)
            q = q * cfg.qk_mult
            q32 = q[:, 0].astype(jnp.float32)  # [V, H, D]
            kc = kctx[li].astype(jnp.float32)  # [p, D]
            sc = jnp.einsum("vhd,kd->vhk", q32, kc) / math.sqrt(D)
            sc = jnp.where(same_doc[None, None, :], sc, -jnp.inf)
            if not is_long:
                sc = jnp.where(jnp.arange(p)[None, None, :] >= p - (W - 1), sc, -jnp.inf)
            ss = jnp.einsum("vhd,vd->vh", q32, kk[:, 0, 0].astype(jnp.float32)) / math.sqrt(D)
            allsc = jnp.concatenate([sc, ss[..., None]], -1)
            w = jax.nn.softmax(allsc, -1)
            ws.append(w[..., :p])
            vc = vctx[li].astype(jnp.float32)
            vs = v[:, 0, 0].astype(jnp.float32)  # [V, D]
            o = jnp.einsum("vhk,kd->vhd", w[..., :p], vc) + w[..., p:] * vs[:, None, :]
            if cfg.attn_xsa:
                vv = vs[:, None, :]
                o = o - (jnp.sum(o * vv, -1, keepdims=True) / (jnp.sum(vv * vv, -1, keepdims=True) + 1e-6)) * vv
            if attn.attn_gate is not None:
                gate = 2 * jax.nn.sigmoid(jnp.einsum("vsd,dn->vsn", attn_in, attn.attn_gate).astype(jnp.float32))[:, 0]
                o = gate[..., None] * o
            h = h + jnp.einsum("vh,hd->vd", o.reshape(o.shape[0], H * D).astype(h.dtype), attn.w_o)[:, None]
            mlp_out, _ = block.mlp_branch(h, None)
            h = h + mlp_out
        return jnp.stack(ws), h[:, 0]

    step = jax.jit(step)
    results = []
    for di in range(len(docs)):
        stages, _, probs, kv, _ = per_doc[di]
        kctx = jnp.stack([kv[li][0][:p] for li in range(L)])
        vctx = jnp.stack([kv[li][1][:p] for li in range(L)])
        # Check: the real last token reproduces the full forward's final residual and attention.
        same_doc = jnp.asarray(segs[di][:p] == segs[di][p])
        w_real, h_real = step(jnp.asarray(docs[di][p : p + 1]), kctx, vctx, same_doc)
        err = float(jnp.max(jnp.abs(h_real[0] - stages[-1][p])) / jnp.max(jnp.abs(stages[-1][p])))
        aerr = float(
            np.max(np.abs(np.asarray(w_real[:, 0]) - np.stack([pr[:, p, :p].astype(np.float32) for pr in probs])))
        )
        print(f"hypothetical check doc {di}: residual rel err {err:.2e}, attention abs err {aerr:.2e}")
        assert err < 2e-2 and aerr < 5e-3
        best_w = np.zeros((L, H, p), np.float32)
        best_tok = np.zeros((L, H, p), np.int32)
        for c0 in range(0, cfg.vocab_size, chunk):
            cand = jnp.arange(c0, min(c0 + chunk, cfg.vocab_size))
            ws, _ = step(cand, kctx, vctx, same_doc)  # [L, V, H, p]
            ws = np.asarray(ws)
            cmax = ws.max(1)
            carg = ws.argmax(1) + c0
            upd = cmax > best_w
            best_w = np.where(upd, cmax, best_w)
            best_tok = np.where(upd, carg, best_tok)
        results.append((best_w, best_tok, np.asarray(w_real[:, 0])))
        print("hypothetical doc", di, "done")
    return results
