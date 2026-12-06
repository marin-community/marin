# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How cleanly does the Dolmino midtrain mix separate from the Dolma 3 pretraining mix, in text and in routing?

Three measurements, written as one JSON report:

* composition: each mix's byte share by category (from the Hugging Face file listing);
* text separability: a hashed unigram+bigram logistic regression, Dolmino vs Dolma documents (held-out accuracy and
  per-category scores);
* routing (per checkpoint, free routing, dropless): per layer, how concentrated Dolmino's expert selections are
  (share on its own top-N experts, share of tokens whose whole top-8 is inside its top-96, divergence from Dolma's
  usage) and, at the last checkpoint, the untrained cost of restricting every token to a 96-expert subset (Dolmino's
  top 96, S, a random 96).

Usage: ``python -m experiments.sexpert.routing_analysis OUT_JSON RUN:STEP[,STEP...] [RUN:STEP...]``; the last step of
the first run gets the restriction test.
"""

import collections
import dataclasses
import functools
import io
import itertools
import json
import logging
import re
import sys
import zlib

import equinox as eqx
import fsspec
import jax
import jmp
import numpy as np
import zstandard
from huggingface_hub import HfApi
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import load_checkpoint
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.tokenizers import load_tokenizer
from scipy import sparse

import experiments.grug.fast_track.model as M
from experiments.grug.fast_track import belay_s7, launch
from experiments.grug.fast_track.train import _BATCH_AXES, _to_dropless_local
from experiments.sexpert.stage_olmo3 import DOLMA3_MIX, DOLMINO_MIX, RAW_ROOT

logger = logging.getLogger(__name__)

CHECKPOINT_ROOT = "s3://marin-us-east-02a/tmp/ttl=14d/checkpoints-temp/marin-us-east-02a/marin/tmp/ttl=30d/sexpert/runs"
SEQ_LEN = 4096
ROWS_PER_BATCH = 32
TOKENS_PER_CATEGORY = 196_608
CLASSIFIER_DOCS_PER_SIDE = 10_000
CLASSIFIER_CHARS = 3_000  # leading characters of each document the classifier reads
HASH_DIM = 1 << 20
SUBSET = 96
SEED = 0
# First match wins: reasoning before math/code so "math-meta-reasoning" is reasoning.
DOLMA_CATEGORIES = (
    ("web", r"^common_crawl-"),
    ("science_pdf", r"^olmocr"),
    ("code", r"^stack_edu"),
    ("math", r"^finemath"),
    ("arxiv", r"arxiv"),
    ("wiki", r"wiki"),
)
DOLMINO_CATEGORIES = (
    ("reasoning", r"reasoning|traces"),
    ("synth_qa", r"nemotron-synth-qa|wiki_to_rcqa|reddit_to_flashcards|flan"),
    ("hq_web", r"common_crawl-high-quality"),
    ("stem_web", r"stem-heavy-crawl"),
    ("science_pdf", r"olmocr"),
    ("math", r"math|megamatt"),
    ("code", r"code|stack_edu"),
)


def category(ingredient: str, table: tuple[tuple[str, str], ...]) -> str:
    for name, pattern in table:
        if re.search(pattern, ingredient):
            return name
    return "other"


def strip_prefix(ingredient: str) -> str:
    return ingredient.split("-", 1)[1] if ingredient.startswith("ingredient") else ingredient


def composition() -> dict[str, dict[str, float]]:
    out = {}
    for side, repo, table in (("dolma", DOLMA3_MIX, DOLMA_CATEGORIES), ("dolmino", DOLMINO_MIX, DOLMINO_CATEGORIES)):
        sizes = collections.Counter()
        items = HfApi().list_repo_tree(
            repo[0], repo_type="dataset", revision=repo[1], path_in_repo="data", recursive=True
        )
        for x in items:
            if hasattr(x, "size") and x.path.endswith(".zst"):
                sizes[category(strip_prefix(x.path.split("/")[1]), table)] += x.size
        total = sum(sizes.values())
        out[side] = {k: v / total for k, v in sorted(sizes.items(), key=lambda kv: -kv[1])}
    return out


def raw_docs(side: str, per_category_chars: int) -> dict[str, list[str]]:
    """Text per category from the staged raw samples (pretrain files; Dolmino midtrain train files)."""
    fs = fsspec.filesystem("s3")
    glob = f"{RAW_ROOT}/pretrain/*/*.jsonl.zst" if side == "dolma" else f"{RAW_ROOT}/midtrain/train/*/*.jsonl.zst"
    table = DOLMA_CATEGORIES if side == "dolma" else DOLMINO_CATEGORIES
    by_cat = collections.defaultdict(list)
    for p in sorted(fs.glob(glob)):
        by_cat[category(strip_prefix(p.split("/")[-2]), table)].append(p)
    rng = np.random.default_rng(SEED)
    out = {}
    for cat, paths in by_cat.items():
        rng.shuffle(paths)
        docs, chars = [], 0
        for p in paths:
            with fs.open(p, "rb") as fh:
                reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
                for line in reader:
                    if not line.strip():
                        continue
                    text = json.loads(line)["text"]
                    docs.append(text)
                    chars += len(text)
                    if chars >= per_category_chars:
                        break
            if chars >= per_category_chars:
                break
        out[cat] = docs
        logger.info("%s/%s: %d docs from %d files", side, cat, len(docs), len(paths))
    return out


# ---------- text classifier ----------


def hashed_features(texts: list[str]) -> sparse.csr_matrix:
    rows, cols, vals = [], [], []
    for i, text in enumerate(texts):
        words = re.findall(r"\w+|[^\w\s]", text.lower()[:CLASSIFIER_CHARS])
        grams = words + [a + " " + b for a, b in itertools.pairwise(words)]
        counts = collections.Counter(zlib.crc32(g.encode()) % HASH_DIM for g in grams)
        if not counts:
            continue
        v = np.log1p(np.fromiter(counts.values(), np.float32))
        v /= np.linalg.norm(v)
        rows += [i] * len(counts)
        cols += list(counts.keys())
        vals += v.tolist()
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), HASH_DIM), dtype=np.float32)


def train_logreg(x: sparse.csr_matrix, y: np.ndarray, epochs: int = 6, lr: float = 0.5, l2: float = 1e-6) -> np.ndarray:
    w = np.zeros(HASH_DIM + 1, np.float32)
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(x.shape[0]), max(1, x.shape[0] // 256)):
            xb = x[batch]
            p = 1 / (1 + np.exp(-(xb @ w[:-1] + w[-1])))
            g = p - y[batch]
            w[:-1] -= lr * (xb.T @ g / len(batch) + l2 * w[:-1])
            w[-1] -= lr * g.mean()
    return w


def classifier(dolma: dict[str, list[str]], dolmino: dict[str, list[str]]) -> dict:
    rng = np.random.default_rng(SEED)

    def sample(side: dict[str, list[str]]) -> tuple[list[str], list[str]]:
        docs = [(c, d) for c, ds in side.items() for d in ds]
        idx = rng.permutation(len(docs))[:CLASSIFIER_DOCS_PER_SIDE]
        return [docs[i][1] for i in idx], [docs[i][0] for i in idx]

    a_txt, a_cat = sample(dolma)
    b_txt, b_cat = sample(dolmino)
    x = hashed_features(a_txt + b_txt)
    y = np.r_[np.zeros(len(a_txt)), np.ones(len(b_txt))].astype(np.float32)
    cats = np.array(a_cat + b_cat)
    test = rng.random(len(y)) < 0.2
    w = train_logreg(x[~test], y[~test])
    score = 1 / (1 + np.exp(-(x @ w[:-1] + w[-1])))
    pred = score > 0.5
    out = {"accuracy": float((pred[test] == y[test]).mean()), "n_test": int(test.sum())}
    out["per_category_mean_dolmino_score"] = {
        f"{'dolmino' if side else 'dolma'}/{c}": float(score[test & (cats == c) & (y == side)].mean())
        for side in (0, 1)
        for c in sorted(set(cats[(y == side)]))
        if (test & (cats == c) & (y == side)).any()
    }
    out["dolma_docs_scored_dolmino_like"] = float((score[test & (y == 0)] > 0.5).mean())
    return out


# ---------- routing ----------


def model_config(num_experts: int, expert_keep: tuple[int, ...] = ()) -> M.GrugModelConfig:
    rung = launch._h100_ladder_rung("d512")
    model = launch._h100_ladder_model(rung)
    hidden = model.hidden_dim
    width = 3 * hidden // 4
    settings = (
        *belay_s7.MODEL_SETTINGS,
        f"intermediate_dim={width}",
        f"shared_expert_intermediate_dim={width}",
        f"mla_num_heads={hidden // 128}",
        f"num_experts={num_experts}",
    )
    cfg = launch._apply_settings(model, launch._parse_settings(settings))
    return dataclasses.replace(cfg, expert_keep=expert_keep)


def restore(cfg: M.GrugModelConfig, mesh, path: str) -> M.Transformer:
    with jax.set_mesh(mesh):
        template = eqx.filter_jit(lambda key: M.Transformer.init(cfg, key=key))(jax.random.key(0))
        params = load_checkpoint({"params": template}, path, mesh=mesh)["params"]
        return _to_dropless_local(jmp.get_policy(launch.MP_POLICY).cast_to_compute(params))


@dataclasses.dataclass
class Packed:
    tokens: np.ndarray
    segments: np.ndarray
    weight: np.ndarray
    cat: np.ndarray  # category index per position (-1 padding)


def pack(docs: dict[str, list[np.ndarray]]) -> tuple[Packed, list[str]]:
    names = list(docs)
    rows = []
    for ci, name in enumerate(names):
        cur, used = [], 0
        for ids in docs[name]:
            if used + len(ids) > SEQ_LEN:
                rows.append(cur)
                cur, used = [], 0
            cur.append((ci, ids))
            used += len(ids)
        if cur:
            rows.append(cur)
    n = -(-len(rows) // ROWS_PER_BATCH) * ROWS_PER_BATCH
    tok = np.zeros((n, SEQ_LEN), np.int32)
    seg = np.zeros((n, SEQ_LEN), np.int32)
    wt = np.zeros((n, SEQ_LEN), np.float32)
    cat = np.full((n, SEQ_LEN), -1, np.int32)
    for r, row in enumerate(rows):
        at = 0
        for s, (ci, ids) in enumerate(row, start=1):
            k = len(ids)
            tok[r, at : at + k] = ids
            seg[r, at : at + k] = s
            wt[r, at : at + k - 1] = 1.0
            cat[r, at : at + k] = ci
            at += k
    return Packed(tok, seg, wt, cat), names


CAPTURE: list = []
CURRENT = {"layer": None}
_orig_layer, _orig_bank = M._attn_res_layer, M._run_expert_bank


def _marked_layer(diff_args, mask, token_ids, use_long, layer_index, eps):
    CURRENT["layer"] = layer_index
    try:
        return _orig_layer(diff_args, mask, token_ids, use_long, layer_index, eps)
    finally:
        CURRENT["layer"] = None


def _bank(em, cfg, routed_input, selected, combine_weights):
    layer = CURRENT["layer"]
    if CAPTURE_ON["on"] and layer is not None:
        jax.debug.callback(functools.partial(lambda lyr, s: CAPTURE.append((lyr, np.asarray(s))), layer), selected)
    return _orig_bank(em, cfg, routed_input, selected, combine_weights)


CAPTURE_ON = {"on": False}
M._attn_res_layer, M._run_expert_bank = _marked_layer, _bank


def run_model(model: M.Transformer, mesh, packed: Packed, capture: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-position loss and, with ``capture``, selections ``[rows, S, L, K]``."""
    sharding = NamedSharding(mesh, P(_BATCH_AXES, None))

    @eqx.filter_jit
    def per_position(m, tokens, segments, weight):
        mask = AttentionMask.causal().with_segment_ids(segments)
        return m.next_token_loss(tokens, weight, mask=mask, reduction="none", logsumexp_weight=None) * weight

    loss = np.zeros(packed.tokens.shape, np.float64)
    sel = None
    num_layers = model.config.num_layers
    with jax.set_mesh(mesh):
        CAPTURE_ON["on"] = capture
        for start in range(0, len(packed.tokens), ROWS_PER_BATCH):
            rows = slice(start, start + ROWS_PER_BATCH)
            CAPTURE.clear()
            put = [
                jax.device_put(a, sharding) for a in (packed.tokens[rows], packed.segments[rows], packed.weight[rows])
            ]
            loss[rows] = np.asarray(per_position(model, *put), np.float64)
            jax.effects_barrier()
            if capture:
                if sel is None:
                    k = CAPTURE[0][1].shape[-1]
                    sel = np.zeros((*packed.tokens.shape, num_layers, k), np.int16)
                for layer, s in CAPTURE:
                    sel[rows, :, layer] = s.reshape(ROWS_PER_BATCH, SEQ_LEN, -1)
        CAPTURE_ON["on"] = False
    return loss, sel


def routing_stats(sel: np.ndarray, packed: Packed, names: list[str], num_experts: int, weights: dict) -> dict:
    """Per layer: Dolmino (mix-weighted over its categories) vs Dolma usage concentration and divergence."""
    num_layers = sel.shape[2]
    cats = packed.cat
    usage = {}  # name -> [L, E] selection shares
    for ci, name in enumerate(names):
        s = sel[cats == ci]  # [n, L, K]
        usage[name] = np.stack([np.bincount(s[:, l].ravel(), minlength=num_experts) for l in range(num_layers)]).astype(
            np.float64
        )
        usage[name] /= usage[name].sum(-1, keepdims=True)

    def pooled(side: str) -> np.ndarray:
        ws = {n: w for n, w in weights[side].items() if f"{side}/{n}" in usage}
        tot = sum(ws.values())
        return sum(usage[f"{side}/{n}"] * w / tot for n, w in ws.items())

    mid, pre = pooled("dolmino"), pooled("dolma")
    out = {"layers": []}
    mid_rows = np.isin(cats, [i for i, n in enumerate(names) if n.startswith("dolmino/")])
    for l in range(num_layers):
        order = np.argsort(-mid[l])
        top = {n: float(mid[l][order[:n]].sum()) for n in (48, 96, 192)}
        pre_on_mid_top96 = float(pre[l][order[:SUBSET]].sum())
        in_top = np.isin(sel[mid_rows][:, l], order[:SUBSET]).sum(-1)  # [n] how many of 8 in Dolmino's top-96
        m = 0.5 * (mid[l] + pre[l])
        js = 0.5 * np.sum(mid[l] * np.log((mid[l] + 1e-12) / (m + 1e-12))) + 0.5 * np.sum(
            pre[l] * np.log((pre[l] + 1e-12) / (m + 1e-12))
        )
        lift = mid[l] / np.maximum(pre[l], 1e-9)
        out["layers"].append(
            {
                "dolmino_share_on_own_top": top,
                "dolma_share_on_dolmino_top96": pre_on_mid_top96,
                "dolmino_tokens_all8_in_top96": float((in_top == sel.shape[-1]).mean()),
                "dolmino_mean_in_top96": float(in_top.mean()),
                "js_divergence": float(js),
                "experts_lift_over_2x": int((lift > 2).sum()),
                "per_category_js_vs_dolma": {
                    n: float(
                        0.5
                        * np.sum(usage[n][l] * np.log((usage[n][l] + 1e-12) / (0.5 * (usage[n][l] + pre[l]) + 1e-12)))
                        + 0.5 * np.sum(pre[l] * np.log((pre[l] + 1e-12) / (0.5 * (usage[n][l] + pre[l]) + 1e-12)))
                    )
                    for n in usage
                },
            }
        )
    out["top96_by_layer"] = [np.argsort(-mid[l])[:SUBSET].tolist() for l in range(num_layers)]
    return out


def category_losses(loss: np.ndarray, packed: Packed, names: list[str]) -> dict[str, float]:
    return {n: float(loss[(packed.cat == i) & (packed.weight > 0)].mean()) for i, n in enumerate(names)}


def main(out_path: str, specs: list[str]) -> None:
    logging.basicConfig(level=logging.INFO)
    report = {"composition": composition()}
    logger.info("composition: %s", report["composition"])
    dolma_text = raw_docs("dolma", 4 * TOKENS_PER_CATEGORY * 4)
    dolmino_text = raw_docs("dolmino", 4 * TOKENS_PER_CATEGORY * 4)
    report["classifier"] = classifier(dolma_text, dolmino_text)
    logger.info("classifier: %s", report["classifier"])

    tok = load_tokenizer(launch.V16384_TOKENIZER)
    docs = {}
    for side, text in (("dolma", dolma_text), ("dolmino", dolmino_text)):
        for cat, texts in text.items():
            ids, total = [], 0
            for t in texts:
                x = np.asarray(tok.encode(t, add_special_tokens=True), np.int32)[:SEQ_LEN]
                if len(x) < 2:
                    continue
                ids.append(x)
                total += len(x)
                if total >= TOKENS_PER_CATEGORY:
                    break
            docs[f"{side}/{cat}"] = ids
    first = next(iter(docs.values()))[0][:3].tolist()
    logger.info("first tokens of a document: %s", first)
    packed, names = pack(docs)
    logger.info("packed %d rows over %d categories", len(packed.tokens), len(names))
    mesh = compact_grug_mesh(expert_axis_size=1)

    report["checkpoints"] = {}
    restriction_done = False
    for spec in specs:
        run, steps = spec.split(":")
        for step in steps.split(","):
            path = f"{CHECKPOINT_ROOT}/{run}/checkpoints/step-{step}"
            experts = 96 if "e96" in run else 384
            model = restore(model_config(experts), mesh, path)
            loss, sel = run_model(model, mesh, packed, capture=experts == 384)
            entry = {"loss": category_losses(loss, packed, names)}
            if sel is not None:
                entry["routing"] = routing_stats(sel, packed, names, experts, report["composition"])
                logger.info(
                    "%s step %s: dolmino share on own top96 per layer %s; all-8-in-top96 %s",
                    run,
                    step,
                    [round(x["dolmino_share_on_own_top"][96], 3) for x in entry["routing"]["layers"]],
                    [round(x["dolmino_tokens_all8_in_top96"], 3) for x in entry["routing"]["layers"]],
                )
            if sel is not None and not restriction_done:
                top96 = entry["routing"]["top96_by_layer"]
                rng = np.random.default_rng(SEED)
                subsets = {
                    "dolmino_top96": [e for layer in top96 for e in sorted(layer)],
                    "s_stride4": [e for _ in range(6) for e in range(0, 384, 4)],
                    "random96": [e for _ in range(6) for e in sorted(rng.choice(384, SUBSET, replace=False).tolist())],
                }
                entry["restricted_loss"] = {}
                for name, keep in subsets.items():
                    m2 = restore(model_config(384, tuple(keep)), mesh, path)
                    l2, _ = run_model(m2, mesh, packed, capture=False)
                    entry["restricted_loss"][name] = category_losses(l2, packed, names)
                    logger.info("restricted to %s: %s", name, entry["restricted_loss"][name])
                restriction_done = True
            report["checkpoints"][f"{run}@{step}"] = entry
            with fsspec.open(out_path, "w") as fh:
                json.dump(report, fh)
    logger.info("wrote %s", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
