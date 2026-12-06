# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""X0292 study: how much each token, document and data category gains from a d1024 MoE's full top-8 routed experts.

The run trained with ``random_active_experts``: each token used 0, 4 or 8 of its top-8 routed experts. This script
restores its checkpoints and scores the Paloma and uncheatable validation documents (packed into rows with segment ids,
a capped prefix of each set) under forced per-token expert counts (``Transformer.__call__``'s ``active_k``):

1. every eval mode on the final checkpoint: all 0, 4 or 8 active; random 0/4/8, 0/4, 4/8 and 0/8; and 0/8
   alternating by position in the document;
2. 100 tokens sampled across the frequency range (BOS among them), each set to 0 experts wherever it occurs while
   every other token keeps 8, and the change in loss against all 8; then more tokens of the token class with the
   largest per-occurrence change;
3. per-document and per-category gaps (0 vs 8, 4 vs 8) from step 1, with the documents that gain most and least;
4. steps 1 and 2 again on the earlier checkpoints (25, 50 and 75% of training), to see when the sensitivity emerges.

On CPU (the code-change gate) it runs the same analysis on the tiny probe model with synthetic documents.
"""

import dataclasses
import logging
import time
from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import jax
import jmp
import matplotlib.pyplot as plt
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import load_checkpoint
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer

from experiments.belay.model_probe import SEQ as TINY_SEQ
from experiments.belay.model_probe import tiny_config, tiny_mesh
from experiments.belay.study_checkpoint import Checkpoints
from experiments.grug.fast_track import belay_s7, launch
from experiments.grug.fast_track.model import GrugModelConfig, Transformer
from experiments.grug.fast_track.train import _BATCH_AXES, _to_dropless_local

logger = logging.getLogger(__name__)

BOS = 0
SEED = 0
# Validation sets the run evaluated on, by cache name, with a coarse content category. Paloma and uncheatable hold no
# math or reasoning set; arXiv and S2ORC are the closest (science).
PALOMA_VERSION = "2026.09.17"
UNCHEATABLE_VERSION = "2026.06.28"
PALOMA_SETS = {
    "4chan": "social",
    "c4_100_domains": "web",
    "c4_en": "web",
    "dolma-v1_5": "web",
    "dolma_100_programing_languages": "code",
    "dolma_100_subreddits": "social",
    "falcon-refinedweb": "web",
    "gab": "social",
    "m2d2_s2orc_unsplit": "science",
    "m2d2_wikipedia_unsplit": "encyclopedic",
    "manosphere_meta_sep": "social",
    "mc4": "web",
    "ptb": "news",
    "redpajama": "web",
    "twitterAAE_HELM_fixed": "social",
    "wikitext_103": "encyclopedic",
}
UNCHEATABLE_SETS = {
    "wikipedia_english": "encyclopedic",
    "github_python": "code",
    "github_cpp": "code",
    "bbc_news": "news",
    "arxiv_physics": "science",
    "arxiv_computer_science": "science",
    "ao3_english": "fiction",
}
TOKENIZER = launch.V16384_TOKENIZER
MIN_OUTLIER_TOKENS = 64
NUM_OUTLIERS = 12
# Below this many occurrences in the token subset a token's per-occurrence change is too noisy to rank.
MIN_TOKEN_COUNT = 4


@dataclasses.dataclass(frozen=True)
class Setup:
    """Where and how much to evaluate: the d1024 run on GPU, or the tiny probe model on CPU (the gate)."""

    config: GrugModelConfig
    mesh: jax.sharding.Mesh
    seq_len: int
    rows_per_batch: int
    tokens_per_set: int
    token_rows: int  # rows of the token-sensitivity subset
    num_tokens: int  # sampled tokens, BOS included
    num_followup: int
    dropless: bool
    synthetic: bool


def gpu_setup() -> Setup:
    rung = launch._h100_ladder_rung("d1024")
    model = launch._h100_ladder_model(rung)
    hidden = model.hidden_dim
    width = 3 * hidden // 4
    settings = (
        *belay_s7.MODEL_SETTINGS,
        f"intermediate_dim={width}",
        f"shared_expert_intermediate_dim={width}",
        f"mla_num_heads={hidden // 128}",
        "random_active_experts=true",
    )
    config = launch._apply_settings(model, launch._parse_settings(settings))
    return Setup(
        config=config,
        mesh=compact_grug_mesh(expert_axis_size=1),
        seq_len=config.max_seq_len,
        rows_per_batch=32,
        tokens_per_set=262_144,
        token_rows=128,
        num_tokens=100,
        num_followup=40,
        dropless=True,
        synthetic=False,
    )


def cpu_setup() -> Setup:
    config = dataclasses.replace(tiny_config(), random_active_experts=True)
    return Setup(
        config=config,
        mesh=tiny_mesh(),
        seq_len=TINY_SEQ,
        rows_per_batch=2,
        tokens_per_set=3 * TINY_SEQ,
        token_rows=4,
        num_tokens=6,
        num_followup=3,
        dropless=False,
        synthetic=True,
    )


# ---------- data ----------


@dataclasses.dataclass
class Packed:
    """Validation documents packed into rows: tokens, segment ids (0: padding), loss weights (1 where the next token
    is in the same document), each position's document (-1: padding) and position within it."""

    tokens: np.ndarray
    segments: np.ndarray
    weight: np.ndarray
    doc: np.ndarray
    doc_pos: np.ndarray
    doc_set: np.ndarray  # each document's set index
    doc_len: np.ndarray
    sets: list[str]
    categories: list[str]


def read_documents(path: str, max_tokens: int, seq_len: int) -> list[np.ndarray]:
    cache = TreeCache.load(path, exemplar={"input_ids": np.zeros(0, np.int32)})
    docs: list[np.ndarray] = []
    total = 0
    start = 0
    while total < max_tokens and start < len(cache):
        stop = min(start + 256, len(cache))
        for row in cache.get_batch_sync(list(range(start, stop))):
            ids = np.asarray(row["input_ids"], np.int32)[:seq_len]
            if len(ids) < 2:
                continue
            docs.append(ids)
            total += len(ids)
            if total >= max_tokens:
                break
        start = stop
    return docs


def synthetic_documents(setup: Setup) -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng(SEED)
    out = {}
    for name in ("c4_en", "github_python", "arxiv_physics"):
        docs = []
        for _ in range(5):
            n = int(rng.integers(8, setup.seq_len // 2))
            docs.append(np.concatenate([[BOS], rng.integers(2, setup.config.vocab_size, n)]).astype(np.int32))
        out[name] = docs
    return out


def eval_documents(setup: Setup, bucket_prefix: str) -> dict[str, list[np.ndarray]]:
    if setup.synthetic:
        return synthetic_documents(setup)
    out = {}
    for name in PALOMA_SETS:
        path = f"{bucket_prefix}/paloma/{name}-hero-bpe-v16384/{PALOMA_VERSION}/validation"
        out[name] = read_documents(path, setup.tokens_per_set, setup.seq_len)
    for name in UNCHEATABLE_SETS:
        path = f"{bucket_prefix}/uncheatable_eval/{name}-hero-bpe-v16384/{UNCHEATABLE_VERSION}/validation"
        out[name] = read_documents(path, setup.tokens_per_set, setup.seq_len)
    return out


def pack(documents: dict[str, list[np.ndarray]], seq_len: int, rows_per_batch: int) -> Packed:
    """Greedy packing in document order; a document that does not fit the row's remainder starts a new row."""
    rows: list[list[tuple[int, np.ndarray]]] = []
    doc_set, doc_len = [], []
    sets = list(documents)
    for set_index, name in enumerate(sets):
        current: list[tuple[int, np.ndarray]] = []
        used = 0
        for ids in documents[name]:
            if used + len(ids) > seq_len:
                rows.append(current)
                current, used = [], 0
            current.append((len(doc_len), ids))
            doc_set.append(set_index)
            doc_len.append(len(ids))
            used += len(ids)
        if current:
            rows.append(current)
    num_rows = -(-len(rows) // rows_per_batch) * rows_per_batch
    tokens = np.zeros((num_rows, seq_len), np.int32)
    segments = np.zeros((num_rows, seq_len), np.int32)
    weight = np.zeros((num_rows, seq_len), np.float32)
    doc = np.full((num_rows, seq_len), -1, np.int32)
    doc_pos = np.zeros((num_rows, seq_len), np.int32)
    for r, row in enumerate(rows):
        at = 0
        for segment, (doc_index, ids) in enumerate(row, start=1):
            n = len(ids)
            tokens[r, at : at + n] = ids
            segments[r, at : at + n] = segment
            weight[r, at : at + n - 1] = 1.0
            doc[r, at : at + n] = doc_index
            doc_pos[r, at : at + n] = np.arange(n)
            at += n
    categories = [{**PALOMA_SETS, **UNCHEATABLE_SETS}.get(name, "web") for name in sets]
    return Packed(tokens, segments, weight, doc, doc_pos, np.asarray(doc_set), np.asarray(doc_len), sets, categories)


def subset(packed: Packed, num_rows: int, rows_per_batch: int) -> Packed:
    """Rows spread evenly over the packed sets (every set contributes), a whole number of batches."""
    num_rows = max(rows_per_batch, min(num_rows, len(packed.tokens)) // rows_per_batch * rows_per_batch)
    index = np.linspace(0, len(packed.tokens) - 1, num_rows).astype(int)
    return dataclasses.replace(
        packed,
        tokens=packed.tokens[index],
        segments=packed.segments[index],
        weight=packed.weight[index],
        doc=packed.doc[index],
        doc_pos=packed.doc_pos[index],
    )


# ---------- eval modes ----------


def mode_counts(packed: Packed, k: int) -> dict[str, np.ndarray]:
    """Each step-1 mode's per-token active expert count, ``[rows, seq]`` float32."""
    rng = np.random.default_rng(SEED)
    shape = packed.tokens.shape
    half = k // 2

    def draw(values: list[int]) -> np.ndarray:
        return np.asarray(values, np.float32)[rng.integers(0, len(values), shape)]

    return {
        f"all {k}": np.full(shape, k, np.float32),
        f"all {half}": np.full(shape, half, np.float32),
        "all 0": np.zeros(shape, np.float32),
        f"random 0/{half}/{k}": draw([0, half, k]),
        f"random 0/{half}": draw([0, half]),
        f"random {half}/{k}": draw([half, k]),
        f"random 0/{k}": draw([0, k]),
        f"alternate 0/{k} by position": np.where(packed.doc_pos % 2 == 0, 0, k).astype(np.float32),
    }


LossFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def make_loss_fn(model: Transformer, setup: Setup) -> LossFn:
    sharding = NamedSharding(setup.mesh, P(_BATCH_AXES, None))

    @eqx.filter_jit
    def per_position(m, tokens, segments, weight, active_k):
        mask = AttentionMask.causal().with_segment_ids(segments)
        loss = m.next_token_loss(tokens, weight, mask=mask, reduction="none", logsumexp_weight=None, active_k=active_k)
        return loss * weight

    def run(tokens, segments, weight, active_k):
        put = [jax.device_put(a, sharding) for a in (tokens, segments, weight, active_k)]
        return np.asarray(per_position(model, *put), np.float64)

    return run


def score(loss_fn: LossFn, packed: Packed, active_k: np.ndarray, rows_per_batch: int) -> np.ndarray:
    """Per-position loss (0 where the weight is 0) over every row."""
    out = np.zeros(packed.tokens.shape, np.float64)
    for start in range(0, len(packed.tokens), rows_per_batch):
        rows = slice(start, start + rows_per_batch)
        out[rows] = loss_fn(packed.tokens[rows], packed.segments[rows], packed.weight[rows], active_k[rows])
    return out


@dataclasses.dataclass
class ModeResult:
    doc_sum: np.ndarray
    doc_count: np.ndarray

    def set_means(self, packed: Packed) -> np.ndarray:
        sums = np.bincount(packed.doc_set, weights=self.doc_sum, minlength=len(packed.sets))
        counts = np.bincount(packed.doc_set, weights=self.doc_count, minlength=len(packed.sets))
        return sums / np.maximum(counts, 1)


def doc_totals(packed: Packed, loss: np.ndarray) -> ModeResult:
    real = packed.weight > 0
    n = len(packed.doc_len)
    return ModeResult(
        np.bincount(packed.doc[real], weights=loss[real], minlength=n),
        np.bincount(packed.doc[real], minlength=n).astype(np.float64),
    )


def macro(packed: Packed, result: ModeResult, names: dict[str, str]) -> float:
    means = result.set_means(packed)
    picked = [means[i] for i, name in enumerate(packed.sets) if name in names]
    return float(np.mean(picked)) if picked else float(np.mean(means))


# ---------- token sensitivity ----------


def token_class(text: str) -> str:
    stripped = text.strip()
    if text.startswith("<|") and text.endswith("|>"):
        return "special"
    if "\ufffd" in text:
        return "partial byte"
    if not stripped:
        return "whitespace"
    if stripped.isdigit():
        return "digits"
    if all(not c.isalnum() for c in stripped):
        return "punctuation"
    if stripped.isalpha():
        return "word start" if text[0] in " \n\t" else "word piece"
    return "mixed"


def sample_tokens(counts: np.ndarray, num: int, exclude: set[int], rng: np.random.Generator) -> list[int]:
    """``num`` tokens stratified over log frequency among those seen at least MIN_TOKEN_COUNT times."""
    candidates = np.array([t for t in np.flatnonzero(counts >= MIN_TOKEN_COUNT) if int(t) not in exclude])
    if len(candidates) == 0 or num <= 0:
        return []
    order = candidates[np.argsort(counts[candidates])]
    bins = np.array_split(order, min(num, len(order)))
    per_bin = -(-num // len(bins))
    picked: list[int] = []
    for b in bins:
        picked.extend(int(t) for t in rng.choice(b, size=min(per_bin, len(b)), replace=False))
    return picked[:num]


@dataclasses.dataclass
class TokenEffect:
    token: int
    text: str
    kind: str
    count: int
    per_million: float
    delta_mean: float  # change of the mean loss over every scored position
    delta_per_occurrence: float  # total loss change / occurrences
    own_per_occurrence: float  # the change at the token's own positions (its next-token prediction)


def token_effects(
    loss_fn: LossFn, packed: Packed, base: np.ndarray, tokens: list[int], k: int, rows_per_batch: int, tokenizer
) -> list[TokenEffect]:
    real = packed.doc >= 0
    counts = np.bincount(packed.tokens[real], minlength=1)
    total_weight = float(packed.weight.sum())
    effects = []
    for t in tokens:
        here = packed.tokens == t
        loss = score(loss_fn, packed, np.where(here, 0.0, float(k)).astype(np.float32), rows_per_batch)
        delta = loss - base
        n = int(counts[t]) if t < len(counts) else 0
        text = tokenizer.decode([t])
        effects.append(
            TokenEffect(
                token=t,
                text=text,
                kind=token_class(text),
                count=n,
                per_million=1e6 * n / max(int(real.sum()), 1),
                delta_mean=float(delta.sum() / total_weight),
                delta_per_occurrence=float(delta.sum() / max(n, 1)),
                own_per_occurrence=float(delta[here].sum() / max(n, 1)),
            )
        )
    return effects


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def class_means(effects: list[TokenEffect]) -> dict[str, tuple[int, float]]:
    out: dict[str, list[float]] = {}
    for e in effects:
        out.setdefault(e.kind, []).append(e.delta_per_occurrence)
    return {kind: (len(v), float(np.mean(v))) for kind, v in sorted(out.items())}


# ---------- model ----------


def restore(setup: Setup, path: str) -> Transformer:
    """The run's parameters at ``path``, cast to the training compute dtype, with the dropless local MoE on GPU."""
    with jax.set_mesh(setup.mesh):
        template = eqx.filter_jit(lambda key: Transformer.init(setup.config, key=key))(jax.random.key(0))
        params = load_checkpoint({"params": template}, path, mesh=setup.mesh)["params"]
        model = jmp.get_policy(launch.MP_POLICY).cast_to_compute(params)
        if setup.dropless:
            model = _to_dropless_local(model)
    return model


# ---------- report ----------


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:+.{digits}f}" if np.isfinite(x) else "n/a"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(cell.replace("|", "\\|") for cell in r) + " |" for r in rows),
    ]


def plot_tokens(effects: list[TokenEffect], followup: list[TokenEffect], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for group, color, label in ((effects, "tab:blue", "sampled"), (followup, "tab:orange", "follow-up")):
        if not group:
            continue
        x = [max(e.per_million, 1e-3) for e in group]
        axes[0].scatter(x, [e.delta_per_occurrence for e in group], s=14, c=color, label=label)
        axes[1].scatter(x, [1e3 * e.delta_mean for e in group], s=14, c=color, label=label)
    for e in effects:
        if e.token == BOS:
            axes[0].annotate("BOS", (max(e.per_million, 1e-3), e.delta_per_occurrence))
            axes[1].annotate("BOS", (max(e.per_million, 1e-3), 1e3 * e.delta_mean))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("token frequency (per million eval tokens)")
        ax.axhline(0, color="grey", lw=0.5)
        ax.legend()
    axes[0].set_ylabel("loss change per occurrence (nats)")
    axes[1].set_ylabel("mean loss change (millinats/token)")
    axes[0].set_title("token at 0 experts, every other token at all")
    axes[1].set_title("effect on the whole eval subset")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_docs(packed: Packed, gap0: np.ndarray, loss8: np.ndarray, keep: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    doc_cat = np.array([packed.categories[s] for s in packed.doc_set])
    cats = sorted(c for c in set(packed.categories) if (keep & (doc_cat == c)).any())
    for c in cats:
        sel = keep & (doc_cat == c)
        axes[0].scatter(loss8[sel], gap0[sel], s=5, alpha=0.5, label=c)
    axes[0].set_xlabel("document loss, all active (nats/token)")
    axes[0].set_ylabel("loss(0 active) - loss(all active)")
    axes[0].legend(markerscale=3, fontsize=8)
    data = [gap0[keep & (doc_cat == c)] for c in cats]
    axes[1].boxplot(data, showfliers=False)
    axes[1].set_xticks(range(1, len(cats) + 1), cats, rotation=30)
    axes[1].set_ylabel("loss(0 active) - loss(all active)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_emergence(steps: list[int], gaps: dict[str, list[float]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in gaps.items():
        ax.plot(steps, values, marker="o", label=label)
    ax.set_xlabel("training step")
    ax.set_ylabel("Paloma macro loss minus all active")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------- analysis ----------


def bucket_prefix(path: str) -> str:
    """``s3://<bucket>/marin``: the region's Marin prefix, from a checkpoint path in the same bucket."""
    scheme, _, rest = path.partition("://")
    return f"{scheme}://{rest.split('/', 1)[0]}/marin"


def analyze(checkpoints: Checkpoints, history: list[dict], out_dir: Path) -> None:
    started = time.time()
    setup = gpu_setup() if jax.default_backend() == "gpu" else cpu_setup()
    k = setup.config.num_experts_per_token
    steps = sorted(checkpoints)
    final = steps[-1]
    tokenizer = load_tokenizer(TOKENIZER)
    documents = eval_documents(setup, bucket_prefix(checkpoints.path(final)))
    packed = pack(documents, setup.seq_len, setup.rows_per_batch)
    token_subset = subset(packed, setup.token_rows, setup.rows_per_batch)
    modes = mode_counts(packed, k)
    logger.info("packed %d documents into %d rows", len(packed.doc_len), len(packed.tokens))
    real = token_subset.doc >= 0
    counts = np.bincount(token_subset.tokens[real], minlength=setup.config.vocab_size)
    rng = np.random.default_rng(SEED)
    sampled = [BOS, *sample_tokens(counts, setup.num_tokens - 1, {BOS}, rng)]

    per_step: dict[int, dict[str, ModeResult]] = {}
    effects_by_step: dict[int, list[TokenEffect]] = {}
    followup: list[TokenEffect] = []
    theme = ""
    for step in [final, *[s for s in steps if s != final]]:
        model = restore(setup, checkpoints.path(step))
        loss_fn = make_loss_fn(model, setup)
        with jax.set_mesh(setup.mesh):
            per_step[step] = {
                name: doc_totals(packed, score(loss_fn, packed, counts, setup.rows_per_batch))
                for name, counts in modes.items()
            }
            full = np.full(token_subset.tokens.shape, k, np.float32)
            base = score(loss_fn, token_subset, full, setup.rows_per_batch)
            effects_by_step[step] = token_effects(
                loss_fn, token_subset, base, sampled, k, setup.rows_per_batch, tokenizer
            )
            ranked = class_means([e for e in effects_by_step[step] if e.token != BOS])
            if step == final and ranked:
                eligible = {c: v for c, v in ranked.items() if v[0] >= 2 and c != "special"} or ranked
                theme = max(eligible, key=lambda c: eligible[c][1])
                pool = np.zeros_like(counts)
                for t in np.flatnonzero(counts >= MIN_TOKEN_COUNT):
                    if token_class(tokenizer.decode([int(t)])) == theme:
                        pool[t] = counts[t]
                extra = sample_tokens(pool, setup.num_followup, set(sampled), rng)
                followup = token_effects(loss_fn, token_subset, base, extra, k, setup.rows_per_batch, tokenizer)
        del model, loss_fn
        logger.info("step %d done after %.0f s", step, time.time() - started)

    lines = write_report(
        packed, len(token_subset.tokens), per_step, effects_by_step, followup, theme, steps, k, history, out_dir
    )
    lines.append(f"\nAnalysis wall time: {(time.time() - started) / 60:.1f} min.")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def write_report(
    packed: Packed,
    token_rows: int,
    per_step: dict[int, dict[str, ModeResult]],
    effects_by_step: dict[int, list[TokenEffect]],
    followup: list[TokenEffect],
    theme: str,
    steps: list[int],
    k: int,
    history: list[dict],
    out_dir: Path,
) -> list[str]:
    final = steps[-1]
    half = k // 2
    all_k, all_half = f"all {k}", f"all {half}"
    results = per_step[final]
    num_tokens = int(results[all_k].doc_count.sum())
    lines = [
        "# X0292: which tokens, documents and categories gain from the full top-8 experts",
        "",
        f"Run trained with each token using 0, {half} or {k} of its top-{k} routed experts (`random_active_experts`). "
        f"Checkpoints analyzed: steps {', '.join(map(str, steps))} (final {final}). Eval data: the first "
        f"{len(packed.doc_len)} documents of the run's {len(packed.sets)} validation sets ({num_tokens:,} scored "
        "tokens, a capped prefix of each set, documents truncated to the sequence length), packed with segment ids. "
        "Every number is a mean next-token loss in nats; the MoE runs dropless.",
        "",
    ]
    logged = [row for row in history if "eval/paloma/macro_loss" in row]
    if logged:
        lines.append(
            f"The run's own final eval (random 0/{half}/{k} draw, full sets): Paloma macro "
            f"{logged[-1]['eval/paloma/macro_loss']:.4f} at step {logged[-1].get('_step')}."
        )
        lines.append("")

    # 1. modes
    lines += ["## 1. Eval modes on the final checkpoint", ""]
    base_set = results[all_k].set_means(packed)
    header = ["mode", "Paloma macro", f"vs {all_k}", "uncheatable macro", f"vs {all_k}"]
    rows = []
    for name, result in results.items():
        p, u = macro(packed, result, PALOMA_SETS), macro(packed, result, UNCHEATABLE_SETS)
        p0, u0 = macro(packed, results[all_k], PALOMA_SETS), macro(packed, results[all_k], UNCHEATABLE_SETS)
        rows.append([name, f"{p:.4f}", fmt(p - p0), f"{u:.4f}", fmt(u - u0)])
    lines += table(header, rows)
    lines += ["", f"Per set (loss with {k} active; gaps to it):", ""]
    zero_set, half_set = results["all 0"].set_means(packed), results[all_half].set_means(packed)
    rand_set = results[f"random 0/{half}/{k}"].set_means(packed)
    rows = [
        [
            name,
            packed.categories[i],
            f"{base_set[i]:.4f}",
            fmt(zero_set[i] - base_set[i]),
            fmt(half_set[i] - base_set[i]),
            fmt(rand_set[i] - base_set[i]),
        ]
        for i, name in enumerate(packed.sets)
    ]
    lines += table(["set", "category", all_k, f"0 - {k}", f"{half} - {k}", f"rand 0/{half}/{k} - {k}"], rows)

    # 2. tokens
    effects = effects_by_step[final]
    lines += [
        "",
        "## 2. Token sensitivity (final checkpoint)",
        "",
        f"{len(effects)} tokens sampled over log frequency in a {token_rows}-row eval subset spread over every set "
        f"(BOS included); each run sets that token to 0 experts wherever it occurs, every other token keeps {k}. "
        "Per occurrence: the total loss change over the subset divided by the token's occurrences; own: the part "
        "at the token's own position (its next-token prediction); the rest lands on later tokens.",
        "",
        "![token sensitivity](tokens.png)",
        "",
    ]
    plot_tokens(effects, followup, out_dir / "tokens.png")
    eff = np.array([e.delta_per_occurrence for e in effects])
    freq = np.array([e.per_million for e in effects])
    lines.append(f"Spearman(frequency, per-occurrence change) = {spearman(freq, eff):.2f} over {len(effects)} tokens.")
    lines += ["", "By token class (mean per-occurrence change):", ""]
    lines += table(
        ["class", "tokens", "per occurrence"],
        [[c, str(n), fmt(v)] for c, (n, v) in class_means(effects).items()],
    )
    ordered = sorted(effects, key=lambda e: -e.delta_per_occurrence)
    lines += ["", "Every sampled token, largest per-occurrence change first:", ""]
    lines += table(
        ["token", "text", "class", "per million", "per occurrence", "own", "mean loss change"],
        [
            [
                str(e.token),
                f"`{e.text!r}`",
                e.kind,
                f"{e.per_million:.1f}",
                fmt(e.delta_per_occurrence),
                fmt(e.own_per_occurrence),
                fmt(e.delta_mean, 5),
            ]
            for e in ordered
        ],
    )
    if followup:
        lines += [
            "",
            f"Follow-up: the class with the largest mean per-occurrence change was **{theme}**; "
            f"{len(followup)} more {theme} tokens:",
            "",
        ]
        lines += table(
            ["class", "tokens", "per occurrence"],
            [[c, str(n), fmt(v)] for c, (n, v) in class_means(followup).items()],
        )
        followup_corr = spearman(
            np.array([e.per_million for e in followup]), np.array([e.delta_per_occurrence for e in followup])
        )
        lines += ["", f"Spearman(frequency, per-occurrence change) among them = {followup_corr:.2f}."]

    # 3. documents
    lines += ["", "## 3. Documents and categories (final checkpoint)", ""]
    counts = results[all_k].doc_count
    keep = counts >= MIN_OUTLIER_TOKENS
    loss8 = results[all_k].doc_sum / np.maximum(counts, 1)
    gap0 = results["all 0"].doc_sum / np.maximum(counts, 1) - loss8
    gap_half = results[all_half].doc_sum / np.maximum(counts, 1) - loss8
    plot_docs(packed, gap0, loss8, keep, out_dir / "documents.png")
    lines += ["![documents](documents.png)", ""]
    doc_cat = np.array([packed.categories[s] for s in packed.doc_set])
    rows = []
    for c in sorted(set(packed.categories)):
        sel = keep & (doc_cat == c)
        if not sel.any():
            continue
        weighted = float((gap0[sel] * counts[sel]).sum() / counts[sel].sum())
        rows.append(
            [
                c,
                str(int(sel.sum())),
                fmt(float(np.mean(gap0[sel]))),
                fmt(float(np.median(gap0[sel]))),
                fmt(weighted),
                fmt(float(np.mean(gap_half[sel]))),
            ]
        )
    header = [
        "category",
        "documents",
        f"0 - {k} mean",
        f"0 - {k} median",
        f"0 - {k} token-weighted",
        f"{half} - {k} mean",
    ]
    lines += table(header, rows)
    lines.append("")
    lines.append(
        f"Across documents with at least {MIN_OUTLIER_TOKENS} scored tokens: Spearman(gap 0-{k}, loss at {k}) = "
        f"{spearman(loss8[keep], gap0[keep]):.2f}, Spearman(gap 0-{k}, length) = "
        f"{spearman(counts[keep], gap0[keep]):.2f}."
    )
    order = np.flatnonzero(keep)[np.argsort(-gap0[keep])]
    for title, picked in (("largest", order[:NUM_OUTLIERS]), ("smallest", order[::-1][:NUM_OUTLIERS])):
        lines += ["", f"Documents with the {title} 0-vs-{k} gap:", ""]
        lines += table(
            ["set", "document", "scored tokens", f"loss at {k}", f"0 - {k}", f"{half} - {k}"],
            [
                [
                    packed.sets[packed.doc_set[d]],
                    str(int(d - np.flatnonzero(packed.doc_set == packed.doc_set[d])[0])),
                    str(int(counts[d])),
                    f"{loss8[d]:.3f}",
                    fmt(float(gap0[d])),
                    fmt(float(gap_half[d])),
                ]
                for d in picked
            ],
        )

    # 4. emergence
    lines += ["", "## 4. Over training", ""]
    gaps: dict[str, list[float]] = {}
    for name in results:
        if name == all_k:
            continue
        gaps[name] = [
            macro(packed, per_step[s][name], PALOMA_SETS) - macro(packed, per_step[s][all_k], PALOMA_SETS) for s in steps
        ]
    plot_emergence(steps, gaps, out_dir / "emergence.png")
    lines += ["![emergence](emergence.png)", ""]
    lines += table(
        [f"mode (Paloma macro minus {all_k})", *[str(s) for s in steps]],
        [[name, *[fmt(v) for v in values]] for name, values in gaps.items()],
    )
    lines += ["", f"Category gap (0 - {k}, token-weighted) by step:", ""]
    rows = []
    for c in sorted(set(packed.categories)):
        sel = doc_cat == c
        values = []
        for s in steps:
            r8, r0 = per_step[s][all_k], per_step[s]["all 0"]
            values.append(float((r0.doc_sum[sel].sum() - r8.doc_sum[sel].sum()) / max(r8.doc_count[sel].sum(), 1)))
        rows.append([c, *[fmt(v) for v in values]])
    lines += table(["category", *[str(s) for s in steps]], rows)
    lines += ["", "Token sensitivity by step (the same sampled tokens):", ""]
    rows = []
    for s in steps:
        e = effects_by_step[s]
        values = np.array([x.delta_per_occurrence for x in e])
        bos = next((x.delta_per_occurrence for x in e if x.token == BOS), float("nan"))
        rows.append(
            [
                str(s),
                fmt(float(np.mean(values))),
                fmt(float(np.median(values))),
                fmt(bos),
                f"{spearman(np.array([x.per_million for x in e]), values):.2f}",
            ]
        )
    lines += table(["step", "mean per occurrence", "median", "BOS", "Spearman with frequency"], rows)
    if len(steps) > 1:
        first, last = effects_by_step[steps[0]], effects_by_step[final]
        corr = spearman(
            np.array([x.delta_per_occurrence for x in first]), np.array([x.delta_per_occurrence for x in last])
        )
        lines.append("")
        lines.append(f"Rank agreement of per-token effects, step {steps[0]} vs {final}: Spearman {corr:.2f}.")
    lines += [
        "",
        "## Method notes",
        "",
        "- Random modes draw each token's count independently (seed 0) at eval; the run's training draw was a fixed "
        "hash of (position, token, previous token), so `random 0/4/8` matches its distribution, not its exact draw.",
        "- The alternating mode counts positions within each document (position 0, BOS, gets 0 experts).",
        "- A document is one validation-set document (truncated to the sequence length), not a packed row.",
        "- Paloma and uncheatable hold no math or reasoning set; arXiv and S2ORC stand in as `science`.",
    ]
    return lines
