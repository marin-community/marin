# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select pretraining documents by how much a target fine-tune lowers their loss (CoLoR-Filter).

``finetune`` trains a copy of a finished Data Belay run (the prior model) on the answers of one quarter of the Eval
Policy items (A1), keeps the step with the lowest loss on a second quarter (A2), and saves it (the conditional
model). The other half of the items (B) stays held out, and ``heldout`` scores runs on it.

``select`` scores each document of a random sample of one recipe unit's shards by its mean token loss under the prior
model minus its loss under the conditional model, and writes three caches of the same token count: the top half by
score, a random half, and the bottom half. ``rebuild`` writes more arms of a scored unit from the saved scores: by
prior loss alone (low, middle or high), by length (short first), by the fit of the score on prior loss and length, by
the score with prior loss and length taken out, or at random from all scored docs or from the bottom half. With a small
``--fraction``, the two random arms repeat selected and unselected data the same number of times.
"""

import contextlib
import dataclasses
import io
import json
import logging
import math
import random
from collections.abc import Sequence

import click
import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pyarrow as pa
import pyarrow.parquet as pq
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import load_checkpoint
from levanter.grug.attention import AttentionMask, reference_attention
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.cache import CacheLedger, SerialCacheWriter, TreeCache
from levanter.tokenizers import load_tokenizer
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.data_belay.accuracy import final_checkpoint_path, load_model, score_rows
from experiments.data_belay.judge import EXCLUDED_TASKS
from experiments.datasets.eval_policy_answer_bpb import TASKS, PromptFormat, encode_example, task_examples
from experiments.grug.fast_track import model as grug_model
from experiments.grug.fast_track.launch import MP_POLICY, SEQ_LEN, V16384_TOKENIZER, V16384_VOCAB, h100_ladder_model
from experiments.grug.fast_track.model import Transformer

logger = logging.getLogger(__name__)

TARGET_TASKS = tuple(task for task in TASKS if task.name not in EXCLUDED_TASKS)
FINETUNE_LEN = 2048
FINETUNE_ROWS = 16
EVAL_EVERY = 25
SCORE_ROWS = 32
# Tokens of docs to pack and score at once.
FLUSH_TOKENS = 64 * SCORE_ROWS * SEQ_LEN
EXEMPLAR = {"input_ids": np.zeros((0,), dtype=np.int32)}
ARMS = ("top", "random", "bottom")
# Share of a unit's scored tokens that an arm keeps, unless `rebuild --fraction` sets another.
HALF = 0.5
CONDITIONAL_FILE = "conditional.eqx"
# The batch axis of the grug mesh; the backward pass needs its inputs sharded on it.
BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)


def item_split(index: int) -> str:
    """The split of the item at ``index`` of a task's sampled rows: A1 trains the conditional model, A2 stops its
    training, and B is held out."""
    if index % 2 == 1:
        return "B"
    return "A1" if index % 4 == 0 else "A2"


@dataclasses.dataclass(frozen=True)
class Row:
    task: str
    split: str
    tokens: list[int]
    weights: list[float]


def target_rows(prompt_format: PromptFormat) -> list[Row]:
    tokenizer = load_tokenizer(V16384_TOKENIZER)
    rows = []
    for task in TARGET_TASKS:
        for i, example in enumerate(task_examples(task, prompt_format)):
            tokens, weights = encode_example(tokenizer, example)
            rows.append(Row(task.name, item_split(i), tokens, weights))
    return rows


def _batch(rows: Sequence[Row], length: int, pad_id: int) -> tuple[jax.Array, jax.Array]:
    """Padded tokens and weights; each row's answer weights sum to 1, so each row counts the same."""
    tokens = np.full((len(rows), length), pad_id, dtype=np.int32)
    weights = np.zeros((len(rows), length), dtype=np.float32)
    for r, row in enumerate(rows):
        tokens[r, : len(row.tokens)] = row.tokens
        w = np.asarray(row.weights, dtype=np.float32)
        weights[r, : len(w)] = w / w.sum()
    return _on_mesh(tokens), _on_mesh(weights)


def _on_mesh(x: np.ndarray) -> jax.Array:
    return jax.device_put(x, BATCH_SPEC)


def _xla_reference_attention(q, k, v, mask, *, implementation=None, context_layout=None):
    del implementation, context_layout
    return reference_attention(q, k, v, mask, logits_dtype=jnp.float32)


@contextlib.contextmanager
def _reference_attention():
    """Use the XLA reference attention in the model: the GPU fa4 kernel's backward pass fails on a one-GPU mesh."""
    fa4 = grug_model.attention
    grug_model.attention = _xla_reference_attention
    try:
        yield
    finally:
        grug_model.attention = fa4


def _compute(params, static) -> Transformer:
    return jmp.get_policy(MP_POLICY).cast_to_compute(eqx.combine(params, static))


def _row_loss(params, static, tokens, weights) -> jax.Array:
    """Mean answer-token loss of each row, in nats."""
    loss = _compute(params, static).next_token_loss(tokens, weights, mask=AttentionMask.causal(), reduction="none")
    return jnp.sum(loss, axis=1)


@eqx.filter_jit
def _train_step(params, static, opt_state, tokens, weights, optimizer):
    loss, grads = jax.value_and_grad(lambda p: jnp.mean(_row_loss(p, static, tokens, weights)))(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss


_eval_rows = eqx.filter_jit(_row_loss)


def _split_loss(params, static, rows: Sequence[Row], pad_id: int) -> dict[str, float]:
    """Mean row loss of each task, then the mean over tasks."""
    per_task: dict[str, list[float]] = {}
    for start in range(0, len(rows), FINETUNE_ROWS):
        chunk = list(rows[start : start + FINETUNE_ROWS])
        n = len(chunk)
        chunk += [chunk[0]] * (FINETUNE_ROWS - n)
        losses = np.asarray(_eval_rows(params, static, *_batch(chunk, FINETUNE_LEN, pad_id)))[:n]
        for row, loss in zip(chunk[:n], losses, strict=True):
            per_task.setdefault(row.task, []).append(float(loss))
    out = {task: float(np.mean(v)) for task, v in per_task.items()}
    out["mean"] = float(np.mean(list(out.values())))
    return out


def _load_prior(run_output: str, rung: str, mesh: jax.sharding.Mesh):
    """The float32 parameters and the static part of a finished run's final checkpoint."""
    config = h100_ladder_model(rung, dense=True, vocab_size=V16384_VOCAB)
    template = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.key(0))
    step_dir = final_checkpoint_path(run_output)
    params = load_checkpoint({"params": template}, step_dir, axis_mapping=None, mesh=mesh)["params"]
    return eqx.partition(params, eqx.is_inexact_array)


@click.group()
def cli() -> None:
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()


@cli.command()
@click.option("--run-output", required=True, help="The prior run's output dir (a finished Data Belay run).")
@click.option("--rung", required=True)
@click.option("--out", required=True, help="Where to write the conditional model and the fine-tune log.")
@click.option("--lr", type=float, default=1e-4, show_default=True)
@click.option("--steps", type=int, default=600, show_default=True)
@click.option(
    "--tasks",
    default=",".join(t.name for t in TARGET_TASKS),
    show_default=True,
    help="Comma-separated target tasks that the fine-tune trains and stops on.",
)
def finetune(run_output: str, rung: str, out: str, lr: float, steps: int, tasks: str) -> None:
    """Fine-tune the prior run on the A1 answers; save the step with the lowest A2 loss."""
    names = set(tasks.split(","))
    unknown = names - {t.name for t in TARGET_TASKS}
    if unknown:
        raise click.BadParameter(f"unknown tasks {sorted(unknown)}")
    tokenizer = load_tokenizer(V16384_TOKENIZER)
    rows = [r for r in target_rows(PromptFormat.MAIN) if len(r.tokens) <= FINETUNE_LEN and r.task in names]
    by_split = {s: [r for r in rows if r.split == s] for s in ("A1", "A2", "B")}
    by_task = {t.name: [r for r in by_split["A1"] if r.task == t.name] for t in TARGET_TASKS}
    by_task = {name: task_rows for name, task_rows in by_task.items() if task_rows}
    logger.info("rows: %s", {s: len(v) for s, v in by_split.items()})
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh), _reference_attention():
        params, static = _load_prior(run_output, rung, mesh)
        optimizer = optax.adamw(optax.warmup_constant_schedule(0.0, lr, 20), weight_decay=0.0)
        opt_state = optimizer.init(params)
        rng = random.Random(0)
        log = []
        best = None
        for step in range(steps + 1):
            if step % EVAL_EVERY == 0:
                a2 = _split_loss(params, static, by_split["A2"], tokenizer.eos_token_id)
                b = _split_loss(params, static, by_split["B"], tokenizer.eos_token_id)
                log.append({"step": step, "A2": a2, "B": b})
                logger.info("step %d A2 %.4f B %.4f", step, a2["mean"], b["mean"])
                if best is None or a2["mean"] < best[0]:
                    best = (a2["mean"], step, jax.tree.map(np.asarray, params))
            if step == steps:
                break
            # Each batch takes the same number of rows from each task.
            batch = [rng.choice(task_rows) for task_rows in by_task.values() for _ in range(2)]
            batch = (batch * math.ceil(FINETUNE_ROWS / len(batch)))[:FINETUNE_ROWS]
            params, opt_state, _ = _train_step(
                params, static, opt_state, *_batch(batch, FINETUNE_LEN, tokenizer.eos_token_id), optimizer
            )
    assert best is not None
    logger.info("best A2 %.4f at step %d", best[0], best[1])
    buffer = io.BytesIO()
    eqx.tree_serialise_leaves(buffer, best[2])
    StoragePath(prefix_join(out, CONDITIONAL_FILE)).write_bytes(buffer.getvalue())
    StoragePath(prefix_join(out, "finetune_log.json")).write_text(
        json.dumps(
            {"run_output": run_output, "lr": lr, "tasks": sorted(names), "best_step": best[1], "log": log}, indent=1
        )
    )


def _load_conditional(out: str, like):
    with StoragePath(prefix_join(out, CONDITIONAL_FILE)).open("rb") as f:
        return eqx.tree_deserialise_leaves(io.BytesIO(f.read()), like)


@eqx.filter_jit
def _token_losses(params, static, tokens):
    """Loss of predicting each next token: (rows, SEQ_LEN), the last position 0."""
    weights = jnp.ones_like(tokens, dtype=jnp.float32).at[:, -1].set(0.0)
    model = _compute(params, static)
    return model.next_token_loss(tokens, weights, mask=AttentionMask.causal(), reduction="none")


@dataclasses.dataclass(frozen=True)
class Shard:
    cell: str
    first_doc: int
    docs: int
    tokens: int


def _shards(cell: str) -> list[Shard]:
    """The shards of a cell, in its doc order. Reads the per-shard token counts that the tokenize pipeline writes."""
    ledger = CacheLedger.load(cell)
    out, start = [], 0
    for shard in ledger.finished_shards:
        docs = ledger.shard_rows[shard]
        out.append(Shard(cell, start, docs, ledger.field_counts_by_shard[shard]["input_ids"]))
        start += docs
    return out


def _scores_path(root: str, unit: str) -> str:
    return prefix_join(root, f"scores/{unit}.parquet")


@dataclasses.dataclass
class Scored:
    cell: str
    doc: int
    tokens: int
    score: float
    prior_loss: float


def _score_docs(prior, conditional, static, docs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mean prior-minus-conditional loss, and mean prior loss, of each doc, over packed SEQ_LEN rows."""
    stream = np.concatenate(docs)
    doc_of = np.repeat(np.arange(len(docs)), [len(d) for d in docs])
    rows = math.ceil(len(stream) / SEQ_LEN)
    pad = rows * SEQ_LEN - len(stream)
    tokens = np.concatenate([stream, np.zeros(pad, dtype=np.int32)]).reshape(rows, SEQ_LEN)
    diff = np.zeros(rows * SEQ_LEN, dtype=np.float64)
    base = np.zeros(rows * SEQ_LEN, dtype=np.float64)
    valid = np.ones(rows * SEQ_LEN, dtype=bool)
    valid[SEQ_LEN - 1 :: SEQ_LEN] = False
    for start in range(0, rows, SCORE_ROWS):
        chunk = tokens[start : start + SCORE_ROWS]
        n = len(chunk)
        if n < SCORE_ROWS:
            chunk = np.concatenate([chunk, np.zeros((SCORE_ROWS - n, SEQ_LEN), dtype=np.int32)])
        prior_losses = np.asarray(_token_losses(prior, static, _on_mesh(chunk)))[:n].reshape(-1)
        conditional_losses = np.asarray(_token_losses(conditional, static, _on_mesh(chunk)))[:n].reshape(-1)
        span = slice(start * SEQ_LEN, start * SEQ_LEN + n * SEQ_LEN)
        diff[span] = prior_losses - conditional_losses
        base[span] = prior_losses
    # Position t predicts token t + 1, which belongs to doc_of[t + 1].
    target_doc = np.concatenate([doc_of[1:], [-1]])
    keep = valid[: len(stream)] & (target_doc >= 0)
    counts = np.bincount(target_doc[keep], minlength=len(docs)).astype(np.float64)
    score = np.bincount(target_doc[keep], weights=diff[: len(stream)][keep], minlength=len(docs))
    prior_loss = np.bincount(target_doc[keep], weights=base[: len(stream)][keep], minlength=len(docs))
    with np.errstate(invalid="ignore", divide="ignore"):
        return score / counts, prior_loss / counts


def _head(order: np.ndarray, tokens: np.ndarray, fraction: float = HALF) -> list[int]:
    """The docs at the head of ``order`` that hold ``fraction`` of all tokens, in doc order."""
    budget = tokens.sum() * fraction
    kept, kept_tokens = [], 0
    for i in order:
        if kept_tokens >= budget:
            break
        kept.append(int(i))
        kept_tokens += int(tokens[i])
    return sorted(kept)


def _residual(score: np.ndarray, prior_loss: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """Score minus its least-squares fit on the prior loss and the log length of the doc."""
    x = np.column_stack([np.ones_like(score), prior_loss, np.log(tokens)])
    coef, *_ = np.linalg.lstsq(x, score, rcond=None)
    return score - x @ coef


def _write_cache(path: str, docs: list[np.ndarray]) -> None:
    with SerialCacheWriter(path, EXEMPLAR) as writer:
        for start in range(0, len(docs), 4096):
            writer.write_batch([{"input_ids": d} for d in docs[start : start + 4096]])


def _sample_shards(cells: Sequence[str], unit: str, tokens: int) -> list[Shard]:
    """Random shards of the unit's cells that hold at least ``tokens`` tokens; the unit name seeds the order."""
    shards = [s for cell in cells for s in _shards(cell)]
    random.Random(f"select-{unit}").shuffle(shards)
    picked, total = [], 0
    for shard in shards:
        if total >= tokens:
            break
        picked.append(shard)
        total += shard.tokens
    logger.info("%s: %d of %d shards, %d tokens", unit, len(picked), len(shards), total)
    return picked


def _score_shards(
    shards: Sequence[Shard], prior, conditional, static, unit: str
) -> tuple[list[Scored], list[np.ndarray]]:
    """The score of each doc of the shards with a finite score, and its token ids, packed FLUSH_TOKENS at a time."""
    caches = {cell: TreeCache.load(cell, EXEMPLAR) for cell in {s.cell for s in shards}}
    scored: list[Scored] = []
    docs: list[np.ndarray] = []
    pending: list[tuple[str, int, np.ndarray]] = []
    for i, shard in enumerate(shards):
        rows = caches[shard.cell].get_batch_sync(slice(shard.first_doc, shard.first_doc + shard.docs))
        pending.extend(
            (shard.cell, shard.first_doc + d, np.asarray(row["input_ids"], dtype=np.int32)) for d, row in enumerate(rows)
        )
        if sum(len(ids) for _, _, ids in pending) < FLUSH_TOKENS and i < len(shards) - 1:
            continue
        score, prior_loss = _score_docs(prior, conditional, static, [ids for _, _, ids in pending])
        for (cell, doc, ids), s, p in zip(pending, score, prior_loss, strict=True):
            if np.isfinite(s):
                scored.append(Scored(cell, doc, len(ids), float(s), float(p)))
                docs.append(ids)
        logger.info("%s: scored %d docs", unit, len(scored))
        pending.clear()
    return scored, docs


def _write_arm(root: str, arm: str, unit: str, order: np.ndarray, docs: Sequence[np.ndarray], fraction: float) -> None:
    """Write the head of ``order`` that holds ``fraction`` of the tokens; an arm with another fraction than half is
    named <arm>-f<percent>."""
    tokens = np.array([len(d) for d in docs])
    kept = _head(order, tokens, fraction)
    name = arm if fraction == HALF else f"{arm}-f{round(fraction * 100)}"
    _write_cache(prefix_join(root, f"{name}/{unit}"), [docs[i] for i in kept])
    logger.info("%s %s: %d docs, %d tokens", unit, name, len(kept), tokens[kept].sum())


@cli.command()
@click.option("--run-output", required=True, help="The prior run's output dir.")
@click.option("--rung", required=True)
@click.option("--conditional", required=True, help="The `finetune` --out dir.")
@click.option("--unit", required=True, help="The unit's name in the recipe.")
@click.option("--recipe", required=True, help="A TrainRecipe JSON whose components name the unit's cells.")
@click.option("--tokens", type=int, required=True, help="Tokens of the unit to score; each arm keeps half.")
@click.option("--out", required=True, help="Root of the arms' caches: <out>/<arm>/<unit>.")
def select(run_output: str, rung: str, conditional: str, unit: str, recipe: str, tokens: int, out: str) -> None:
    """Score a random sample of the unit's shards and write its top, random and bottom halves."""
    cells = json.loads(StoragePath(recipe).read_text())["components"][unit]
    shards = _sample_shards(cells, unit, tokens)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        prior, static = _load_prior(run_output, rung, mesh)
        scored, docs = _score_shards(shards, prior, _load_conditional(conditional, prior), static, unit)
    by_score = np.argsort([-s.score for s in scored])
    orders = {"top": by_score, "bottom": by_score[::-1], "random": np.random.default_rng(0).permutation(len(scored))}
    for arm in ARMS:
        _write_arm(out, arm, unit, orders[arm], docs, HALF)
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist([dataclasses.asdict(s) for s in scored]), sink)
    StoragePath(_scores_path(out, unit)).write_bytes(sink.getvalue())


def _rebuild_orders(table: pa.Table) -> dict[str, np.ndarray]:
    """Doc orders of the arms that `rebuild` writes; an arm keeps the head of its order."""
    score = table["score"].to_numpy()
    prior_loss = table["prior_loss"].to_numpy()
    tokens = table["tokens"].to_numpy()
    resid = _residual(score, prior_loss, tokens)
    rng = np.random.default_rng(0)
    bottom_half = _head(np.argsort(score), tokens)
    rest = np.setdiff1d(np.arange(len(score)), bottom_half)
    return {
        "top": np.argsort(-score),
        "bottom": np.argsort(score),
        "easy": np.argsort(prior_loss),
        "hard": np.argsort(-prior_loss),
        "mid": np.argsort(np.abs(prior_loss - np.median(prior_loss))),
        "short": np.argsort(tokens, kind="stable"),
        # The part of the score that prior loss and length predict: high prior loss and short docs first.
        "fit-bottom": np.argsort(score - resid),
        "resid-top": np.argsort(-resid),
        "resid-bottom": np.argsort(resid),
        # Random docs of all scored docs, and random docs of the bottom half. With a small --fraction, a run repeats
        # either arm the same number of times, so the two compare selected and unselected data at equal epochs.
        "shuffled": rng.permutation(len(score)),
        "bottom-shuffled": np.concatenate([rng.permutation(bottom_half), rest]),
    }


@cli.command()
@click.option("--root", required=True, help="The `select` --out root, which holds the unit's saved scores.")
@click.option("--unit", required=True)
@click.option("--fraction", type=float, default=HALF, help="Share of the scored tokens that each arm keeps.")
@click.argument("arms", nargs=-1, required=True)
def rebuild(root: str, unit: str, fraction: float, arms: tuple[str, ...]) -> None:
    """Write more arms of a scored unit: by the score, by prior loss, by length, by the fit of the score on prior loss
    and length or its residual, or at random from all docs or from the bottom half."""
    table = pq.read_table(io.BytesIO(StoragePath(_scores_path(root, unit)).read_bytes()))
    orders = _rebuild_orders(table)
    unknown = set(arms) - set(orders)
    if unknown:
        raise click.BadParameter(f"unknown arms {sorted(unknown)}; known: {sorted(orders)}")
    cells = table["cell"].to_pylist()
    doc_ids = table["doc"].to_numpy()
    rows_of_cell: dict[str, list[int]] = {}
    for row, cell in enumerate(cells):
        rows_of_cell.setdefault(cell, []).append(row)
    docs: list[np.ndarray | None] = [None] * len(cells)
    for cell, rows in rows_of_cell.items():
        cache = TreeCache.load(cell, EXEMPLAR)
        wanted = np.array(sorted(rows, key=lambda r: doc_ids[r]))
        wanted_ids = doc_ids[wanted]
        for shard in _shards(cell):
            lo, hi = np.searchsorted(wanted_ids, [shard.first_doc, shard.first_doc + shard.docs])
            if lo == hi:
                continue
            batch = cache.get_batch_sync(slice(shard.first_doc, shard.first_doc + shard.docs))
            for r in wanted[lo:hi]:
                docs[r] = np.asarray(batch[doc_ids[r] - shard.first_doc]["input_ids"], dtype=np.int32)
        logger.info("%s: read %d docs of %s", unit, len(rows), cell)
    assert all(d is not None for d in docs), "a scored doc is missing from its cell"
    for arm in arms:
        _write_arm(root, arm, unit, orders[arm], docs, fraction)


def split_values(model: Transformer, prompt_format: PromptFormat) -> dict[str, dict[str, float]]:
    """Answer BPB of each target task on each item split, over the items that fit in SEQ_LEN."""
    tokenizer = load_tokenizer(V16384_TOKENIZER)
    out: dict[str, dict[str, float]] = {}
    for task in TARGET_TASKS:
        examples = task_examples(task, prompt_format)
        encoded = [encode_example(tokenizer, e) for e in examples]
        kept = [i for i, (tokens, _) in enumerate(encoded) if len(tokens) <= SEQ_LEN]
        logprobs = score_rows(model, [encoded[i] for i in kept], tokenizer.eos_token_id)
        bits: dict[str, float] = {}
        answer_bytes: dict[str, int] = {}
        for i, logprob in zip(kept, logprobs, strict=True):
            split = "B" if item_split(i) == "B" else "A"
            bits[split] = bits.get(split, 0.0) - logprob / math.log(2)
            answer_bytes[split] = answer_bytes.get(split, 0) + len(examples[i].answer.encode())
        out[task.name] = {split: bits[split] / answer_bytes[split] for split in bits}
    return out


@cli.command()
@click.option("--rung", required=True)
@click.option("--runs-root", required=True)
@click.option("--out-root", required=True, help="Writes <out-root>/<run id>.json.")
@click.argument("run_ids", nargs=-1, required=True)
def heldout(rung: str, runs_root: str, out_root: str, run_ids: tuple[str, ...]) -> None:
    """Answer BPB of finished runs on the A and B item halves, in the main and the second prompt layout."""
    config = h100_ladder_model(rung, dense=True, vocab_size=V16384_VOCAB)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        for run_id in run_ids:
            model = load_model(final_checkpoint_path(prefix_join(runs_root, run_id)), config, mesh)
            values = {str(f): split_values(model, f) for f in (PromptFormat.MAIN, PromptFormat.ALT)}
            logger.info("%s: %s", run_id, values)
            StoragePath(prefix_join(out_root, f"{run_id}.json")).write_text(json.dumps(values, indent=1))


if __name__ == "__main__":
    cli()
