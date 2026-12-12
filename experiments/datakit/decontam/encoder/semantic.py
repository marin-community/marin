# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Targeted semantic decontamination pass for reworded and translated copies (marin-logbooks#81, set 30).

Stage-1 text-overlap keys miss paraphrased and translated copies, which the set-30 embedding audit found
concentrated in synthetic and SFT sources. Embedding the entire 19B-record catalog would cost ~60,000
H100-hours, whereas targeting post-training SFT (~5.7M records, ~17 H100-hours) and STEM SFT (~20.9M
records, ~64 H100-hours at 60 chunks/record or ~10 H100-hours on prompt prefixes) is affordable.

Four subcommands (``retrieve`` resumes per shard via ``stats/<stem>.json``):

- ``embed-items``: embed every eval item (question with lettered choices, no passage) with ``BAAI/bge-m3``
  (CLS pooling, L2-normalized fp16) into ``items.npy`` and ``items.parquet``.
- ``retrieve``: chunk normalized records, embed chunks with ``BAAI/bge-m3``, retrieve each record's top-k
  items above ``--min-sim`` (skipping pairs already emitted by stage 1), and write ``candidates/<stem>.parquet``.
- ``score-and-gate``: score retrieved candidates with ``config.decon_models()`` (iteration-16 seeds 0 and 1),
  select pairs passing the judge gate (``score >= 0.6`` or ``sim >= 0.85``), and write judge task batches
  (``judge_tasks/pairs.parquet`` and ``judge_tasks/batches/*.jsonl``) for ``judge.py``.
- ``merge-judged``: join dual-judge outputs (``judge.py``) and write confirmed removals where every judge
  agrees on ``COPY`` or ``EDITED`` (``RUBRIC.md``).
"""

import argparse
import hashlib
import io
import json
import logging
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from marin.datakit.decon_tables import parquet_files, read_frame, write_frame
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.datakit.decontam.config import decon_models
from experiments.datakit.decontam.encoder.labels import (
    CONTAMINATED,
    JUDGE_MODELS,
    judge_labels,
    write_batches,
)
from experiments.datakit.decontam.encoder.pairs import NORMALIZED, shard_name
from experiments.datakit.decontam.pair_text import item_texts

logger = logging.getLogger(__name__)

EMBED_MODEL = "BAAI/bge-m3"
CHOICE_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ITEM_MAX_TOKENS = 512
CHUNK_MAX_TOKENS = 320
CHUNK_CHARS = 1000
CHUNK_STRIDE = 500
DEFAULT_MAX_CHUNKS = 60
EXCERPT_CONTEXT = 1000
TOP_PER_CHUNK = 10
TOP_PER_RECORD = 5
# Set-30 audit found 0/150 copies below similarity 0.80; retrieve down to 0.78 for stage-2 scoring headroom.
RETRIEVE_MIN_SIM = 0.78
# Set-30 strata: stage-2 score >= 0.6 has 0.110 copy share (too low for direct removal, needs LLM judge);
# score < 0.6 with sim >= 0.85 catches full paraphrases and translations that stage 2 misses.
JUDGE_SCORE_GATE = 0.6
JUDGE_SIM_GATE = 0.85
EMBED_BATCH = 256
# Cap per-batch token count (batch_size * estimated_max_tokens) so long-item batches stay well within GPU VRAM.
MAX_BATCH_TOKENS = 24_576
MATMUL_BATCH = 2048
MAX_CHOICES_EMBEDDED = 10
DEFAULT_JUDGE_BATCHES = 8
DEFAULT_DEVICE = "cuda"
EMBED_LOG_INTERVAL = 250_000


class ChunkStrategy(StrEnum):
    """How ``record_chunks`` chooses at most ``max_chunks`` chunks from a long record."""

    UNIFORM = "uniform"
    PREFIX = "prefix"


class Record(NamedTuple):
    """Normalized record fields used by semantic retrieval."""

    id: str
    text: str


class RecordChunk(NamedTuple):
    """One text slice of ``records[owner]`` starting at character offset *start*."""

    owner: int
    start: int
    text: str


def item_embed_text(question: str, choices: Sequence[str] | np.ndarray | None) -> str:
    """Format an eval item (question plus up to 10 lettered choices, without passage) for dense retrieval."""
    choice_list = list(choices) if choices is not None else []
    rendered_choices = "".join(
        f"\n{CHOICE_LABELS[index % len(CHOICE_LABELS)]}. {choice}"
        for index, choice in enumerate(choice_list[:MAX_CHOICES_EMBEDDED])
    )
    return f"{question}{rendered_choices}"


def record_chunks(
    text: str,
    *,
    chunk_chars: int = CHUNK_CHARS,
    stride: int = CHUNK_STRIDE,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    strategy: ChunkStrategy = ChunkStrategy.UNIFORM,
    rng: random.Random | None = None,
) -> list[tuple[int, str]]:
    """Overlapping ``(start_offset, chunk_text)`` slices of *text*, capped at *max_chunks*.

    ``ChunkStrategy.PREFIX`` keeps the first *max_chunks* chunks in order (for SFT conversations where
    benchmark prompts appear at the start); ``ChunkStrategy.UNIFORM`` samples *max_chunks* offsets uniformly.
    """
    if not text:
        return []
    offsets = list(range(0, max(len(text) - chunk_chars + stride, 1), stride))
    if len(offsets) > max_chunks:
        if strategy == ChunkStrategy.PREFIX:
            offsets = offsets[:max_chunks]
        else:
            sampler = rng if rng is not None else random.Random(0)
            offsets = sorted(sampler.sample(offsets, max_chunks))
    return [(offset, text[offset : offset + chunk_chars]) for offset in offsets]


def flatten_record_chunks(
    records: Sequence[Record],
    *,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    strategy: ChunkStrategy = ChunkStrategy.UNIFORM,
    rng: random.Random | None = None,
) -> list[RecordChunk]:
    """Flatten every record's chunks into a single list tagged with owner index and start offset."""
    chunks: list[RecordChunk] = []
    for owner, record in enumerate(records):
        for offset, text in record_chunks(record.text, max_chunks=max_chunks, strategy=strategy, rng=rng):
            chunks.append(RecordChunk(owner=owner, start=offset, text=text))
    return chunks


def record_excerpt(
    text: str,
    start: int,
    *,
    chunk_chars: int = CHUNK_CHARS,
    context: int = EXCERPT_CONTEXT,
) -> str:
    """Cut a bounded excerpt around the matched chunk starting at *start*."""
    return text[max(0, start - context) : start + chunk_chars + context]


def select_record_candidates(
    records: Sequence[Record],
    chunks: Sequence[RecordChunk],
    best_indices: np.ndarray,
    best_sims: np.ndarray,
    item_ids: np.ndarray,
    item_evals: np.ndarray,
    *,
    shard: str,
    min_similarity: float = RETRIEVE_MIN_SIM,
    top_per_record: int = TOP_PER_RECORD,
    stage1_pairs: set[tuple[str, str]] | None = None,
    chunk_chars: int = CHUNK_CHARS,
    context: int = EXCERPT_CONTEXT,
) -> pd.DataFrame:
    """Deduplicate chunk-level top-k hits to at most *top_per_record* unseen items per record above *min_similarity*."""
    columns = ["record", "item", "eval", "sim", "right", "record_chars", "shard"]
    if not chunks or best_indices.size == 0:
        return pd.DataFrame(columns=columns)
    top_k = best_indices.shape[1]
    chunk_owners = np.fromiter((chunk.owner for chunk in chunks), dtype=np.int32, count=len(chunks))
    chunk_starts = np.fromiter((chunk.start for chunk in chunks), dtype=np.int32, count=len(chunks))
    frame = pd.DataFrame(
        {
            "owner": np.repeat(chunk_owners, top_k),
            "start": np.repeat(chunk_starts, top_k),
            "item_index": best_indices.reshape(-1),
            "sim": best_sims.reshape(-1).astype(np.float32),
        }
    )
    frame = frame[frame["sim"] >= min_similarity]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame.sort_values("sim", ascending=False).drop_duplicates(["owner", "item_index"])
    frame["record"] = [records[int(owner)].id for owner in frame["owner"]]
    frame["item"] = item_ids[frame["item_index"].to_numpy()]
    if stage1_pairs:
        unseen = [(rec, item) not in stage1_pairs for rec, item in zip(frame["record"], frame["item"], strict=True)]
        frame = frame[unseen]
        if frame.empty:
            return pd.DataFrame(columns=columns)
    frame = frame.groupby("owner", sort=False).head(top_per_record).reset_index(drop=True)
    frame["eval"] = item_evals[frame["item_index"].to_numpy()]
    frame["right"] = [
        record_excerpt(records[int(owner)].text, int(start), chunk_chars=chunk_chars, context=context)
        for owner, start in zip(frame["owner"], frame["start"], strict=True)
    ]
    frame["record_chars"] = [len(records[int(owner)].text) for owner in frame["owner"]]
    frame["shard"] = shard
    return frame[columns]


def gate_for_judging(
    scored_pairs: pd.DataFrame,
    *,
    score_gate: float = JUDGE_SCORE_GATE,
    sim_gate: float = JUDGE_SIM_GATE,
) -> pd.DataFrame:
    """Keep the best gated pair per ``(shard, record)`` for LLM judging.

    A pair enters ``"model"`` when its stage-2 score reaches *score_gate* (even below *sim_gate*), or
    ``"sim_high"`` when its stage-2 score is below *score_gate* and its cosine similarity reaches *sim_gate*.
    """
    if scored_pairs.empty:
        return scored_pairs.assign(stratum=pd.Series(dtype="object"), uid=pd.Series(dtype="object"))
    is_model = scored_pairs["score"] >= score_gate
    is_sim_high = (~is_model) & (scored_pairs["sim"] >= sim_gate)
    gated = scored_pairs[is_model | is_sim_high].copy()
    if gated.empty:
        return gated.assign(stratum=pd.Series(dtype="object"), uid=pd.Series(dtype="object"))
    gated["stratum"] = np.where(gated["score"] >= score_gate, "model", "sim_high")
    # Prefer model-gated hits over sim_high when a record has both, then highest score and similarity.
    gated["_priority"] = np.where(gated["stratum"] == "model", 1, 0)
    gated = (
        gated.sort_values(["_priority", "score", "sim"], ascending=False)
        .drop_duplicates(["shard", "record"])
        .drop(columns=["_priority"])
        .reset_index(drop=True)
    )
    gated["uid"] = [
        hashlib.sha1(f"{shard}|{record}|{item}".encode()).hexdigest()[:12]
        for shard, record, item in zip(gated["shard"], gated["record"], gated["item"], strict=True)
    ]
    return gated


def merge_judged_removals(
    pairs: pd.DataFrame,
    labels_dir: str,
    judges: Sequence[str] = JUDGE_MODELS,
) -> pd.DataFrame:
    """Join every judge's labels under *labels_dir* and return pairs where all judges agree on ``COPY``/``EDITED``."""
    if not judges:
        raise ValueError("merge_judged_removals requires at least one judge model")
    merged = pairs.set_index("uid")
    for judge_name in judges:
        merged = merged.join(judge_labels(labels_dir, judge_name), how="inner")
    all_contaminated = np.ones(len(merged), dtype=bool)
    for judge_name in judges:
        all_contaminated &= merged[f"{judge_name}_label"].isin(CONTAMINATED).to_numpy()
    return merged[all_contaminated].reset_index()


def _shard_stem(shard: str) -> str:
    if NORMALIZED in shard:
        return shard_name(shard)
    digest = hashlib.sha1(shard.encode()).hexdigest()[:8]
    return f"{StoragePath(shard).name.removesuffix('.parquet')}_{digest}"


def _length_sorted_batches(texts: Sequence[str], max_length: int) -> list[list[int]]:
    """Group text indices by ascending character length under both ``EMBED_BATCH`` and ``MAX_BATCH_TOKENS``."""
    order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
    batches: list[list[int]] = []
    pos = 0
    while pos < len(order):
        # Conservative 1 token / 2 chars upper bound (capped at max_length) prevents OOM on dense CJK/math batches.
        end = min(pos + EMBED_BATCH, len(order))
        est_tokens = min(max_length, max(16, len(texts[order[end - 1]]) // 2 + 16))
        batch_cap = max(8, min(EMBED_BATCH, MAX_BATCH_TOKENS // est_tokens))
        end = min(pos + batch_cap, len(order))
        batches.append(order[pos:end])
        pos = end
    return batches


@dataclass(frozen=True)
class _DenseEncoder:
    """Loaded multilingual dense embedding model (CLS pooling + L2 normalization)."""

    tokenizer: Any
    model: Any
    device: str

    @classmethod
    def load(cls, model_name: str) -> "_DenseEncoder":
        import torch  # noqa: PLC0415  # optional dep: torch/transformers only on GPU embedding workers
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.backends.cuda.enable_cudnn_sdp(False)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()
        return cls(tokenizer=tokenizer, model=model, device=device)

    def embed_numpy(self, texts: Sequence[str], max_length: int, *, log_progress: bool = False) -> np.ndarray:
        """Embed *texts* into a pre-allocated CPU numpy array (fp16 on CUDA, fp32 on CPU) with constant GPU VRAM."""
        import torch  # noqa: PLC0415

        hidden = int(self.model.config.hidden_size)
        np_dtype = np.float16 if self.device == "cuda" else np.float32
        result = np.empty((len(texts), hidden), dtype=np_dtype)
        if not texts:
            return result
        t0 = time.monotonic()
        done = 0
        next_log = EMBED_LOG_INTERVAL
        with torch.no_grad():
            for indices in _length_sorted_batches(texts, max_length):
                batch = self.tokenizer(
                    [texts[i] for i in indices],
                    max_length=max_length,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                # BAAI/bge-m3 uses CLS pooling followed by L2 normalization.
                pooled = self.model(**batch).last_hidden_state[:, 0]
                normed = torch.nn.functional.normalize(pooled.float(), dim=-1)
                result[indices] = normed.cpu().numpy().astype(np_dtype, copy=False)
                done += len(indices)
                if log_progress and done >= next_log:
                    elapsed = max(time.monotonic() - t0, 1e-6)
                    logger.info("embedded %d/%d texts in %.1fs (%.0f/s)", done, len(texts), elapsed, done / elapsed)
                    next_log += EMBED_LOG_INTERVAL
        return result


def run_embed_items(items_dir: str, output: str, model_name: str = EMBED_MODEL) -> None:
    """Embed all valid eval items under *items_dir* and save ``items.npy`` + ``items.parquet``."""
    frames = [read_frame(path, ["id", "eval", "question", "choices", "reason"]) for path in parquet_files(items_dir)]
    items = pd.concat(frames, ignore_index=True)
    items = items[(items["reason"].isna() | (items["reason"] == "")) & (items["question"].fillna("") != "")]
    items = items.reset_index(drop=True)
    encoder = _DenseEncoder.load(model_name)
    texts = [item_embed_text(q, c) for q, c in zip(items["question"], items["choices"], strict=True)]
    vectors = encoder.embed_numpy(texts, ITEM_MAX_TOKENS, log_progress=True)
    with StoragePath(prefix_join(output, "items.npy")).open("wb") as sink:
        np.save(sink, vectors)
    write_frame(items[["id", "eval"]], prefix_join(output, "items.parquet"))
    logger.info("embedded %d items with %s into %s", len(items), model_name, output)


def _stage1_pair_set(stage1_pairs_dir: str | None, shard: str) -> set[tuple[str, str]]:
    if not stage1_pairs_dir:
        return set()
    name = StoragePath(shard).name
    path = StoragePath(prefix_join(stage1_pairs_dir, name))
    if not path.exists():
        return set()
    table = pq.read_table(io.BytesIO(path.read_bytes()), columns=["record", "item"]).to_pydict()
    return set(zip(table["record"], table["item"], strict=True))


def _topk_item_matches(
    encoder: _DenseEncoder,
    chunk_texts: Sequence[str],
    item_vectors: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed *chunk_texts* in bounded windows and return ``(best_sims, best_indices)`` against *item_vectors*."""
    import torch  # noqa: PLC0415

    if not chunk_texts or item_vectors.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.int64)
    top_k = min(TOP_PER_CHUNK, int(item_vectors.shape[0]))
    sim_parts, idx_parts = [], []
    with torch.no_grad():
        for start in range(0, len(chunk_texts), MATMUL_BATCH):
            window = chunk_texts[start : start + MATMUL_BATCH]
            vectors = torch.from_numpy(encoder.embed_numpy(window, CHUNK_MAX_TOKENS)).to(
                device=encoder.device, dtype=item_vectors.dtype
            )
            sims = vectors @ item_vectors.T
            values, indices = sims.topk(top_k, dim=1)
            sim_parts.append(values.float().cpu().numpy())
            idx_parts.append(indices.cpu().numpy())
    return np.concatenate(sim_parts, axis=0), np.concatenate(idx_parts, axis=0)


def _retrieve_shard(
    shard: str,
    *,
    encoder: _DenseEncoder,
    item_vectors: Any,
    item_ids: np.ndarray,
    item_evals: np.ndarray,
    output: str,
    min_similarity: float,
    top_per_record: int,
    max_chunks: int,
    strategy: ChunkStrategy,
    stage1_pairs_dir: str | None,
) -> None:
    stem = _shard_stem(shard)
    stats_path = StoragePath(prefix_join(output, f"stats/{stem}.json"))
    if stats_path.exists():
        return
    rows = pq.read_table(io.BytesIO(StoragePath(shard).read_bytes()), columns=["id", "text"]).to_pylist()
    records = [Record(id=str(row["id"]), text=str(row.get("text") or "")) for row in rows]
    chunks = flatten_record_chunks(records, max_chunks=max_chunks, strategy=strategy, rng=random.Random(stem))
    best_sims, best_indices = _topk_item_matches(encoder, [chunk.text for chunk in chunks], item_vectors)
    candidates = select_record_candidates(
        records,
        chunks,
        best_indices,
        best_sims,
        item_ids,
        item_evals,
        shard=shard,
        min_similarity=min_similarity,
        top_per_record=top_per_record,
        stage1_pairs=_stage1_pair_set(stage1_pairs_dir, shard),
    )
    if not candidates.empty:
        write_frame(candidates, prefix_join(output, f"candidates/{stem}.parquet"))
    stats = {
        "shard": shard,
        "records": len(records),
        "chunks": len(chunks),
        "candidates": len(candidates),
        "candidate_records": int(candidates["record"].nunique()) if not candidates.empty else 0,
    }
    stats_path.write_text(json.dumps(stats))
    logger.info("retrieved %s", stats)


def run_retrieve(
    *,
    shards: Sequence[str],
    item_embeddings_dir: str,
    output: str,
    part: int,
    parts: int,
    model_name: str = EMBED_MODEL,
    min_similarity: float = RETRIEVE_MIN_SIM,
    top_per_record: int = TOP_PER_RECORD,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    strategy: ChunkStrategy = ChunkStrategy.UNIFORM,
    stage1_pairs_dir: str | None = None,
) -> None:
    """Retrieve semantic candidates for ``shards[part::parts]`` into ``<output>/candidates/<stem>.parquet``."""
    import torch  # noqa: PLC0415

    encoder = _DenseEncoder.load(model_name)
    dtype = torch.float16 if encoder.device == "cuda" else torch.float32
    with StoragePath(prefix_join(item_embeddings_dir, "items.npy")).open("rb") as source:
        item_vectors = torch.from_numpy(np.load(source)).to(device=encoder.device, dtype=dtype)
    items = read_frame(prefix_join(item_embeddings_dir, "items.parquet"), ["id", "eval"])
    item_ids = items["id"].to_numpy(object)
    item_evals = items["eval"].to_numpy(object)

    for shard in shards[part::parts]:
        _retrieve_shard(
            shard,
            encoder=encoder,
            item_vectors=item_vectors,
            item_ids=item_ids,
            item_evals=item_evals,
            output=output,
            min_similarity=min_similarity,
            top_per_record=top_per_record,
            max_chunks=max_chunks,
            strategy=strategy,
            stage1_pairs_dir=stage1_pairs_dir,
        )


def run_score_and_gate(
    *,
    candidates_dir: str,
    items_dir: str,
    output: str,
    score_gate: float = JUDGE_SCORE_GATE,
    sim_gate: float = JUDGE_SIM_GATE,
    batches: int = DEFAULT_JUDGE_BATCHES,
    device: str = DEFAULT_DEVICE,
) -> None:
    """Score retrieved candidates with production ``decon_models()`` and emit judge batches for gated pairs."""
    files = parquet_files(prefix_join(candidates_dir, "candidates"))
    if not files:
        logger.info("no semantic candidate files under %s", candidates_dir)
        return
    pairs = pd.concat([read_frame(path) for path in files], ignore_index=True)
    score_fn = decon_models().load(items_dir, device)
    pairs["score"] = score_fn(pairs)
    write_frame(pairs, prefix_join(output, "scored.parquet"))
    gated = gate_for_judging(pairs, score_gate=score_gate, sim_gate=sim_gate)
    if gated.empty:
        logger.info("scored %d pairs; 0 passed judge gate (score>=%.2f or sim>=%.2f)", len(pairs), score_gate, sim_gate)
        return
    texts = item_texts(items_dir)
    for field in ("question", "choices", "answer", "passage"):
        gated[field] = [getattr(texts[item], field) for item in gated["item"]]
    gated["path"] = gated["shard"]
    write_batches(gated, prefix_join(output, "judge_tasks"), max(1, min(batches, len(gated))))
    logger.info(
        "scored %d pairs; gated %d records for judging (%s)",
        len(pairs),
        len(gated),
        gated["stratum"].value_counts().to_dict(),
    )


def run_merge_judged(
    *,
    pairs_path: str,
    labels_dir: str,
    output: str,
    judges: Sequence[str] = JUDGE_MODELS,
) -> None:
    """Merge dual-judge labels into confirmed semantic removals."""
    pairs = read_frame(pairs_path)
    removals = merge_judged_removals(pairs, labels_dir, judges=judges)
    write_frame(removals, prefix_join(output, "removals.parquet"))
    summary = {
        "judged_pairs": len(pairs),
        "confirmed_removals": len(removals),
        "by_stratum": removals["stratum"].value_counts().to_dict() if not removals.empty else {},
    }
    StoragePath(prefix_join(output, "summary.json")).write_text(json.dumps(summary, indent=2))
    logger.info("merged semantic removals: %s", summary)


def _resolve_shards(input_dir: str | None, shards_json: str | None) -> list[str]:
    if bool(input_dir) == bool(shards_json):
        raise ValueError("specify exactly one of --input-dir or --shards")
    if shards_json:
        return list(json.loads(StoragePath(shards_json).read_text()))
    assert input_dir is not None
    return parquet_files(input_dir, "**/*.parquet")


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_items = sub.add_parser("embed-items", help="embed the eval item table with BAAI/bge-m3")
    p_items.add_argument("--items", required=True, help="item table directory (items/*.parquet)")
    p_items.add_argument("--output", required=True)
    p_items.add_argument("--model", default=EMBED_MODEL)

    p_ret = sub.add_parser("retrieve", help="embed record chunks and retrieve top-k semantic candidates")
    p_ret.add_argument("--input-dir", default=None, help="normalized outputs/main directory")
    p_ret.add_argument("--shards", default=None, help="JSON list of normalized shard paths")
    p_ret.add_argument("--item-embeddings", required=True, help="embed-items output directory")
    p_ret.add_argument("--output", required=True)
    p_ret.add_argument("--part", type=int, default=0)
    p_ret.add_argument("--parts", type=int, default=1)
    p_ret.add_argument("--model", default=EMBED_MODEL)
    p_ret.add_argument("--min-sim", type=float, default=RETRIEVE_MIN_SIM)
    p_ret.add_argument("--top-per-record", type=int, default=TOP_PER_RECORD)
    p_ret.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS)
    p_ret.add_argument(
        "--chunk-strategy",
        type=ChunkStrategy,
        choices=tuple(ChunkStrategy),
        default=ChunkStrategy.UNIFORM,
        help="how to select chunks when a record exceeds --max-chunks (prefix for SFT prompts)",
    )
    p_ret.add_argument(
        "--stage1-pairs-dir", default=None, help="optional stage-1 pairs dir to exclude already-seen pairs"
    )

    p_score = sub.add_parser("score-and-gate", help="score retrieved candidates with stage 2 and write judge batches")
    p_score.add_argument("--candidates", required=True, help="retrieve output directory")
    p_score.add_argument("--items", required=True, help="item table directory (items/*.parquet)")
    p_score.add_argument("--output", required=True)
    p_score.add_argument("--score-gate", type=float, default=JUDGE_SCORE_GATE)
    p_score.add_argument("--sim-gate", type=float, default=JUDGE_SIM_GATE)
    p_score.add_argument("--batches", type=int, default=DEFAULT_JUDGE_BATCHES)
    p_score.add_argument("--device", default=DEFAULT_DEVICE, choices=("cuda", "cpu"))

    p_merge = sub.add_parser("merge-judged", help="merge dual-judge labels into confirmed semantic removals")
    p_merge.add_argument("--pairs", required=True, help="judge_tasks/pairs.parquet")
    p_merge.add_argument("--labels", required=True, help="judge.py output directory")
    p_merge.add_argument("--output", required=True)
    p_merge.add_argument("--judges", nargs="+", default=list(JUDGE_MODELS))

    args = parser.parse_args()
    if args.mode == "embed-items":
        run_embed_items(args.items, args.output, args.model)
    elif args.mode == "retrieve":
        run_retrieve(
            shards=_resolve_shards(args.input_dir, args.shards),
            item_embeddings_dir=args.item_embeddings,
            output=args.output,
            part=args.part,
            parts=args.parts,
            model_name=args.model,
            min_similarity=args.min_sim,
            top_per_record=args.top_per_record,
            max_chunks=args.max_chunks,
            strategy=args.chunk_strategy,
            stage1_pairs_dir=args.stage1_pairs_dir,
        )
    elif args.mode == "score-and-gate":
        run_score_and_gate(
            candidates_dir=args.candidates,
            items_dir=args.items,
            output=args.output,
            score_gate=args.score_gate,
            sim_gate=args.sim_gate,
            batches=args.batches,
            device=args.device,
        )
    else:
        run_merge_judged(pairs_path=args.pairs, labels_dir=args.labels, output=args.output, judges=args.judges)


if __name__ == "__main__":
    main()
