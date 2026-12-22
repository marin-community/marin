# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build one document-length band of one hero source into a flat Levanter cache.

The hero tokenization stores each source as parquet shards with ``id`` and ``input_ids``
columns, one row per record. A record longer than the tokenizer's per-row cap is written as
several adjacent rows sharing an ``id``. This builder joins those rows back into documents,
keeps only documents inside the requested band, optionally keeps a deterministic
``1/modulus`` sample of them, and writes the result as a Levanter cache that
[LengthBandDatasetComponent][levanter.data.text.datasets.LengthBandDatasetComponent] (or a
plain mixture component) can read.

Sampling is by ``sha256(id) % modulus``, so a slice is reproducible and independent of shard
order. Documents are never truncated: a document inside the band is written whole.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.tokenizers import TokenizerBackend
from marin.processing.tokenize.store_builder import build_from_datasets, write_stats_json
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.lce_mix_natural.mix import (
    BAND_LOWER_BOUNDS,
    BAND_NAMES,
    BAND_TARGETS_TOKENS,
    CODE_SOURCES,
    LONGMINO_BANDS,
    PROSE_SOURCES,
    band_cache_dir,
    tokenized_cache,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

WORKER = ResourceConfig(ram="32g", disk="20g")
RECORD_BATCH = 512
DEFAULT_SAMPLED_STATS = "s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/sources/sources.json"
# Measured Longmino supply per band, so the plan knows which A bands the buckets already cover.
LONGMINO_BAND_SUPPLY = {1: 48.7e9, 2: 35.4e9, 3: 19.7e9 + 13.0e9 + 11.3e9}
REPLAY_TARGET_TOKENS = max(BAND_TARGETS_TOKENS["D"])


def documents_from_rows(rows: list[tuple[str, list[int]]]) -> list[tuple[str, np.ndarray]]:
    """Join adjacent same-id chunk rows into whole documents.

    Chunk rows of one document are adjacent inside a shard. A repeated id that appears in a
    later, non-adjacent position means the shard is not grouped by document, which makes
    document lengths wrong; that fails the build instead of silently splitting the document.
    """
    documents: list[tuple[str, list[int]]] = []
    seen: set[str] = set()
    for document_id, tokens in rows:
        if documents and documents[-1][0] == document_id:
            documents[-1][1].extend(tokens)
            continue
        if document_id in seen:
            raise ValueError(f"Document {document_id} reappears after other documents; shard is not id-grouped")
        seen.add(document_id)
        documents.append((document_id, list(tokens)))
    return [(document_id, np.asarray(tokens, dtype=np.int32)) for document_id, tokens in documents]


def kept(document_id: str, *, modulus: int) -> bool:
    """Whether this document is in the deterministic hash slice."""
    if modulus > 1:
        digest = hashlib.sha256(document_id.encode("utf-8")).digest()
        if int.from_bytes(digest[:8], "big") % modulus:
            return False
    return True


def read_band(shard: str, *, lower: int, upper: int | None, modulus: int) -> list[dict]:
    """Rows of one shard that survive the band and the hash slice."""
    rows: list[tuple[str, list[int]]] = []
    with StoragePath(shard).open("rb") as handle:
        parquet = pq.ParquetFile(handle)
        for batch in parquet.iter_batches(batch_size=RECORD_BATCH, columns=["id", "input_ids"]):
            rows.extend(zip(batch.column("id").to_pylist(), batch.column("input_ids").to_pylist(), strict=True))
    records = []
    for document_id, tokens in documents_from_rows(rows):
        length = len(tokens)
        if length <= lower or (upper is not None and length > upper):
            continue
        if not kept(document_id, modulus=modulus):
            continue
        records.append({"input_ids": tokens})
    return records


def build(
    *,
    shards: list[str],
    output: str,
    lower: int,
    upper: int | None,
    modulus: int,
    max_workers: int,
) -> dict:
    """Write the band cache and its statistics; no tokens leave the region."""
    ds = Dataset.from_list(shards).flat_map(
        lambda shard, lo=lower, hi=upper, mod=modulus: read_band(shard, lower=lo, upper=hi, modulus=mod)
    )
    ctx = ZephyrContext(resources=WORKER, max_workers=min(max_workers, len(shards)), name="band-cache")
    ctx.put("tokenizer_name", marin_tokenizer)
    ctx.put("tokenizer_backend", TokenizerBackend.HF)
    ledger = build_from_datasets(ctx=ctx, dataset=ds, output_path=prefix_join(output, "train"), batch_size=None)
    stats_path, _ = write_stats_json(prefix_join(output, "train"), ledger)
    return {
        "output": output,
        "rows": ledger.total_num_rows,
        "stats": stats_path,
        "lower": lower,
        "upper": upper,
        "modulus": modulus,
        "shards": len(shards),
    }


def source_band_estimates(sampled: dict) -> dict[str, dict[int, float]]:
    """Per-source band supply from the sampled inventory, in tokens.

    Keys of ``estimated_tokens_above`` arrive as strings; the four thresholds are the band
    boundaries, so each band is a difference of two adjacent entries and the last band is the
    256k entry. Short replay supply is everything at or below the first boundary.
    """
    estimates: dict[str, dict[int, float]] = {}
    for source, row in sampled.items():
        if row.get("status") != "sampled":
            continue
        above = {int(threshold): float(value) for threshold, value in row["estimated_tokens_above"].items()}
        total = float(row["estimated_total_tokens"])
        bands = {}
        for band, lower in enumerate(BAND_LOWER_BOUNDS):
            upper = BAND_LOWER_BOUNDS[band + 1] if band + 1 < len(BAND_LOWER_BOUNDS) else None
            bands[band] = max(0.0, above[lower] - (0.0 if upper is None else above[upper]))
        bands[-1] = max(0.0, total - above[BAND_LOWER_BOUNDS[0]])
        estimates[source] = bands
    return estimates


def _modulus(supply: float, allocation: float) -> int:
    if allocation <= 0 or supply <= 0:
        return 0
    return max(1, math.ceil(supply / allocation))


def plan_component(
    component: str,
    estimates: dict[str, dict[int, float]],
    *,
    paths: dict[str, str],
) -> list[dict]:
    """Build steps for one component: which source band to cut, how much, and where to write."""
    targets = BAND_TARGETS_TOKENS[component]
    hero = PROSE_SOURCES + CODE_SOURCES if component == "D" else (PROSE_SOURCES if component == "A" else CODE_SOURCES)
    steps: list[dict] = []
    if component in ("A", "B1"):
        for band in range(len(BAND_NAMES)):
            allocation = targets[band]
            if component == "A":
                allocation -= LONGMINO_BAND_SUPPLY.get(band, 0.0)
            supplies = {source: estimates.get(source, {}).get(band, 0.0) for source in hero}
            available = sum(supplies.values())
            if allocation <= 0 or available <= 0:
                continue
            for source, supply in supplies.items():
                modulus = _modulus(supply, allocation * supply / available if available else 0.0)
                if modulus == 0:
                    continue
                steps.append(
                    {
                        "source": source,
                        "band": band,
                        "lower": BAND_LOWER_BOUNDS[band],
                        "upper": BAND_LOWER_BOUNDS[band + 1] if band + 1 < len(BAND_LOWER_BOUNDS) else None,
                        "modulus": modulus,
                        "output": band_cache_dir(component, source, band).rsplit("/", 1)[0],
                        "source_dir": tokenized_cache(source, paths),
                    }
                )
        return steps

    if component == "D":
        supplies = {source: max(0.0, estimates.get(source, {}).get(-1, 0.0)) for source in hero}
        available = sum(supplies.values())
        if available <= 0:
            raise ValueError("No short-document supply for the replay component")
        for source, supply in supplies.items():
            modulus = _modulus(supply, REPLAY_TARGET_TOKENS * supply / available)
            if modulus == 0:
                continue
            steps.append(
                {
                    "source": source,
                    "band": 0,
                    "lower": -1,
                    "upper": BAND_LOWER_BOUNDS[0],
                    "modulus": modulus,
                    "output": band_cache_dir("D", source, 0).rsplit("/", 1)[0],
                    "source_dir": tokenized_cache(source, paths),
                }
            )
        return steps

    raise ValueError(f"Component {component} is not built from hero sources")


def run_plan(steps: list[dict], *, max_workers: int) -> list[dict]:
    results = []
    for step in steps:
        pattern = prefix_join(prefix_join(step["source_dir"], "train"), "*.parquet")
        shards = sorted(str(entry) for entry in StoragePath(pattern).glob())
        if not shards:
            logger.warning("No shards for %s; skipping", step["source"])
            continue
        summary = build(
            shards=shards,
            output=step["output"],
            lower=step["lower"],
            upper=step["upper"],
            modulus=step["modulus"],
            max_workers=max_workers,
        )
        logger.info("built %s", summary)
        results.append({**step, **summary})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="", help="hero tokenize cache root, relative to the prefix")
    parser.add_argument("--output", default="")
    parser.add_argument("--lower", type=int, default=32_768)
    parser.add_argument("--upper", type=int, default=0, help="0 means unbounded")
    parser.add_argument("--modulus", type=int, default=1)
    parser.add_argument("--max-shards", type=int, default=0, help="0 uses every shard")
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument("--plan", default="", help="component letter to build from the sampled inventory")
    parser.add_argument("--plan-index", type=int, default=0)
    parser.add_argument("--plan-count", type=int, default=1)
    parser.add_argument("--sampled-stats", default=DEFAULT_SAMPLED_STATS)
    args = parser.parse_args()

    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO)
    if args.plan:
        from experiments.lce_mix_natural.mix import _manifest_paths

        sampled = json.loads(StoragePath(args.sampled_stats).read_text())
        steps = plan_component(args.plan, source_band_estimates(sampled), paths=_manifest_paths())
        steps = [step for position, step in enumerate(steps) if position % args.plan_count == args.plan_index]
        logger.info("%d build steps for component %s", len(steps), args.plan)
        print(json.dumps({"plan": steps}, indent=2))
        print(json.dumps({"built": run_plan(steps, max_workers=args.max_workers)}, indent=2))
        return

    if not args.source_dir or not args.output:
        raise ValueError("--source-dir and --output are required outside the plan mode")
    root = args.source_dir if "://" in args.source_dir else prefix_join("s3://marin-us-east-02a/marin", args.source_dir)
    shards = sorted(str(entry) for entry in StoragePath(prefix_join(root, "train", "*.parquet")).glob())
    if args.max_shards:
        shards = shards[: args.max_shards]
    if not shards:
        raise FileNotFoundError(f"No tokenized shards under {root}/train")
    summary = build(
        shards=shards,
        output=args.output,
        lower=args.lower,
        upper=args.upper or None,
        modulus=args.modulus,
        max_workers=args.max_workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
