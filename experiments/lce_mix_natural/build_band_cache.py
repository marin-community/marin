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

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.tokenizers import TokenizerBackend
from marin.processing.tokenize.store_builder import build_from_datasets, write_stats_json
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.lce_mix_natural.mix import (
    DEFAULT_SAMPLED_STATS,
    _manifest_paths,
    plan_component,
    source_band_estimates,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

WORKER = ResourceConfig(ram="32g", disk="20g")
RECORD_BATCH = 512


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
    shards = sorted(str(entry) for entry in StoragePath(prefix_join(prefix_join(root, "train"), "*.parquet")).glob())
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
