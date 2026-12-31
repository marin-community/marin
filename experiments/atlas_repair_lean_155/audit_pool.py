# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the ``#155`` Lean pool's frozen references in-region and write the verdict to object storage.

Job entry point: read the pool, recover every Lean row's frozen contract, compile
each reference with the pinned toolchain, and write one JSON report holding, per
key, the pool's static defects, the compile outcome and the first diagnostic.
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.atlas_repair_lean_155 import image_toolchain, pool_rows
from experiments.atlas_repair_lean_155.compile_references import compile_references, summarize

POOL_FILENAME = "seed_tasks.filtered.mode.graded.all.v7.parquet"
"""The pool file's name: the report names the object it audited, not only where it read it."""


def download(pool_uri: str, work: Path) -> Path:
    """Fetch the pool parquet into ``work`` once, and return its path."""
    local = work / POOL_FILENAME
    if not local.is_file():
        StoragePath(pool_uri).download_to(str(local))
    return local


def probe(args: argparse.Namespace) -> None:
    """Print the shape of the first ``--probe`` selected rows' columns, so a pool whose layout moved is diagnosable."""
    args.work.mkdir(parents=True, exist_ok=True)
    local = download(args.pool, args.work)
    parquet = pq.ParquetFile(local)
    print(json.dumps({"columns": parquet.schema_arrow.names}, sort_keys=True))
    remaining = args.probe
    for batch in parquet.iter_batches(batch_size=pool_rows.BATCH_ROWS):
        for row in batch.to_pylist():
            if not pool_rows.is_lean_source(str(row["SOURCE"])):
                continue
            print(json.dumps({"shapes": {name: _shape(value) for name, value in row.items()}}, sort_keys=True))
            remaining -= 1
            if remaining <= 0:
                return


def shapes(args: argparse.Namespace) -> None:
    """Count, per Lean source, what its pool rows actually ship: a grader kind, a spec, verifier files.

    A pool row is the unit the ``#155`` runtime grades, so a row whose grader is
    ``kind: none`` cannot be graded at all, whatever its source's canonical TaskSpec holds.
    """
    args.work.mkdir(parents=True, exist_ok=True)
    local = download(args.pool, args.work)
    parquet = pq.ParquetFile(local)
    counts: dict[str, Counter] = {}
    examples: dict[str, set] = {}
    environments: dict[str, Counter] = {}
    for batch in parquet.iter_batches(batch_size=pool_rows.BATCH_ROWS):
        for row in batch.to_pylist():
            source = str(row["SOURCE"])
            if not pool_rows.is_lean_source(source):
                continue
            counts.setdefault(source, Counter()).update(
                {
                    "rows": 1,
                    "task_spec": bool(row.get("task_spec")),
                    "verifier_resources": bool(row.get(pool_rows.VERIFIER_RESOURCES_COLUMN)),
                    "environment": bool(row.get("ENVIRONMENT")),
                    f"grader:{pool_rows.grader_kind(row.get('GRADER'))}": 1,
                }
            )
            examples.setdefault(source, set()).add(str(row.get("GRADER"))[:200])
            environments.setdefault(source, Counter())[str(row.get("ENVIRONMENT"))] += 1
    print(json.dumps({"shapes": {source: dict(counts) for source, counts in counts.items()}}, sort_keys=True))
    print(
        json.dumps({"grader_examples": {source: sorted(values) for source, values in examples.items()}}, sort_keys=True)
    )
    print(
        json.dumps({"environments": {source: dict(counts) for source, counts in environments.items()}}, sort_keys=True)
    )


def example(args: argparse.Namespace) -> None:
    """Print the first row of each Lean source that carries a real grader, so a rebuild can copy its encoding."""
    args.work.mkdir(parents=True, exist_ok=True)
    local = download(args.pool, args.work)
    parquet = pq.ParquetFile(local)
    printed = set()
    for batch in parquet.iter_batches(batch_size=pool_rows.BATCH_ROWS):
        for row in batch.to_pylist():
            source = str(row["SOURCE"])
            if source in printed or not pool_rows.is_lean_source(source):
                continue
            if pool_rows.grader_kind(row.get("GRADER")) != "script":
                continue
            printed.add(source)
            print(json.dumps({source: {name: str(value)[:1500] for name, value in row.items()}}, sort_keys=True))


def _shape(value: object) -> dict:
    """What a pool column holds: its type and the first characters of its text or its items' keys."""
    if value is None:
        return {"type": "null"}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "length": len(value), "items": [_shape(value[0])] if value else []}
    if isinstance(value, dict):
        return {"type": "dict", "keys": sorted(value)[:12]}
    text = str(value)
    return {"type": type(value).__name__, "chars": len(text), "head": text[:300]}


def audit(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    local = download(args.pool, args.work)
    observed: Counter = Counter()
    rows = list(pool_rows.read_pool(str(local), observed=observed))
    if not rows:
        raise ValueError(f"the pool holds no {pool_rows.LEAN_SOURCES} rows; it holds {sorted(observed)}")
    if args.limit:
        rows = rows[: args.limit]
    contracts = {row.key: row.contract for row in rows if row.contract is not None}
    results = []
    toolchain = None
    if contracts and not args.no_compile:
        toolchain = image_toolchain.fetch(args.toolchain_root)
        image_toolchain.record(args.toolchain_root, toolchain)
        results = compile_references(contracts, str(toolchain.lean), toolchain.lean_path, args.jobs)
    by_source = summarize(results, {row.key: row.source for row in rows})
    outcomes = {result.key: result for result in results}
    diagnostics = {
        "with_task_spec": sum(1 for row in rows if row.spec_error is None and row.contract is not None),
        "spec_errors": dict(Counter(row.spec_error for row in rows if row.spec_error is not None).most_common(5)),
        "without_contract": sum(1 for row in rows if row.contract is None),
        "static_defects": dict(Counter(defect for row in rows for defect in row.defects).most_common()),
    }
    report = {
        "audited": {
            "pool": args.pool,
            "pool_filename": local.name,
            "rows": len(rows),
            "contracts": len(contracts),
            "lean": toolchain.version() if toolchain is not None else None,
            "mathlib": image_toolchain.MATHLIB_COMMIT,
            "compiled": bool(results),
        },
        "sources": sorted({row.source for row in rows}),
        "lean_sources_in_pool": dict(sorted(observed.items())),
        "diagnostics": diagnostics,
        "summary": by_source,
        "rows": [
            {
                **asdict(row),
                "outcome": outcomes[row.key].outcome if row.key in outcomes else None,
                "detail": outcomes[row.key].detail if row.key in outcomes else None,
                "identifier": outcomes[row.key].identifier if row.key in outcomes else None,
                "diagnosed_line": outcomes[row.key].line if row.key in outcomes else None,
                "seconds": outcomes[row.key].seconds if row.key in outcomes else None,
            }
            for row in rows
        ],
        "seconds": round(time.monotonic() - started, 1),
    }
    StoragePath(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "sources": report["sources"],
                "summary": by_source,
                "rows": len(rows),
                "contracts": len(contracts),
                "diagnostics": diagnostics,
            },
            sort_keys=True,
        )
    )
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--pool", default=pool_rows.POOL_URI)
    parser.add_argument("--out", help="object-storage URI for the audit JSON")
    parser.add_argument("--probe", type=int, help="print the shapes of the first N selected rows instead of auditing")
    parser.add_argument("--shapes", action="store_true", help="count, per source, what its pool rows ship")
    parser.add_argument(
        "--example", action="store_true", help="print one graded row per source, with its column encodings"
    )
    parser.add_argument("--install-toolchain", action="store_true", help="install and report the pinned toolchain")
    parser.add_argument("--work", type=Path, default=Path("/tmp/atlas-repair-lean-155"))
    parser.add_argument("--toolchain-root", type=Path, default=Path("/tmp/atlas-repair-lean-155/toolchain"))
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--limit", type=int, help="audit only the first N rows, for a dry run")
    parser.add_argument("--no-compile", action="store_true", help="recover the contracts without compiling them")
    args = parser.parse_args()
    if args.install_toolchain:
        toolchain = image_toolchain.fetch(args.toolchain_root)
        image_toolchain.record(args.toolchain_root, toolchain)
        print(json.dumps({"lean": toolchain.version(), "lean_path": toolchain.lean_path[:400]}))
        return
    if args.example:
        example(args)
        return
    if args.shapes:
        shapes(args)
        return
    if args.probe is not None:
        probe(args)
        return
    if args.out is None:
        parser.error("--out is required unless --probe is given")
    audit(args)


if __name__ == "__main__":
    main()
