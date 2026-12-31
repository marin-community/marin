# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compile every statement file the ``#155`` Lean pool rows freeze, and write the verdict.

Job entry point: this is the pool-side half of the audit. It reads the pool rows'
own frozen statements, compiles each with the toolchain the grader image carries, and
writes one report with the outcome and the first diagnostic per key.
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.atlas_repair_lean_155 import image_toolchain, pool_rows
from experiments.atlas_repair_lean_155.pool_statements import compile_statements, identifiers, summarize

STATEMENT_HEAD = 200
"""Characters of a frozen statement kept in the report: enough to see which declaration it is."""


def statement_audit(args: argparse.Namespace) -> dict:
    started = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    local = args.work / "pool.parquet"
    if not local.is_file():
        StoragePath(args.pool).download_to(str(local))
    rows = list(pool_rows.read_pool(str(local)))
    statements = {row.key: row.statement for row in rows if row.statement is not None}
    toolchain = image_toolchain.ensure(args.toolchain_root)
    results = compile_statements(statements, str(toolchain.lean), toolchain.lean_path, args.jobs)
    outcomes = {result.key: result for result in results}
    report = {
        "audited": {
            "pool": args.pool,
            "rows": len(rows),
            "statements": len(statements),
            "lean": toolchain.version(),
            "mathlib": image_toolchain.MATHLIB_COMMIT,
        },
        "sources": sorted({row.source for row in rows}),
        "summary": summarize(results, {row.key: row.source for row in rows}),
        "identifiers": identifiers(results),
        "rows": [
            {
                **asdict(row),
                "statement_head": (row.statement or "")[:STATEMENT_HEAD],
                "outcome": outcomes[row.key].outcome if row.key in outcomes else None,
                "detail": outcomes[row.key].detail if row.key in outcomes else None,
                "identifier": outcomes[row.key].identifier if row.key in outcomes else None,
                "diagnosed_line": outcomes[row.key].line if row.key in outcomes else None,
            }
            for row in rows
        ],
        "seconds": round(time.monotonic() - started, 1),
    }
    StoragePath(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "identifiers": dict(Counter(report["identifiers"]).most_common(10)),
                "rows": len(rows),
                "statements": len(statements),
            },
            sort_keys=True,
        )
    )
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--pool", default=pool_rows.POOL_URI)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/atlas-repair-lean-155"))
    parser.add_argument("--toolchain-root", type=Path, default=Path("/tmp/atlas-repair-lean-155/toolchain"))
    parser.add_argument("--jobs", type=int, default=8)
    statement_audit(parser.parse_args())


if __name__ == "__main__":
    main()
