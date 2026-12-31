# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a Big Mochi Polaris drop list from a base version plus the reviewed drops below.

Big Mochi task sets exclude every task in a `task_spec` drop list. This script copies a base
version of the Polaris drop list, appends the task spec of each task in `POLARIS_DROPS` that the
base does not already drop, and writes the result with a manifest to a new version folder.
Version folders are immutable: the script refuses to write into one that exists.

Run it on CoreWeave, where the drop lists live, as an Iris CPU job:

    python -m experiments.post_training.task_curation.scripts.big_mochi_polaris_drops \
        --base-version 2026.12.14.13213646 --new-version 2026.12.15.2 --write
"""

import argparse
import io
import json
import subprocess
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

DROPS_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-polaris-v3"
POLARIS_RELEASE = "hf://datasets/open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1@23fab1d4c64766868cf93022566d7f90c61e57d4/tasks.parquet"
ROUND_21 = "https://github.com/marin-community/marin/pull/13234#issuecomment-7746547974"
ROUND_24 = "https://github.com/marin-community/marin/pull/13509#issuecomment-7750581136"


@dataclass(frozen=True)
class PolarisDrop:
    task_id: str
    source_row: str
    reason: str
    evidence: str


POLARIS_DROPS = (
    PolarisDrop(
        "polaris-53k-e24acbc51bb1152f1c012e3977953ef4350a50eb5de5cca5c9774037915455b9",
        "polaris-data-53K.jsonl:6772",
        "wrong reference: the smallest n is 100000, the reference is 3200000",
        ROUND_21,
    ),
    PolarisDrop(
        "polaris-53k-b3bbe85b718033557b376a9dae347433cb4edc5bfdbd42cd50442f032491aa82",
        "polaris-data-53K.jsonl:32070",
        "wrong reference: parity rules out 44, the answer is 43",
        ROUND_21,
    ),
    PolarisDrop(
        "polaris-53k-3a48a99e8ae9b15558b8386c6049cd5c1229201ade6a285f6546dfee8aa7b1c2",
        "polaris-data-53K.jsonl:3414",
        "wrong reference: 24 answers the 'at most half' variant, the text says 'at least half' (33)",
        ROUND_21,
    ),
    PolarisDrop(
        "polaris-53k-35ebc1c8040f20b2cc4a10d4a7a05e016852f4eb68f85655c3723509af00047e",
        "polaris-data-53K.jsonl:8033",
        "underdetermined: the text does not fix the area ratio",
        ROUND_21,
    ),
    PolarisDrop(
        "polaris-53k-0e3915fcd9c7a6fa6f6769113f99c66400798b731e4af5aa6d7274fc18896278",
        "polaris-data-53K.jsonl:24978",
        "no answer as stated: with x > 2 the function is unbounded (intended x < 2)",
        ROUND_21,
    ),
    PolarisDrop(
        "polaris-53k-51da4d0fc2456b844552a07259e9ba0c6dd39ccbf6bf95b5c9529b8cb2eabce9",
        "polaris-data-53K.jsonl:29621",
        "wrong reference: the fifth-largest divisor is N/8 = 251,750,000, the reference is N/16",
        ROUND_24,
    ),
    PolarisDrop(
        "polaris-53k-92180bd078f2bd950881db10664b1137cb5cdef1c6570fae382cd2c3a78e1225",
        "polaris-data-53K.jsonl:47920",
        "wrong reference: the task asks for an example, the reference 2 is the problem number",
        ROUND_24,
    ),
    PolarisDrop(
        "polaris-53k-ad465f621f7e7181eefb19fba10fc5cb8b176b6bcfc4c54597e2b56fa3822174",
        "polaris-data-53K.jsonl:38918",
        "leftover instruction: the text ends by asking for an English translation",
        ROUND_24,
    ),
    PolarisDrop(
        "polaris-53k-0bb6213b0855de71d601d7b4e06d0346df641c92ef5d07466cdb3d6d0b274154",
        "polaris-data-53K.jsonl:12476",
        "contradiction: the reference needs 5a + 2b = 0, so the equation is not quadratic",
        ROUND_24,
    ),
)


def _task_id(task_spec: str) -> str:
    return json.loads(task_spec)["id"]


def drop_table(base: pa.Table, release: pa.Table) -> tuple[pa.Table, list[PolarisDrop]]:
    """Return the base table plus the release spec of each drop it lacks, and those drops."""
    base_ids = {_task_id(spec) for spec in base.column("task_spec").to_pylist()}
    specs = dict(zip(release.column("id").to_pylist(), release.column("task_spec").to_pylist(), strict=True))
    added = [drop for drop in POLARIS_DROPS if drop.task_id not in base_ids]
    for drop in added:
        row = json.loads(specs[drop.task_id])["source"]["row"]
        if row != drop.source_row:
            raise ValueError(f"{drop.task_id} is release row {row}, not {drop.source_row}")
    new_rows = pa.table({"task_spec": pa.array([specs[drop.task_id] for drop in added], pa.string())})
    return pa.concat_tables([base, new_rows.cast(base.schema)]), added


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-version", required=True)
    parser.add_argument("--new-version", required=True)
    parser.add_argument("--commit", help="repository commit to record; defaults to `git rev-parse HEAD`")
    parser.add_argument("--write", action="store_true", help="write the new version; without it, only report")
    args = parser.parse_args()

    root = StoragePath(DROPS_ROOT)
    base_path = root / args.base_version / "drops.parquet"
    new_dir = root / args.new_version
    if new_dir.exists():
        raise FileExistsError(f"{new_dir} already exists")
    base = pq.read_table(io.BytesIO(base_path.read_bytes()))
    release = pq.read_table(io.BytesIO(StoragePath(POLARIS_RELEASE).read_bytes()), columns=["id", "task_spec"])
    table, added = drop_table(base, release)
    already = sorted({drop.task_id for drop in POLARIS_DROPS} - {drop.task_id for drop in added})
    print(f"base {base.num_rows} rows, adding {len(added)}, already dropped {len(already)}: {already}")
    print(f"new version {new_dir}: {table.num_rows} rows")
    if not args.write:
        return

    manifest = {
        "base": str(base_path),
        "base_rows": base.num_rows,
        "rows": table.num_rows,
        "builder": "experiments/post_training/task_curation/scripts/big_mochi_polaris_drops.py",
        "commit": args.commit or _git_commit(),
        "already_dropped": already,
        "added": [
            {"task_id": d.task_id, "source_row": d.source_row, "reason": d.reason, "evidence": d.evidence} for d in added
        ],
    }
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    (new_dir / "drops.parquet").write_bytes(buffer.getvalue())
    (new_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {new_dir}")


if __name__ == "__main__":
    main()
