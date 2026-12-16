# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a Big Mochi TaskTrove calendar drop list from the reviewed drops below.

Big Mochi task sets exclude every task in a `task_spec` drop list. This script
reads the pinned TaskTrove calendar source, checks each drop's archive row, and
writes one `drops.parquet` version with a manifest. Version folders are
immutable: the script refuses to write into one that exists.

Run it on CoreWeave, where the source lives, as an Iris CPU job:

    python -m experiments.post_training.task_curation.scripts.big_mochi_if_calendar_drops \
        --new-version 2026.12.16.1 --write
"""

import argparse
import io
import json
import subprocess
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

DROPS_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-if_calendar"
SOURCE_ROOT = "s3://marin-us-east-02a/marin/data/rl/tasktrove-if_calendar-3f4ff05324635a13/2026.10.12.1"
SOURCE_ROW_PREFIX = "laion__nemotron-gym-instruction-following-calendar-v3/tasks.parquet:"
BUILDER = "experiments/post_training/task_curation/scripts/big_mochi_if_calendar_drops.py"


@dataclass(frozen=True)
class CalendarDrop:
    task_id: str
    source_row: str
    reason: str


CALENDAR_DROPS = (
    CalendarDrop(
        "tasktrove-if_calendar-5cc00f11275a19aca87d09ef90f460fe41016a5e8e3f8c1b7d894817d82d3390",
        "3736",
        "wrong reference: the user asks for the debrief (event 6) at 1:15 pm or later; "
        "the expected events put that constraint on event 2",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-cefefc0313ce51caf8cc7a1066b74d61e252b50517a20e1433868b875b339c56",
        "4720",
        "wrong reference: the expected event name follows a witness display typo "
        "(Problem-Techniques) instead of the user's Problem-Solving Techniques",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-de5292d4b6f57f9bd8ce822af78feedfc17dc1ffac375d8b382058d66308c268",
        "2662",
        "wrong reference: the expected event name drops 'Impact' from the user's "
        "Data Analytics Review: Program Impact Metrics",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-4c24b1e9bb2eadcc06bd0e22023b62037d2ef87cf5dda16ec320e30c7951752c",
        "4181",
        "under-specified: the expected name uses a non-breaking hyphen the user's "
        "Spanish-Speaking title does not state",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-67528a7dd051d5fcecee33c8bec8792b2e9a59a523604bab039bf7f68483e063",
        "3107",
        "under-specified: the expected name uses a non-breaking hyphen for last-mile",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-f2aa136725c3ec21171b40cbf65bbf449da93aa07619884875ecc6ecaf21d1c8",
        "5507",
        "under-specified: the expected name differs from the user's Animal-Control title "
        "in case and hyphen form",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-a82a3439a3e55c2f17a6aae5146facee96bad9d3709c842297b7c91ff9344d4e",
        "298",
        "under-specified: 'slot it into a 45-minute window' is read as a window, but the "
        "expected data keeps the 30-minute duration",
    ),
    CalendarDrop(
        "tasktrove-if_calendar-b4cd05d889b0bfdbe4774af575c55d42a659e3d2376fd83f17b8eb6a37695b9e",
        "4800",
        "under-specified: 'slot it into a 60-minute window' is read as a window, but the "
        "expected data keeps the 30-minute duration",
    ),
)


def _records(source_root: str) -> dict[str, tuple[str, str]]:
    """The `task_json` and source row of every calendar task, keyed by task id."""
    parts = sorted(StoragePath(f"{source_root}/final").ls(), key=str)
    out: dict[str, tuple[str, str]] = {}
    for part in parts:
        with part.open() as handle:
            table = pq.read_table(handle, columns=["task_id", "task_json", "source_row"])
        for task_id, task_json, source_row in zip(
            table.column("task_id").to_pylist(),
            table.column("task_json").to_pylist(),
            table.column("source_row").to_pylist(),
            strict=True,
        ):
            out[task_id] = (task_json, source_row)
    return out


def drop_table(records: dict[str, tuple[str, str]], drops: tuple[CalendarDrop, ...]) -> tuple[pa.Table, list[CalendarDrop]]:
    """The drop parquet and the drops it holds, refusing an absent or moved row."""
    added: list[CalendarDrop] = []
    specs: list[str] = []
    for drop in drops:
        entry = records.get(drop.task_id)
        if entry is None:
            raise ValueError(f"{drop.task_id} is not in the calendar source")
        task_json, source_row = entry
        expected = f"{SOURCE_ROW_PREFIX}{drop.source_row}"
        if source_row != expected:
            raise ValueError(f"{drop.task_id} is source row {source_row}, not {expected}")
        added.append(drop)
        specs.append(task_json)
    return pa.table({"task_spec": pa.array(specs, pa.string())}), added


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new-version", required=True)
    parser.add_argument("--source-root", default=SOURCE_ROOT)
    parser.add_argument("--root", default=DROPS_ROOT)
    parser.add_argument("--commit", help="repository commit to record; defaults to `git rev-parse HEAD`")
    parser.add_argument("--write", action="store_true", help="write the new version; without it, only report")
    args = parser.parse_args()

    new_dir = StoragePath(args.root) / args.new_version
    if new_dir.exists():
        raise FileExistsError(f"{new_dir} already exists")
    table, added = drop_table(_records(args.source_root), CALENDAR_DROPS)
    print(f"new version {new_dir}: {table.num_rows} rows")
    for drop in added:
        print(f"  {drop.task_id} row {drop.source_row}: {drop.reason}")
    if not args.write:
        return

    manifest = {
        "source": args.source_root,
        "rows": table.num_rows,
        "builder": BUILDER,
        "commit": args.commit or _git_commit(),
        "drops": [{"task_id": d.task_id, "source_row": d.source_row, "reason": d.reason} for d in added],
    }
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    (new_dir / "drops.parquet").write_bytes(buffer.getvalue())
    (new_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {new_dir}")


if __name__ == "__main__":
    main()
