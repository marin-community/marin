# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a Big Mochi Taskforge drop list from the reviewed drops below.

Big Mochi task sets exclude every task in a `task_spec` drop list. This script reads each task in
`TASKFORGE_DROPS` from the curated Taskforge source that Big Mochi selects from, checks that its
prompt contains the text the review quoted, and writes the specs with a manifest to a new version
folder. With `--base-version` it keeps that version's rows and adds only the drops it lacks.
Version folders are immutable: the script refuses to write into one that exists.

Run it on CoreWeave, where the drop lists live, as an Iris CPU job:

    python -m experiments.post_training.task_curation.scripts.big_mochi_taskforge_drops \
        --new-version 2026.12.16.1 --write
"""

import argparse
import io
import json
from dataclasses import dataclass

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.scripts.big_mochi_drop_lists import (
    append_specs,
    dropped_ids,
    empty_drop_list,
    read_drop_list,
    write_drop_version,
)
from experiments.post_training.task_curation.selection import TASK_JSON_COLUMN

DROPS_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-taskforge"
CURATED_SOURCES = {
    "forge-main-remainder-20261207": (
        "s3://marin-us-east-02a/marin/data/rl/forge-main-remainder-20261207-d2a93183056c4272/2026.10.12.1"
    ),
}
ROUND_25 = "https://github.com/marin-community/marin/pull/13234#issuecomment-7756622097"


@dataclass(frozen=True)
class TaskforgeDrop:
    task_id: str
    source: str
    prompt_marker: str
    reason: str
    evidence: str


TASKFORGE_DROPS = (
    TaskforgeDrop(
        "forge-main-remainder-20261207-edc5b52725fd54a0c170f16a6550d5e68907798e42d4d81394af1e48bec307d2",
        "forge-main-remainder-20261207",
        "evap_rate_per_day",
        "verifier and prompt disagree: the prompt removes degraded mass before evaporation, "
        "the verifier and reference evaporate from the wet mass at the start of the day",
        ROUND_25,
    ),
    TaskforgeDrop(
        "forge-main-remainder-20261207-591fa4148f768a54c1c7f2e533a5d36081c7f24f6b9e78eeba6c8eb6fc92c482",
        "forge-main-remainder-20261207",
        "/brief.md",
        "wrong path: the prompt names /brief.md, the file is staged in /workspace",
        ROUND_25,
    ),
)


def _prompt(task: dict) -> str:
    return "\n".join(
        event["content"] for event in task["context"]["events"] if event.get("role") == "user" and "content" in event
    )


def drop_specs(curated: dict[str, str], drops: tuple[TaskforgeDrop, ...]) -> list[str]:
    """Return the curated spec of each drop, after checking its prompt contains the quoted text."""
    specs = []
    for drop in drops:
        spec = curated[drop.task_id]
        if drop.prompt_marker not in _prompt(json.loads(spec)):
            raise ValueError(f"{drop.task_id}: prompt does not contain {drop.prompt_marker!r}")
        specs.append(spec)
    return specs


def _curated_specs(root: str, task_ids: set[str]) -> dict[str, str]:
    specs = {}
    for path in sorted((StoragePath(root) / "final" / "*.parquet").glob(), key=str):
        for spec in pq.read_table(io.BytesIO(path.read_bytes()), columns=[TASK_JSON_COLUMN]).column(0).to_pylist():
            task_id = json.loads(spec)["id"]
            if task_id in task_ids:
                specs[task_id] = spec
    missing = task_ids - specs.keys()
    if missing:
        raise ValueError(f"{root} lacks {sorted(missing)}")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-version", help="existing version whose rows the new version keeps")
    parser.add_argument("--new-version", required=True)
    parser.add_argument("--commit", help="repository commit to record; defaults to `git rev-parse HEAD`")
    parser.add_argument("--write", action="store_true", help="write the new version; without it, only report")
    args = parser.parse_args()

    root = StoragePath(DROPS_ROOT)
    new_dir = root / args.new_version
    if new_dir.exists():
        raise FileExistsError(f"{new_dir} already exists")
    base_dir = root / args.base_version if args.base_version else None
    base = empty_drop_list() if base_dir is None else read_drop_list(base_dir)
    base_ids = dropped_ids(base)
    added = [drop for drop in TASKFORGE_DROPS if drop.task_id not in base_ids]
    curated: dict[str, str] = {}
    for source in sorted({drop.source for drop in added}):
        ids = {drop.task_id for drop in added if drop.source == source}
        curated |= _curated_specs(CURATED_SOURCES[source], ids)
    table = append_specs(base, drop_specs(curated, tuple(added)))
    already = sorted(base_ids & {drop.task_id for drop in TASKFORGE_DROPS})
    print(f"base {base.num_rows} rows, adding {len(added)}, already dropped {len(already)}: {already}")
    print(f"new version {new_dir}: {table.num_rows} rows")
    if not args.write:
        return

    write_drop_version(
        new_dir,
        table,
        base_dir=base_dir,
        base_rows=base.num_rows,
        builder="experiments/post_training/task_curation/scripts/big_mochi_taskforge_drops.py",
        commit=args.commit,
        details={
            "curated_sources": {drop.source: CURATED_SOURCES[drop.source] for drop in added},
            "already_dropped": already,
            "added": [{"task_id": d.task_id, "reason": d.reason, "evidence": d.evidence} for d in added],
        },
    )
    print(f"wrote {new_dir}")


if __name__ == "__main__":
    main()
