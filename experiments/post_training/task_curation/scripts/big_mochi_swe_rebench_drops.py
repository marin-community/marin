# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the Big Mochi SWE-rebench drop list from the sealed source's admitted tasks.

Big Mochi task sets exclude every task in a `task_spec` drop list. Each task here failed the
never-solved audit's deciding test: its own reference solution scored 0 in all three runs
through the training grading path (or in one of three, with no parseable test output). The
builder reads the sealed cohort's admitted tasks, checks each dropped task's upstream source
row against this table, and writes a new version folder with a manifest. Version folders are
immutable: the script refuses to write into one that exists.

Run it on CoreWeave, where the drop lists live, as an Iris CPU job:

    python -m experiments.post_training.task_curation.scripts.big_mochi_swe_rebench_drops \
        --version 2026.12.16.1 --write
"""

import argparse
import io
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec

DROPS_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-swe-rebench-v1"
SEALED_TASKS = (
    "s3://marin-us-east-02a/marin/swe-rebench-v2-1-repaired-release-20261211-v1/2026.12.11.3/final/part-00000.parquet"
)
SEALED_TASK_COLUMN = "task_json"
TASK_COLUMN = "task_spec"
AUDIT = (
    "Big Mochi never-solved audit, swe-rebench-zero lane (2026-12-16): the task's own reference "
    "solution run through the training grading path"
)


@dataclass(frozen=True)
class SweRebenchDrop:
    task_id: str
    source_row: str
    reason: str
    evidence: str


SWE_REBENCH_DROPS = (
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-8a8c770577db3b7d4fb284a027c37bde88fe1470e4884f3b7f739da80e93beac",
        "data/train-00000-of-00006.parquet:3982",
        "required TestFilterParseTheSubjectFromFirstPosition never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-d67c2b1880aa8d482ba6786ec80ef449d5b2bd918c234edc1ab3810e8730ac4a",
        "data/train-00000-of-00006.parquet:877",
        "required TestMissingUserConfig never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-c024c4073253ab474d0be046dd7a69c494cf118746af11a39d04ad55b82d8365",
        "data/train-00003-of-00006.parquet:1333",
        "required TestNewAPI_Options never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-534719458151291354e7a96ff3627ab13f248a2872c02e05bb126a437646e783",
        "data/train-00001-of-00006.parquet:3009",
        "the grader's stdout overwrites test_output.log, losing the required TestEncode result; "
        "the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-53545d1a01201eb7925ce217fddef91af18ae3db82f997919758a6204c1a50ee",
        "data/train-00003-of-00006.parquet:1336",
        "required TestNewAPI_Options never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-438f4760fb63e4e869a081c57303f8b2892578694a05a6cf4ecc6bde6e59f236",
        "data/train-00004-of-00006.parquet:1195",
        "required TestListEventAuthorizations never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-70c986f04d0b69dfd6e74c218d39b7b1a5a3459cee79abbeffc29db35680ed4b",
        "data/train-00003-of-00006.parquet:1338",
        "required TestNewAPI_Options never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-8d4bf41d7f619a6842d3cbc88f009059b96bee9e4d361552746edc948352e368",
        "data/train-00005-of-00006.parquet:820",
        "required TestEqual never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-a2ea92a9c768d30ccdc5618004bea6714d92e89d0a6a3123bcf276dd08ab6134",
        "data/train-00001-of-00006.parquet:1552",
        "required TestBitFieldUnset never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-8fc966167120a449874cbf7c849cfd8ba8db61eed2ddd9591966c5f315e75661",
        "data/train-00001-of-00006.parquet:2802",
        "Maven cannot resolve artifacts offline; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-b82a47008011a69b950c0cb970f62bfdb5062af71b0b85a087c15bb79b874ab7",
        "data/train-00000-of-00006.parquet:3985",
        "required TestFilterParseTheSubjectFromFirstPosition never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-98dc1fa6444588cce237a0780a0f72f3bd902a79a9855b4a132b9c6774ba85f1",
        "data/train-00002-of-00006.parquet:1643",
        "required TestBindXML never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-45fe89775f8c54e7a975a07c729e9a368931038f8a5eeb1d0c3994bbd27f1585",
        "data/train-00004-of-00006.parquet:168",
        "cargo runs offline and cannot fetch crates; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-2eac84638a75785778ccf01d155721349460a49d8f35faf0394a42bca8c7714e",
        "data/train-00002-of-00006.parquet:2337",
        "required TestCanAppendCmd never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-2487a72d5115a453a0602ca161388000247c75f627c5d59cf3cf37b46d24d965",
        "data/train-00002-of-00006.parquet:2691",
        "required TestDialUDP never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-5f766689f637233b4632dc3f8b62f1f9fc24935587e1f4321ee64539fce0fc91",
        "data/train-00002-of-00006.parquet:1892",
        "required TestWatcherStartStop never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-940dbe8e3247cd19833bbd41524c5c20d17bae8d4cbead7bf5d35debe098d284",
        "data/train-00002-of-00006.parquet:2567",
        "required TestXDGConfigDirIsPrefferedFirst never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-67ab013c0caabb9c0fca9d5bb0de24749acbf4287c14d71fe102c9c6a14963f3",
        "data/train-00003-of-00006.parquet:1332",
        "required TestNewAPI_Options never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-ac9df24a1a4b546af6981f983c0314082b34b43f2bd7657a6773f4bcfd7f63c5",
        "data/train-00001-of-00006.parquet:2652",
        "required TestCatalogPage never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-a181dc4df76afcb209e8b4268576b8cbca2f0c0e4eccfcecdea7b5d1b3cea309",
        "data/train-00003-of-00006.parquet:1273",
        "two PASS_TO_PASS entries are log fragments, not test names; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-0185c87798fb848e165da767a1f78a79e155f4a661da163bd1abb6e2e4034c8b",
        "data/train-00001-of-00006.parquet:1639",
        "the reference scores 0 in one of three runs with no parseable test output",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-1f5d1f35597c31e5771fc4e361922d3a8c4027d9343be22c0e2865e57d11e690",
        "data/train-00002-of-00006.parquet:2520",
        "required TestXDGConfigDirIsPrefferedFirst never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-fcff0a5b7704d268504d72b7287bf0740dd899208dc5abaa325771c55e5aa58f",
        "data/train-00003-of-00006.parquet:92",
        "required getEnsAddress/getEnsName/getEnsProfile call a live ENS service; "
        "the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-b696c8fcf5593ab924401e963c2ad0c15c4888e503a0f6ef135e4a93906b0908",
        "data/train-00003-of-00006.parquet:91",
        "required getEnsAddress/getEnsName/getEnsProfile call a live ENS service; "
        "the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-db078361d919a3826cdc502102cc679f87b9037cf85d3de8bc55ed9084520506",
        "data/train-00000-of-00006.parquet:927",
        "required TestDuplicateDependencies never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-1e3acbf379f6d0d732517493a9c28ba8a07b2398f959f7e91fcba3f84b6a39d2",
        "data/train-00004-of-00006.parquet:3459",
        "required TestSafeIsNil/String never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-455a3e5758c9fd77f49c5837b4fa66640505c6f7f6e7e6c7201a4212a847454f",
        "data/train-00001-of-00006.parquet:2957",
        "required TestClientWithExperienceId never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-a34b3d8ce0e17a519e77cdc2a7e4a14a2d5e34fe3bcdcce7f63001b823d0d9f3",
        "data/train-00000-of-00006.parquet:2425",
        "required TestCache never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-9bb605025ffca41d3eeaab81cc8e5092018a3177e8bea46bb455cd6e5bb96ec7",
        "data/train-00001-of-00006.parquet:2977",
        "required TestGet never runs; the reference scores 0 in all three runs",
        AUDIT,
    ),
    SweRebenchDrop(
        "swe-rebench-v2-1-repaired-9a267bbd583713d6f46bcbba807dbc6cac1af753f9fa12c86f78ae24d944bc17",
        "data/train-00001-of-00006.parquet:696",
        "the reference scores 0 in one of three runs with no parseable test output",
        AUDIT,
    ),
)


def _task_id(task_json: str) -> str:
    return json.loads(task_json)["id"]


def drop_table(source: pa.Table) -> tuple[pa.Table, list[SweRebenchDrop]]:
    """The dropped tasks' admitted specs, after checking each one's upstream source row."""
    specs = dict(
        zip(
            (_task_id(document) for document in source.column(SEALED_TASK_COLUMN).to_pylist()),
            source.column(SEALED_TASK_COLUMN).to_pylist(),
            strict=True,
        )
    )
    missing = [drop.task_id for drop in SWE_REBENCH_DROPS if drop.task_id not in specs]
    if missing:
        raise ValueError(f"sealed source holds no task {missing}")
    for drop in SWE_REBENCH_DROPS:
        row = TaskSpec.model_validate_json(specs[drop.task_id]).source.row
        if row != drop.source_row:
            raise ValueError(f"{drop.task_id} is source row {row}, not {drop.source_row}")
    rows = pa.table({TASK_COLUMN: pa.array([specs[drop.task_id] for drop in SWE_REBENCH_DROPS], pa.string())})
    return rows, list(SWE_REBENCH_DROPS)


def _git_commit() -> str:
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=root.stdout.strip()
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", help="repository commit to record; defaults to `git rev-parse HEAD`")
    parser.add_argument("--write", action="store_true", help="write the new version; without it, only report")
    args = parser.parse_args()

    root = StoragePath(DROPS_ROOT)
    new_dir = root / args.version
    if new_dir.exists():
        raise FileExistsError(f"{new_dir} already exists")
    source = pq.read_table(io.BytesIO(StoragePath(SEALED_TASKS).read_bytes()), columns=[SEALED_TASK_COLUMN])
    table, added = drop_table(source)
    print(f"sealed tasks {source.num_rows} rows, dropping {len(added)}")
    print(f"new version {new_dir}: {table.num_rows} rows")
    if not args.write:
        return

    manifest = {
        "source": SEALED_TASKS,
        "source_rows": source.num_rows,
        "rows": table.num_rows,
        "builder": str(Path(__file__).relative_to(Path(__file__).resolve().parents[4])),
        "commit": args.commit or _git_commit(),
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
