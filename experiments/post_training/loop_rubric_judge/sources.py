# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enumerate immutable HF archives and native, region-local retained traces."""

import gzip
import io
import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby

from finestore.reader import ReadView
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.buckets import filesystem_for

REPOSITORIES = {
    "105": ("open-athena/mochi-rl-105-loop-judge-rollouts", "c01d9abedc241360f49b20b2b91b81fef6748c25"),
    "115": ("open-athena/mochi-rl-115-closure-compiler-rollouts", "a3db4d57b18014e0e519488079de1597a88d6b88"),
}


@dataclass(frozen=True)
class NativeRun:
    series: str
    run: str
    records_uri: str
    hf_revision: str
    source_commit: str
    hf_manifest: str
    expected_attempts: int
    expected_conversations: int


def native_runs(token: str) -> Iterator[NativeRun]:
    """Use pinned HF export manifests as the inventory of native source snapshots."""
    api = HfApi(token=token)
    known_runs = set()
    for series, (repo, revision) in REPOSITORIES.items():
        for name in api.list_repo_files(repo, repo_type="dataset", revision=revision):
            if not name.endswith("/manifest.json") or "/judge-traces/" in name:
                continue
            path = hf_hub_download(repo, name, repo_type="dataset", revision=revision, token=token)
            with open(path) as source:
                manifest = json.load(source)
            root = manifest.get("source_records_root")
            if not root:
                continue
            tables = {table["table"]: table["row_count"] for table in manifest["tables"]}
            known_runs.add(name.removesuffix("/manifest.json"))
            yield NativeRun(
                series,
                name.removesuffix("/manifest.json"),
                root,
                revision,
                manifest["source_commit_token"],
                f"hf://datasets/{repo}@{revision}/{name}",
                tables.get("rollout_attempts", 0),
                tables.get("rollout_conversations", 0),
            )

    inventory_uri = "s3://marin-us-east-02a/marin/users/benfeuer/loop-rubric-judge/inventory/storage-02a.json"
    fs, inventory_key = filesystem_for(inventory_uri)
    inventory = json.loads(fs.cat(inventory_key))
    for root in (item["uri"] for group in inventory for item in group.get("data_roots", [])):
        if not root.endswith("/run-records"):
            continue
        run = (
            root.split("/checkpoints/mochi-rl/", 1)[1].removesuffix("/exports/run-records").removesuffix("/run-records")
        )
        if not run.startswith(("mochi-loop-judge-", "mochi-closure-compiler-", "mochi-combined-105-115-")):
            continue
        if run in known_runs:
            continue
        known_runs.add(run)
        view = ReadView(root)
        commit = view.token.commit_id if view.token else ""
        series = "115" if "closure-compiler" in run else "105"
        yield NativeRun(series, run, root, "", commit, "", 0, 0)


def native_episodes(run: NativeRun) -> Iterator[tuple[dict, list[dict], str]]:
    """Join native tables on both rollout_id and attempt_id at one FineStore commit."""
    view = ReadView.at(run.records_uri, run.source_commit) if run.source_commit else ReadView(run.records_uri)
    if "rollout_conversations" not in view.table_names():
        return
    columns = (
        "rollout_id",
        "attempt_id",
        "native_uid",
        "policy_step",
        "evaluation_step",
        "phase",
        "repetition_index",
        "stop_reason",
        "evaluation",
    )
    attempts = {
        (row["rollout_id"], row["attempt_id"]): row for row in view.iter_rows("rollout_attempts", columns=columns)
    }
    snapshot = view.token.commit_id if view.token else ""
    rows = view.iter_rows("rollout_conversations")
    for key, conversations in groupby(rows, key=lambda row: (row["rollout_id"], row["attempt_id"])):
        yield attempts[key], list(conversations), snapshot


def retained_records(uri: str) -> Iterator[tuple[str, dict]]:
    """Read the schema-v7 ZIP manifest and its gzipped JSON records."""
    fs, key = filesystem_for(uri)
    if uri.endswith(".json.gz"):
        yield "", json.loads(gzip.decompress(fs.cat(key)))
        return
    with zipfile.ZipFile(io.BytesIO(fs.cat(key))) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for entry in manifest["records"]:
            record = json.loads(gzip.decompress(archive.read(entry["entry"])))
            if record["record_id"] != entry["record_id"]:
                raise ValueError("retained archive record identity mismatch")
            yield entry["entry"], record
