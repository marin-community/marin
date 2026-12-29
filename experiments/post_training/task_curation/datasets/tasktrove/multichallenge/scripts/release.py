# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and publish the repaired TaskTrove MultiChallenge releases.

Runs as an in-region Iris CPU task. It reads the classification artifact written by
``multichallenge.scripts.classify``, re-converts every pinned archive row with the repaired converter, dedups
exact duplicates by public key, publishes one private ``open-athena`` dataset per config, reads the
artifact back and records a receipt beside the counts and the model checkpoint that produced them.

The published rows are canonical task specs, so the Atlas declaration can import the release without
re-running conversion (``import_canonical_prebuilt``).
"""

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from shellbox.machine import CommandSemantics
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, Source
from taskcompendium.pipeline.fingerprints import deduplication_key
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REPO, TASKTROVE_REVISION
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import unpack_task_binary
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.artifacts import RNO2A_ARTIFACT_ROOT
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.repair import TaskRepair
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.repaired import (
    ADVANCED_REPO,
    VANILLA_REPO,
)
from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.sources import (
    CONFIG,
    PIPELINE_NAMES,
    VANILLA_CONFIG,
    converter,
    task_material,
)
from experiments.post_training.task_curation.pipeline import planned_lock_url

CONFIGS = (CONFIG, VANILLA_CONFIG)
DEFAULT_CLASSIFICATIONS = f"{RNO2A_ARTIFACT_ROOT}/classifications.json"
RELEASE_REPOS = {CONFIG: ADVANCED_REPO, VANILLA_CONFIG: VANILLA_REPO}
"""The private release each config publishes to, named by the cohort declaration that reads it back."""
OUTPUT_COLUMNS = ("task_id", "path", "config", "task_spec", "task_sha256", "repair_action", "repair_pattern")
REPAIR_NOTE = (
    "Dropped the criteria the final user turn contradicts or cannot grade; discarded tasks that "
    "depend on absent history or keep too few criteria."
)


def hugging_face_token() -> str:
    """The write token the hf-write secret ref carries, under either key name."""
    for name in ("HF_RESTRICTED_WRITE_TOKEN", "HF_TOKEN"):
        value = get_secret(name)
        if value:
            return value
    raise RuntimeError("no Hugging Face token among HF_RESTRICTED_WRITE_TOKEN, HF_TOKEN")


def grader_context() -> ConversionContext:
    """The reply-only grader machine the pipeline records for this source, independent of region."""
    return ConversionContext(
        inputs={},
        grader_environment=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock=planned_lock_url(GRADER_PACKAGES)
        ),
    )


def repairs_for(config: str, artifact: dict[str, Any]) -> dict[str, TaskRepair]:
    tasks = artifact["configs"][config]["tasks"]
    return {path: TaskRepair.from_document(document) for path, document in tasks.items()}


def config_rows(config: str, token: str) -> list[dict[str, Any]]:
    local = hf_hub_download(
        repo_id=TASKTROVE_REPO,
        repo_type="dataset",
        filename=f"{config}/tasks.parquet",
        revision=TASKTROVE_REVISION,
        token=token,
    )
    return sorted(pq.read_table(local).to_pylist(), key=lambda row: row["path"])


def raw_row(config: str, prepared: dict[str, Any]) -> RawRow:
    """The row identity and provenance the legacy converter assigns, so kept ids are unchanged."""
    source = Source(
        dataset=TASKTROVE_REPO,
        revision=TASKTROVE_REVISION,
        row=prepared["path"],
        importer_revision="2",
    )
    return RawRow(id=f"{PIPELINE_NAMES[config]}-{canonical_sha256(source.model_dump())}", source=source, data=prepared)


@dataclass
class Build:
    rows: list[dict[str, Any]]
    stats: Counter[str]
    rejections: Counter[str]


def build_config(config: str, artifact: dict[str, Any], token: str) -> Build:
    repairs = repairs_for(config, artifact)
    convert = converter(config, repairs)
    context = grader_context()
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    stats: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    for row in config_rows(config, token):
        stats["input_rows"] += 1
        prepared = unpack_task_binary(row, None)
        material = task_material(prepared, config)
        if isinstance(material, ImportRejection):
            rejections[f"material:{material.reason}"] += 1
            continue
        repair = repairs.get(material.path)
        converted = convert(raw_row(config, prepared), context)
        if isinstance(converted, ImportRejection):
            rejections[converted.reason] += 1
            continue
        task = converted.task if isinstance(converted, NormalizedTask) else converted
        key = deduplication_key(task)
        if key in seen_keys:
            stats["duplicate_rows"] += 1
            rejections["duplicate_public_key"] += 1
            continue
        seen_keys.add(key)
        document = task.model_dump_json()
        rows.append(
            {
                "task_id": task.id,
                "path": prepared["path"],
                "config": config,
                "task_spec": document,
                "task_sha256": hashlib.sha256(document.encode()).hexdigest(),
                "repair_action": repair.action.value if repair is not None else "keep",
                "repair_pattern": repair.pattern.value if repair is not None else "",
            }
        )
        stats["published_rows"] += 1
        if repair is None:
            stats["kept_clean"] += 1
        else:
            stats["repaired"] += 1
    stats["discarded"] = rejections["discard_missing_history"] + rejections["discard_too_few_criteria"]
    print(f"[release] {config}: {dict(sorted(stats.items()))} rejections={dict(sorted(rejections.items()))}", flush=True)
    return Build(rows=rows, stats=stats, rejections=rejections)


def card(config: str, build: Build, parquet_sha256: str, artifact_sha256: str, model: dict[str, Any]) -> str:
    stats = build.stats
    return (
        "---\nlicense: apache-2.0\n---\n\n"
        "# MultiChallenge repaired release\n\n"
        f"TaskTrove source: `{config}` at `open-thoughts/TaskTrove@{TASKTROVE_REVISION}`, converted to\n"
        "canonical TaskSpec with the repaired checklist.\n\n"
        f"{REPAIR_NOTE}\n\n"
        f"Repair model: `{model['served']}` (`{model['repo']}@{model['revision']}`) served at\n"
        f"`{model['endpoint']}`. Classification artifact SHA-256: `{artifact_sha256}`.\n\n"
        f"Input archive rows: {stats['input_rows']:,}. Published tasks: {len(build.rows):,}.\n"
        f"Kept unchanged: {stats.get('kept_clean', 0):,}. Repaired (criteria dropped): "
        f"{stats.get('repaired', 0):,}. Discarded: {stats.get('discarded', 0):,}. "
        f"Exact duplicates removed: {stats.get('duplicate_rows', 0):,}.\n"
        f"Exported tasks.parquet SHA-256: `{parquet_sha256}`\n\n"
        "Upstream source license: apache-2.0\n"
    )


def publish(
    build: Build, config: str, artifact_sha256: str, model: dict[str, Any], token: str, upload: bool
) -> dict[str, Any]:
    repo = RELEASE_REPOS[config]
    scratch = Path(tempfile.mkdtemp(prefix="multichallenge-release-"))
    target = scratch / "tasks.parquet"
    schema = pa.schema([(column, pa.string()) for column in OUTPUT_COLUMNS])
    pq.write_table(pa.Table.from_pylist(build.rows, schema=schema), target)
    parquet_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    readme = card(config, build, parquet_sha256, artifact_sha256, model)
    (scratch / "README.md").write_text(readme)
    receipt: dict[str, Any] = {
        "repo": repo,
        "config": config,
        "rows": len(build.rows),
        "parquet_sha256": parquet_sha256,
        "readme_sha256": hashlib.sha256(readme.encode()).hexdigest(),
        "artifact_sha256": artifact_sha256,
        "stats": dict(sorted(build.stats.items())),
        "rejections": dict(sorted(build.rejections.items())),
        "model": {
            "served": model["served"],
            "repo": model["repo"],
            "revision": model["revision"],
            "endpoint": model["endpoint"],
        },
        "tasktrove": {"repo": TASKTROVE_REPO, "revision": TASKTROVE_REVISION},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not upload:
        receipt["scratch"] = str(scratch)
        return receipt
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
    api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(scratch / "README.md")),
            CommitOperationAdd(path_in_repo="tasks.parquet", path_or_fileobj=str(target)),
        ],
        commit_message="Publish the repaired MultiChallenge TaskSpecs",
    )
    info = api.repo_info(repo_id=repo, repo_type="dataset", revision="main")
    downloaded = hf_hub_download(
        repo_id=repo, filename="tasks.parquet", revision=info.sha, repo_type="dataset", token=token
    )
    remote_sha256 = hashlib.sha256(Path(downloaded).read_bytes()).hexdigest()
    if remote_sha256 != parquet_sha256:
        raise ValueError(f"{repo}@{info.sha} read-back differs from the uploaded file")
    receipt.update({"revision": info.sha, "private": info.private, "verified_sha256": remote_sha256})
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifications", default=DEFAULT_CLASSIFICATIONS)
    parser.add_argument("--config", choices=CONFIGS, action="append", help="Build only these configs.")
    parser.add_argument("--output", default=f"{RNO2A_ARTIFACT_ROOT}/release-receipt.json")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    token = hugging_face_token()
    encoded = StoragePath(args.classifications).read_text()
    artifact = json.loads(encoded)
    artifact_sha256 = hashlib.sha256(encoded.encode()).hexdigest()
    receipt: dict[str, Any] = {"artifact": args.classifications, "artifact_sha256": artifact_sha256, "releases": {}}
    for config in tuple(args.config) if args.config else CONFIGS:
        receipt["releases"][config] = publish(
            build_config(config, artifact, token), config, artifact_sha256, artifact["model"], token, args.upload
        )
        print(json.dumps({"event": "published", **receipt["releases"][config]}, sort_keys=True), flush=True)
    output = StoragePath(args.output)
    if output.exists():
        existing = json.loads(output.read_text())
        existing.setdefault("releases", {}).update(receipt["releases"])
        receipt = existing
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"receipt={args.output}", flush=True)
    print("RELEASE OK", flush=True)


if __name__ == "__main__":
    main()
