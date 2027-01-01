# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the Automation Adapter Environments cohort with its input files materialized.

The canonical #155 release carries every task's prompt, image, grader and verifier resources, but
leaves ``resources.worker`` empty. The source packages keep their input files under
``tasks/<slug>/environment/`` and the rows declare them in ``ENVIRONMENT_FILES`` using relative
paths such as ``inputs/apps.py`` (the prompt reads ``/workspace/inputs/apps.py``). Task resources are
staged from ``/``, so the repair resolves each relative path against the task's working directory and
attaches the bytes as worker resources, preserving every other field of each TaskSpec.

The export keeps every base row, adds the ``task_sha256`` digest column ``import_canonical_prebuilt``
requires, and records its own receipt before an optional private upload.
"""

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.environment_files import (
    environment_file_resources,
    with_environment_resources,
)

BASE_REPO = "open-athena/seed155-harness-hub-automation-adapter-envs-repair-2fb25f65"
BASE_REVISION = "b09410a16c946969149e5f1b0e0a062ef562789d"
UPSTREAM_REPO = "harness-hub/automation-adapter-envs"
UPSTREAM_REVISION = "7e3c1fefe791bc43901d93fbd4a11d6d39d851b5"
NEW_REPO = "open-athena/seed155-harness-hub-automation-adapter-envs-repaired-20270101-v1"
REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
TASK_PREFIX = "harness_hub_automation_adapter_envs:tasks/"
ROW_GROUP_ROWS = 5_000
OUTPUT_COLUMNS = (
    "task_id",
    "task_spec",
    "task_sha256",
    "source_id",
    "upstream_repo",
    "upstream_revision",
    "upstream_license",
    "repair_commit",
)


def hugging_face_token() -> str:
    """The token the private base release and repaired upload need, under its secret key names."""
    for name in ("HF_RESTRICTED_WRITE_TOKEN", "HF_TOKEN"):
        value = get_secret(name)
        if value:
            os.environ["HF_TOKEN"] = value
            return value
    raise RuntimeError("no Hugging Face token among HF_RESTRICTED_WRITE_TOKEN, HF_TOKEN")


def task_slug(task_id: str) -> str:
    """The upstream ``tasks/<slug>`` package name for a canonical cohort task id."""
    if not task_id.startswith(TASK_PREFIX):
        raise ValueError(f"Task id is outside the automation-adapter cohort: {task_id!r}")
    slug = task_id[len(TASK_PREFIX) :]
    if not slug or "/" in slug or slug in {".", ".."}:
        raise ValueError(f"Invalid automation-adapter task id: {task_id!r}")
    return slug


def serializer(sample: str) -> Callable[[dict[str, Any]], str]:
    """The text serializer the base release uses, proven on its own first spec."""
    for ensure_ascii in (False, True):
        options: dict[str, Any] = {"separators": (",", ":"), "ensure_ascii": ensure_ascii}
        if json.dumps(json.loads(sample), **options) == sample:
            return lambda spec: json.dumps(spec, **options)
    raise ValueError("the base release serializes specs in a form this build does not mirror")


def repaired_spec(text: str, files: Mapping[str, bytes], serialize: Callable[[dict[str, Any]], str]) -> str:
    """One base row's spec with its environment files attached under the task working directory."""
    task = TaskSpec.model_validate_json(text)
    workdir = task.environment_requirements.working_directory
    resources = environment_file_resources(files, workdir)
    repaired = with_environment_resources(task, resources)
    document = json.loads(text)
    resource_groups = dict(document.get("resources") or {})
    resource_groups["worker"] = [resource.model_dump(mode="json") for resource in repaired.resources.worker]
    document["resources"] = resource_groups
    payload = serialize(document)
    validated = TaskSpec.model_validate_json(payload)
    if validated.resources.worker != repaired.resources.worker:
        raise ValueError("repaired TaskSpec did not preserve its worker resources")
    return payload


def batches(parquet: pq.ParquetFile) -> Iterator[dict[str, list[Any]]]:
    for batch in parquet.iter_batches(batch_size=ROW_GROUP_ROWS):
        yield {name: batch.column(name).to_pylist() for name in batch.schema.names}


class UpstreamEnvironmentFiles:
    """Lazy reader of each package's ``environment/`` files from the pinned upstream repository."""

    def __init__(self, token: str) -> None:
        self._api = HfApi(token=token)
        self._token = token
        entries = self._api.list_repo_tree(
            UPSTREAM_REPO, revision=UPSTREAM_REVISION, repo_type="dataset", recursive=True
        )
        self._paths: dict[str, list[str]] = {}
        for entry in entries:
            if not isinstance(entry, RepoFile):
                continue
            prefix = "tasks/"
            if not entry.path.startswith(prefix) or "/environment/" not in entry.path:
                continue
            remainder = entry.path[len(prefix) :]
            slug, _, relative = remainder.partition("/environment/")
            if slug and relative:
                self._paths.setdefault(slug, []).append(relative)

    def files(self, slug: str) -> dict[str, bytes]:
        if slug not in self._paths:
            raise KeyError(f"Pinned upstream package has no environment files: {slug}")
        files = {}
        for relative in sorted(self._paths[slug]):
            path = f"tasks/{slug}/environment/{relative}"
            local = hf_hub_download(
                UPSTREAM_REPO, path, repo_type="dataset", revision=UPSTREAM_REVISION, token=self._token
            )
            files[relative] = Path(local).read_bytes()
        return files


def readme(rows: int, parquet_sha256: str, files_added: int, upstream_bytes: int) -> str:
    return (
        "---\nlicense: cc-by-4.0\n---\n\n"
        "# Automation Adapter Environments (repaired environment files)\n\n"
        "The #155 canonical TaskSpecs for harness-hub/automation-adapter-envs with each task's input\n"
        "files materialized as worker resources. The source packages ship the files under\n"
        "`environment/`; the base release left `resources.worker` empty even though prompts read them\n"
        "at `/workspace/inputs/`. Relative paths are now resolved under the task working directory.\n\n"
        f"Upstream source and pinned revision: https://huggingface.co/datasets/{UPSTREAM_REPO}/tree/{UPSTREAM_REVISION}\n"
        f"Base release: {BASE_REPO}@{BASE_REVISION}\n"
        f"Repair commit: {REPAIR_COMMIT}\n\n"
        f"Published tasks: {rows:,}.\n"
        f"Environment files attached: {files_added:,} ({upstream_bytes:,} bytes).\n"
        f"Exported tasks.parquet SHA-256: {parquet_sha256}\n\n"
        "Upstream source license: cc-by-4.0\n"
    )


def build(
    *,
    limit: int | None,
    selected: frozenset[str],
    token: str,
) -> dict[str, Any]:
    base_path = hf_hub_download(
        repo_id=BASE_REPO, filename="tasks.parquet", revision=BASE_REVISION, repo_type="dataset", token=token
    )
    base = pq.ParquetFile(base_path)
    upstream = UpstreamEnvironmentFiles(token)
    scratch = Path(tempfile.mkdtemp(prefix="automation-adapter-release-"))
    target = scratch / "tasks.parquet"
    schema = pa.schema([(column, pa.string()) for column in OUTPUT_COLUMNS])
    compression = base.metadata.row_group(0).column(0).compression
    rows = 0
    files_added = 0
    upstream_bytes = 0
    serialize: Callable[[dict[str, Any]], str] | None = None
    with pq.ParquetWriter(target, schema, compression=compression) as writer:
        for columns in batches(base):
            if serialize is None:
                serialize = serializer(columns["task_spec"][0])
            indices = []
            for index, task_id in enumerate(columns["task_id"]):
                if selected and task_id not in selected:
                    continue
                indices.append(index)
            if limit is not None:
                indices = indices[: max(limit - rows, 0)]
            if not indices:
                if limit is not None and rows >= limit:
                    break
                continue
            specs = []
            for index in indices:
                task_id = columns["task_id"][index]
                files = upstream.files(task_slug(task_id))
                specs.append(repaired_spec(columns["task_spec"][index], files, serialize))
                files_added += len(files)
                upstream_bytes += sum(len(data) for data in files.values())
            defaults = {
                "source_id": BASE_REPO,
                "upstream_repo": UPSTREAM_REPO,
                "upstream_revision": UPSTREAM_REVISION,
                "upstream_license": "CC-BY-4.0",
                "repair_commit": REPAIR_COMMIT,
            }
            fields: dict[str, list[Any]] = {
                "task_id": [columns["task_id"][index] for index in indices],
                "task_spec": specs,
                "task_sha256": [hashlib.sha256(spec.encode()).hexdigest() for spec in specs],
            }
            for name in OUTPUT_COLUMNS:
                if name in fields:
                    continue
                if name in columns:
                    fields[name] = [columns[name][index] for index in indices]
                else:
                    fields[name] = [defaults[name]] * len(indices)
            writer.write_table(pa.table(fields, schema=schema))
            rows += len(indices)
            print(json.dumps({"event": "progress", "rows": rows}), flush=True)
            if limit is not None and rows >= limit:
                break
    parquet_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
    readme_text = readme(rows, parquet_sha256, files_added, upstream_bytes)
    (scratch / "README.md").write_text(readme_text)
    receipt = {
        "repo": NEW_REPO,
        "rows": rows,
        "parquet_sha256": parquet_sha256,
        "readme_sha256": hashlib.sha256(readme_text.encode()).hexdigest(),
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REVISION,
        "files_added": files_added,
        "upstream_bytes": upstream_bytes,
        "scratch": str(scratch),
    }
    print(json.dumps({"event": "built", **receipt}), flush=True)
    return receipt


def upload(receipt: dict[str, Any], token: str) -> dict[str, Any]:
    api = HfApi(token=token)
    api.create_repo(repo_id=NEW_REPO, repo_type="dataset", private=True, exist_ok=True)
    scratch = Path(receipt["scratch"])
    base_files = []
    for name in (".gitattributes", "LICENSE"):
        local = hf_hub_download(
            repo_id=BASE_REPO, filename=name, revision=BASE_REVISION, repo_type="dataset", token=token
        )
        base_files.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=local))
    api.create_commit(
        repo_id=NEW_REPO,
        repo_type="dataset",
        operations=[
            *base_files,
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(scratch / "README.md")),
        ],
        commit_message="Publish the Automation Adapter Environments repaired card",
    )
    api.create_commit(
        repo_id=NEW_REPO,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo="tasks.parquet", path_or_fileobj=str(scratch / "tasks.parquet")),
        ],
        commit_message="Publish the repaired Automation Adapter Environments TaskSpecs",
    )
    info = api.repo_info(repo_id=NEW_REPO, repo_type="dataset", revision="main")
    published = {**receipt, "revision": info.sha, "private": info.private}
    print(json.dumps({"event": "uploaded", **published}), flush=True)
    return published


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", default="", help="Optional S3/local path for the build receipt JSON")
    parser.add_argument("--limit", type=int, default=None, help="Build only the first rows, for a dry run")
    parser.add_argument("--task", action="append", default=[], help="Build only these task ids")
    parser.add_argument("--upload", action="store_true", help="Publish the repaired release privately")
    args = parser.parse_args()
    token = hugging_face_token()
    receipt = build(limit=args.limit, selected=frozenset(args.task), token=token)
    if args.upload:
        receipt = upload(receipt, token)
    if args.receipt:
        StoragePath(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
