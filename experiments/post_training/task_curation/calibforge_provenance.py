# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the CalibForge V1 population to its surviving public upstream pin.

The V1 terminal upstream (``smartie-continuation-20261016/calibforge``) is gone, so the
publication's license evidence cannot be refreshed against it. The coordinator's ruling
(2026-11-29): re-resolve the license against the surviving public pin — the original
third-party dataset the campaign repackaged — conditioned on a full-population
provenance match. Every task must map to the public pin by ID and by a content check on
its source fields (instruction, tests and data files); the mapping digest is the
evidence. A single unmapped or differing task fails the whole mapping: no partial
admission.
"""

import argparse
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.runtime.resources import resource_bytes

PIN_REPO = "AweAI-Team/CalibForge"
PIN_REVISION = "c2fae4c1f536461142b2a89a8b9423a8bc376088"
"""The surviving public CalibForge pin (third-party, CC BY 4.0) the mapping binds."""

FIXTURE_ARCHIVE = "setup_files/calibforge-fixtures.tar.gz"
"""The staged archive whose members are the task's data files."""

Fetch = Callable[[str], bytes]


def public_task_prefix(task_id: str) -> str:
    """The task's folder inside the public pin repository."""
    return task_id


def v1_instruction(task: TaskSpec) -> str:
    """The task's instruction: its first user message's content."""
    for event in task.context.events:
        if isinstance(event, TextMessage) and event.role == "user":
            return event.content
    raise ValueError(f"Task {task.id} carries no user instruction")


def v1_source_files(task: TaskSpec) -> dict[str, bytes]:
    """The V1 task's source fields at the public pin's layout.

    ``instruction.md`` from the task's instruction; ``tests/*`` from the verifier
    resources of the same relative name; ``environment/files/*`` from the fixture
    archive members, which the declared setup stages exactly as the public pin's
    environment files.
    """
    sources: dict[str, bytes] = {"instruction.md": v1_instruction(task).encode()}
    for resource in task.resources.verifier:
        sources[f"tests/{resource.path.removeprefix('tests/')}"] = resource_bytes(resource)
    archive = next((resource for resource in task.resources.all if resource.path == FIXTURE_ARCHIVE), None)
    if archive is not None:
        with tarfile.open(fileobj=io.BytesIO(resource_bytes(archive))) as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name).relative_to("files")
                sources[f"environment/files/{name}"] = tar.extractfile(member).read()
    return sources


def map_task(task: TaskSpec, fetch: Fetch) -> dict:
    """One task's provenance mapping against the public pin.

    Every source field must exist and match byte-for-byte; the row records each field's
    outcome so a failure names the differing fields instead of a bare mismatch.
    """
    fields: dict[str, str] = {}
    for name, expected in sorted(v1_source_files(task).items()):
        try:
            actual = fetch(f"{public_task_prefix(task.id)}/{name}")
        except Exception as error:  # the row carries the fetch failure
            fields[name] = f"fetch-failed: {type(error).__name__}"
            continue
        fields[name] = "match" if actual == expected else "differ"
    mapped = all(value == "match" for value in fields.values())
    return {"task_id": task.id, "mapped": mapped, "fields": fields}


def mapping_document(rows: list[dict]) -> dict:
    """The full-population mapping evidence with its identity digest."""
    unmapped = sorted(row["task_id"] for row in rows if not row["mapped"])
    document = {
        "pin": {"repo": PIN_REPO, "revision": PIN_REVISION},
        "mapped_tasks": sum(1 for row in rows if row["mapped"]),
        "unmapped_tasks": unmapped,
        "rows": sorted(rows, key=lambda row: row["task_id"]),
    }
    document["mapping_sha256"] = canonical_sha256(document)
    return document


def fully_mapped(document: dict) -> bool:
    """The ruling's condition: every task mapped, no partial admission."""
    return not document["unmapped_tasks"]


def import_tasks(tasks_path: str) -> list[TaskSpec]:
    """The pinned V1 population's TaskSpecs from its retained release parquet."""
    rows = pq.read_table(tasks_path, columns=["task_spec"]).to_pylist()
    return [TaskSpec.model_validate_json(row["task_spec"]) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="The pinned V1 release's tasks.parquet (local in-region path)")
    parser.add_argument("--output", required=True, help="Where the mapping evidence document is written")
    arguments = parser.parse_args()

    def fetch(path: str) -> bytes:
        downloaded = hf_hub_download(PIN_REPO, path, repo_type="dataset", revision=PIN_REVISION)
        return Path(downloaded).read_bytes()

    rows = [map_task(task, fetch) for task in import_tasks(arguments.tasks)]
    document = mapping_document(rows)
    StoragePath(arguments.output).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "mapped_tasks": document["mapped_tasks"],
                "unmapped_count": len(document["unmapped_tasks"]),
                "mapping_sha256": document["mapping_sha256"],
                "fully_mapped": fully_mapped(document),
            }
        )
    )


if __name__ == "__main__":
    main()
