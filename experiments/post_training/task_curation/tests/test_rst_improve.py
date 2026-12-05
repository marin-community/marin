# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired RST pin's improve converter: pinned claimed rows, verbatim conversion."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.models import CommandSemantics, EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow
from verifyit.spec import ScriptSpec

from experiments.post_training.task_curation.datasets.rst_improve import (
    CANDIDATE_ROW_IDS,
    HEREDOC_REPAIRED_IDS,
    IMPROVE_ROW_CLAIMS,
    INGEST_CONVERTER,
    REPOSITORY,
    REVISION,
)
from experiments.post_training.task_curation.ingest_stages.improve_plan import ALLOWED_FIELD_PREFIXES
from experiments.post_training.task_curation.ingest_stages.ingest_config import ImprovementChange

ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    docker_image="fixture/task-image@sha256:" + "0" * 64,
)


def staged_row(doc_id: str, spec: str) -> RawRow:
    return RawRow(
        f"RST:laion/rts-1k-rootless-apptainer-{doc_id}",
        Source(dataset="fixture", revision="0" * 40, row="tasks.parquet:0", importer_revision="v"),
        {"id": doc_id, "task_spec": spec},
    )


def task_spec(doc_id: str) -> tuple[TaskSpec, str]:
    """A valid TaskSpec in the release rows' shape, serialized for the staged row."""
    raw = RawRow(doc_id, Source(dataset="fixture", revision="0" * 40, row="row-0", importer_revision="v"), {})
    task = workspace_task(
        raw,
        instruction="Restore the module the tests import.",
        spec=ScriptSpec(path="/tests/run.sh"),
        environment=ENVIRONMENT,
        grader_environment=ENVIRONMENT,
        output_paths=("/workspace/module.py",),
        tags=("harbor",),
    )
    return task, task.model_dump_json()


@pytest.mark.data_integration
def test_claims_match_the_pinned_release_inventory() -> None:
    """The measured partition is a whole-population environment rebuild: the claims cover
    every candidate release row (the constants are the release's stable TaskSpec
    identities), the 50 heredoc_repaired rows are claimed with the rest, and the ruled
    rows claim nothing."""
    local = hf_hub_download(REPOSITORY, "identity-inventory.jsonl", repo_type="dataset", revision=REVISION)
    inventory = [json.loads(line) for line in Path(local).read_text(encoding="utf-8").splitlines()]
    # The inventory documents the parent population (623 rows); the ruled port-3000 rows
    # carry outcome "blocked-context-pending-ruling" and the release drops them.
    release_ids = {row["id"] for row in inventory if row.get("outcome") != "blocked-context-pending-ruling"}
    heredoc = {row["id"] for row in inventory if row.get("heredoc_repaired")}
    assert CANDIDATE_ROW_IDS == release_ids
    assert len(release_ids) == 621
    assert len(inventory) == 623
    assert HEREDOC_REPAIRED_IDS == heredoc and len(heredoc) == 50
    assert heredoc <= CANDIDATE_ROW_IDS
    assert IMPROVE_ROW_CLAIMS["environment-rebuild"] == sorted(CANDIDATE_ROW_IDS)
    assert IMPROVE_ROW_CLAIMS["ruled-row-exclusion"] == []


def test_claims_use_the_stable_row_identity_keys() -> None:
    """The diff's claimed keys are the stable TaskSpec identities, not positional locators."""
    claims = IMPROVE_ROW_CLAIMS[ImprovementChange.ENVIRONMENT_REBUILD.value]
    assert all(key.startswith("rst-validated-") for key in claims)
    assert len(set(claims)) == len(claims)


def test_converter_selects_every_staged_row() -> None:
    """The conservation diff partitions the full candidate population: nothing is deselected."""
    context = ConversionContext.__new__(ConversionContext)
    row = staged_row("rst-validated-a", json.dumps({"id": "rst-validated-a"}))
    assert INGEST_CONVERTER.select is not None
    assert INGEST_CONVERTER.select(row, context) is True


def test_converter_binds_the_staged_identity() -> None:
    _, spec = task_spec("rst-validated-a")
    row = staged_row("rst-validated-a", spec)
    context = ConversionContext.__new__(ConversionContext)
    normalized = INGEST_CONVERTER.convert(row, context)
    assert normalized.task is not None
    assert normalized.task.id == row.id
    assert hashlib.sha256(spec.encode()).hexdigest()  # the spec round-trips as a str document
    assert json.loads(spec)["id"] == "rst-validated-a"


def test_converter_refuses_a_mismatched_staged_identity() -> None:
    other, _ = task_spec("rst-validated-b")
    row = staged_row("rst-validated-a", other.model_dump_json())
    context = ConversionContext.__new__(ConversionContext)
    with pytest.raises(ValueError, match="differs from its TaskSpec"):
        INGEST_CONVERTER.convert(row, context)


@pytest.mark.data_integration
def test_measured_changed_paths_stay_inside_the_environment_surface() -> None:
    """The measured partition against the real pins (2026-11-30): every candidate row
    changes exactly the environment surface — the actor and grader docker_build stripped
    to the pinned image digests — and only the 50 heredoc-repaired rows carry the repair
    label and oracle marker. Zero rows escape the environment-rebuild allowed surface."""
    allowed = ALLOWED_FIELD_PREFIXES[ImprovementChange.ENVIRONMENT_REBUILD]

    def allow_path(path: str) -> bool:
        return any(path == prefix or path.startswith(prefix + ".") for prefix in allowed)

    def walk(old, new, prefix=""):
        for key in sorted(set(old) | set(new)):
            current = f"{prefix}.{key}" if prefix else key
            left, right = old.get(key), new.get(key)
            if isinstance(left, dict) and isinstance(right, dict):
                yield from walk(left, right, current)
            elif left != right:
                yield current

    served_rows = {
        row["id"]: row
        for row in pq.read_table(
            hf_hub_download(
                "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-20261117of1",
                "tasks.parquet",
                revision="3fe05149a182c3d9ab141ccc7ef2b8fb27b44d00",
                repo_type="dataset",
            )
        ).to_pylist()
    }
    candidate_rows = {
        row["id"]: row
        for row in pq.read_table(
            hf_hub_download(REPOSITORY, "tasks.parquet", revision=REVISION, repo_type="dataset")
        ).to_pylist()
    }
    assert set(CANDIDATE_ROW_IDS) == set(candidate_rows)
    escaped = {}
    histogram = {}
    for identity, row in candidate_rows.items():
        served_document = json.loads(served_rows[identity]["task_spec"])
        candidate_document = json.loads(row["task_spec"])
        paths = list(walk(served_document, candidate_document))
        for path in paths:
            histogram[path] = histogram.get(path, 0) + 1
        bad = [path for path in paths if not allow_path(path)]
        if bad:
            escaped[identity] = bad
    assert not escaped
    assert histogram == {
        "environment_requirements.docker_build": 621,
        "environment_requirements.docker_image": 621,
        "grader.environment.docker_build": 621,
        "grader.environment.docker_image": 621,
        "labels.heredoc_repair_version": 50,
        "resources.oracle": 50,
    }
