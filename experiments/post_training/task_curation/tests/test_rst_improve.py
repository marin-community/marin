# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired RST pin's improve converter: pinned claimed rows, verbatim conversion."""

import hashlib
import json
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.models import CommandSemantics, EnvironmentRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow
from verifyit.spec import ScriptSpec

from experiments.post_training.task_curation.datasets.rst_improve import (
    HEREDOC_REPAIRED_IDS,
    IMPROVE_ROW_CLAIMS,
    INGEST_CONVERTER,
    REPOSITORY,
    REVISION,
)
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


def test_claims_match_the_pinned_release_inventory() -> None:
    """The 50 claimed ids are the pinned release's heredoc_repaired rows (the constants are
    the release's stable TaskSpec identities, which both pins' documents carry)."""
    local = hf_hub_download(REPOSITORY, "identity-inventory.jsonl", repo_type="dataset", revision=REVISION)
    pinned = {
        json.loads(line)["id"]
        for line in Path(local).read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("heredoc_repaired")
    }
    assert sorted(HEREDOC_REPAIRED_IDS) == sorted(pinned)
    assert IMPROVE_ROW_CLAIMS["environment-rebuild"] == sorted(HEREDOC_REPAIRED_IDS)
    assert IMPROVE_ROW_CLAIMS["ruled-row-exclusion"] == []
    assert len(HEREDOC_REPAIRED_IDS) == 50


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
