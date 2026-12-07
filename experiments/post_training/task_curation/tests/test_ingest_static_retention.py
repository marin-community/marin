# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A no-oracle repair population ends its filtration as No Oracle with a receipt."""

import hashlib
import json
from dataclasses import replace as dataclass_replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import ActorCensusInput, DatasetRelease
from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.identity import task_spec_json
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.ingest_stages.publication import static_retention_binding
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.static_retention import NO_ORACLE_POLICY

SOURCE_ID = "TaskTrove:fixture-taskspec-v1"
RELEASE_REPO = "open-athena/fixture-taskspec-v1"
RELEASE_REVISION = "b" * 40
SOURCE = Source(dataset=RELEASE_REPO, revision=RELEASE_REVISION, row="row-0", importer_revision="v")


@pytest.fixture
def policy():
    return IngestConfig(
        source_id=SOURCE_ID,
        upstream={"repository": RELEASE_REPO, "revision": RELEASE_REVISION, "path": "tasks.parquet"},
        intended_use=["train"],
        converter_module="experiments.post_training.task_curation.datasets.tasktrove.taskspec_repair",
        cluster="cw-us-east-02a",
        mode=IngestMode.REPAIR,
    )


@pytest.fixture
def population(tmp_path):
    """A two-task retained population in the retained specs layout."""
    specs = tmp_path / "specs"
    specs.mkdir()
    rows = []
    for index in range(2):
        task = numeric_answer_task(
            RawRow(f"fixture-task-{index}", SOURCE, {}),
            prompt=f"Report the value as [[value]]. ({index})",
            answer=5.0 + index,
            tolerance_abs=0.0,
            tolerance_rel=0.0,
        )
        assert isinstance(task, TaskSpec)
        serialized = task_spec_json(task)
        rows.append({"id": task.id, "task_spec": serialized, "runtime": json.dumps({"machines": {}})})
    pq.write_table(pa.Table.from_pylist(rows), specs / "part-000000.parquet", compression="zstd")
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row["task_spec"].encode())
    return str(tmp_path), digest.hexdigest(), len(rows)


def actor_input(population):
    _, task_specs_sha256, measured = population
    return ActorCensusInput(
        dataset_id=RELEASE_REPO,
        dataset_revision=RELEASE_REVISION,
        converter_version="2026.11.28.1-retained",
        converter_revision="a" * 40,
        measured_tasks=measured,
        task_specs_sha256=task_specs_sha256,
        evidence_url=RELEASE_REVISION,
    )


def population_view(population) -> SourceTextPopulation:
    root, task_specs_sha256, measured = population
    return SourceTextPopulation(
        path=root,
        source_id=SOURCE_ID,
        dataset_id=RELEASE_REPO,
        dataset_revision=RELEASE_REVISION,
        source_version="2026.11.28.1-retained",
        converter_revision="a" * 40,
        text_renderer_version="2026.11.13.1",
        task_count=measured,
        text_sha256="0" * 64,
        task_specs_sha256=task_specs_sha256,
        main_output_dir=f"{root}/outputs/main",
        specs_output_dir=f"{root}/specs",
        converter_rejections={},
        admission_rejections={},
    )


def release() -> DatasetRelease:
    return DatasetRelease(
        repo=RELEASE_REPO,
        revision=RELEASE_REVISION,
        url=f"https://huggingface.co/datasets/{RELEASE_REPO}/tree/{RELEASE_REVISION}",
    )


def test_a_no_oracle_population_binds_a_static_retention_receipt(policy, population, tmp_path):
    _, _, measured = population
    binding = static_retention_binding(
        policy, release(), population_view(population), actor_input(population), str(tmp_path)
    )
    assert binding is not None
    assert binding.policy is NO_ORACLE_POLICY
    evidence = binding.evidence
    assert (evidence.retained_count, evidence.static_retained_count) == (measured, measured)
    assert evidence.exclusion_counts == {}
    assert evidence.current_input == actor_input(population)
    assert evidence.source_release.repo == RELEASE_REPO
    with open(evidence.oracle_filter.uri) as stream:
        receipt = json.load(stream)
    assert receipt["input_rows"] == measured
    assert all(entry["has_oracle"] is False for entry in receipt["tasks"].values())


def test_a_population_with_a_golden_reference_records_no_static_receipt(policy, population, tmp_path, monkeypatch):
    def golden(task):
        return answer_reply(task, "5")

    real_load = static_retention_binding.__globals__["load_converter"]

    def load_with_golden(module):
        binding = real_load(module)
        return dataclass_replace(binding, controls=dataclass_replace(binding.controls, golden=golden))

    monkeypatch.setattr(
        "experiments.post_training.task_curation.ingest_stages.publication.load_converter",
        load_with_golden,
    )
    binding = static_retention_binding(
        policy, release(), population_view(population), actor_input(population), str(tmp_path)
    )
    assert binding is None
