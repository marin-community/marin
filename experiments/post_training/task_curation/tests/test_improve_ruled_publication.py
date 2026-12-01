# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve publication's ruled branch: the candidate release's sealed drop witness.

An improve execution's candidate release drops its ruled rows before the
retention selection runs, so the rows are absent from the selection's input and
the plan's own counts cannot carry the drop: the ruled records land as
``ruled_applied_at_parent`` — typed, evidence-bound, no count shifts — witnessed
by the sealed improve-diff manifest's DROPPED_RULED entries, with the served
release's own positional locators as the translation space.
"""

import json
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import RuledTaskExclusion
from finestore.rl.status_taxonomy import DataRestriction
from pydantic import ValidationError

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution, StageJob
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    RowChange,
    RowDiff,
    RowDiffManifest,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestStage
from experiments.post_training.task_curation.ingest_stages.publication import (
    improve_ruled_drop,
    improve_ruled_witness,
)
from experiments.post_training.task_curation.ingest_stages.receipts import StageInputs
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.remediation_publish import ReleasePlan
from experiments.post_training.task_curation.retention_plan import ImproveCounts

SOURCE = "Test:fixture-improve-source"
REVISION = "0" * 40
SHA = "0" * 64
POPULATION_SHA = "1" * 64

SERVED_TASKS = {
    f"task-{index}": {"id": f"task-{index}", "source": {"row": f"tasks.parquet:{index}"}} for index in range(4)
}
"""Four served rows: identities task-0..task-3 at served positions 0..3."""


def _exclusion(row: str) -> RuledTaskExclusion:
    return RuledTaskExclusion(
        task_id=row,
        reason="environment/collect-timeout",
        ruling="Coordinator ruling 2026-12-01: typed row-level exclusion with sealed control evidence.",
        evidence=[{"uri": "s3://stub/receipt.json", "sha256": "a" * 64}],
    )


def served_release(root: pathlib.Path) -> ArtifactRef:
    """The served-release document: positional locators over the served rows."""
    rows = [
        {"locator": f"tasks.parquet:{index}", "normalized": SERVED_TASKS[f"task-{index}"]}
        for index in range(len(SERVED_TASKS))
    ]
    return seal_manifest({"rows": rows}, str(root / "served-release.json"))


def diff_manifest(*, dropped: list[str], served_count: int = 4, candidate_count: int | None = None) -> RowDiffManifest:
    """A sealed partition with the named served identities dropped as ruled."""
    dropped_set = set(dropped)
    rows = []
    for identity in sorted(SERVED_TASKS):
        if identity in dropped_set:
            rows.append(RowDiff(row_locator=identity, change=RowChange.DROPPED_RULED, served_digest=identity))
        else:
            rows.append(
                RowDiff(
                    row_locator=identity,
                    change=RowChange.IMPROVED,
                    served_digest=identity,
                    candidate_digest=identity + "-improved",
                )
            )
    return RowDiffManifest(
        served_count=served_count,
        candidate_count=len(SERVED_TASKS) - len(dropped_set) if candidate_count is None else candidate_count,
        unchanged_count=0,
        improved_count=len(SERVED_TASKS) - len(dropped_set),
        dropped_count=len(dropped_set),
        rows=tuple(rows),
    )


def improve_job(root: pathlib.Path, *, dropped: list[str]) -> StageJob:
    """A DECLARE-stage job carrying the served release and the sealed diff."""
    manifest = diff_manifest(dropped=dropped)
    diff_ref = seal_manifest(manifest.model_dump(mode="json"), str(root / "improve-diff.json"))
    served_ref = served_release(root)
    policy = IngestConfig.model_validate(
        {
            "source_id": SOURCE,
            "upstream": {
                "repository": "open-athena/fixture-candidate",
                "revision": REVISION,
                "path": "tasks.parquet",
            },
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.tasktrove.multiturn_repair",
            "cluster": "cw-us-east-02a",
            "mode": "improve",
            "improvement": {
                "changes": ["grader-repair", "ruled-row-exclusion"],
                "evidence": f"hf://datasets/a/b@{REVISION}/record.json",
            },
        }
    )
    execution = IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.12.01.1",
        artifact_root=str(root / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts={"served-release": served_ref},
    )
    inputs = StageInputs(
        stage=IngestStage.DECLARE,
        source_id=SOURCE,
        config_sha256=policy.digest(),
        source_revision=REVISION,
        worker_argv_sha256="0" * 64,
        dependencies={},
        artifacts={"convert/improve-diff": diff_ref},
    )
    return StageJob(execution=execution, inputs=inputs, output_root=str(root / "out"))


def _population(tmp_path: pathlib.Path) -> SourceTextPopulation:
    root = tmp_path / "population"
    (root / "specs").mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": identity,
            "task_spec": json.dumps(
                {
                    "id": identity,
                    "source": {
                        "dataset": "fixture",
                        "revision": "1",
                        "row": f"tasks.parquet:{index}",
                        "importer_revision": "1",
                    },
                    "answer": identity,
                }
            ),
            "runtime": '{ "cpus": 2 }',
        }
        for index, identity in enumerate(sorted(SERVED_TASKS))
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "specs" / "part-000000.parquet")
    return SourceTextPopulation(
        path=str(root),
        source_id=SOURCE,
        dataset_id="upstream/fixture",
        dataset_revision="a" * 40,
        source_version="1",
        converter_revision="b" * 40,
        text_renderer_version="test",
        task_count=len(SERVED_TASKS),
        text_sha256=POPULATION_SHA,
        task_specs_sha256=POPULATION_SHA,
        main_output_dir=str(root / "outputs" / "main"),
        specs_output_dir=str(root / "specs"),
        converter_rejections={},
        admission_rejections={},
        within_source_dedup={
            "raw_count": len(SERVED_TASKS),
            "unique_count": len(SERVED_TASKS),
            "within_source_duplicates": 0,
            "drop_manifest_uri": None,
        },
    )


def _plan(tmp_path: pathlib.Path) -> ReleasePlan:
    drops = tmp_path / "drops.parquet"
    pq.write_table(pa.table({"task_id": []}), drops)
    return ReleasePlan(
        source_id=SOURCE,
        source_dataset_id="upstream/fixture",
        source_revision="a" * 40,
        converter_revision="b" * 40,
        converter_version="1",
        input_artifact=str(tmp_path / "population"),
        task_specs_sha256=POPULATION_SHA,
        raw_count=len(SERVED_TASKS),
        unique_count=len(SERVED_TASKS),
        within_source_duplicates=0,
        raw_lexical_count=0,
        unique_lexical_count=0,
        combined_drop_count=0,
        ruled_drop_count=0,
        retained_count=len(SERVED_TASKS),
        multiplicities={"1": len(SERVED_TASKS)},
        drop_manifest_uri=str(drops),
        combined_drop_manifest_uri=str(drops),
        evidence_url="https://example.test/frozen-plan",
        lexical_use="train",
        census_evidence_url="https://example.test/census",
        data_restriction=DataRestriction.OPEN,
    )


def test_the_improve_branch_records_the_ruled_drops_as_applied_at_parent(tmp_path):
    """The candidate dropped the ruled rows; the plan records them without count shifts."""
    job = improve_job(tmp_path, dropped=["task-1", "task-3"])
    witness = improve_ruled_witness(job)
    assert witness is not None
    served, manifest = witness
    exclusions = (_exclusion("tasks.parquet:1"), _exclusion("tasks.parquet:3"))
    adjusted = improve_ruled_drop(job, _plan(tmp_path), exclusions, served, manifest)
    base = _plan(tmp_path)
    # No count shifts: the selection's own conservation is untouched.
    assert adjusted.retained_count == base.retained_count
    assert adjusted.ruled_drop_count == 0 and adjusted.ruled_exclusions == ()
    assert adjusted.ruled_applied_at_parent == exclusions
    # The counts block keeps the served→candidate arithmetic auditable.
    assert adjusted.improve_counts == ImproveCounts(served_count=4, candidate_count=2, ruled_dropped_at_candidate=2)
    assert adjusted.raw_count == adjusted.retained_count + adjusted.combined_drop_count + adjusted.ruled_drop_count


def test_the_improve_branch_translates_through_the_served_locator_space(tmp_path):
    """The ruled document's locators are SERVED positions; the candidate's stamps
    would collide by string — the translation runs through the served artifact."""
    job = improve_job(tmp_path, dropped=["task-2"])
    witness = improve_ruled_witness(job)
    assert witness is not None
    served, manifest = witness
    # The served artifact maps served positions to stable identities.
    assert served.locator_identities == {
        "tasks.parquet:0": "task-0",
        "tasks.parquet:1": "task-1",
        "tasks.parquet:2": "task-2",
        "tasks.parquet:3": "task-3",
    }
    exclusions = (_exclusion("tasks.parquet:2"),)
    adjusted = improve_ruled_drop(job, _plan(tmp_path), exclusions, served, manifest)
    assert adjusted.ruled_applied_at_parent == exclusions


def test_an_unwitnessed_ruled_row_that_survives_refuses(tmp_path):
    """A ruled row without a DROPPED_RULED entry in the sealed manifest refuses."""
    job = improve_job(tmp_path, dropped=["task-1"])
    witness = improve_ruled_witness(job)
    assert witness is not None
    served, manifest = witness
    with pytest.raises(ValueError, match="survives in the candidate"):
        improve_ruled_drop(job, _plan(tmp_path), (_exclusion("tasks.parquet:2"),), served, manifest)


def test_a_ruled_locator_the_served_release_lacks_is_inert(tmp_path):
    """A locator the served pin never carried cannot match any row; it is inert
    beside a live one — only the live entry is recorded, none refuses."""
    job = improve_job(tmp_path, dropped=["task-1"])
    witness = improve_ruled_witness(job)
    assert witness is not None
    served, manifest = witness
    adjusted = improve_ruled_drop(
        job, _plan(tmp_path), (_exclusion("tasks.parquet:9"), _exclusion("tasks.parquet:1")), served, manifest
    )
    assert adjusted.ruled_applied_at_parent == (_exclusion("tasks.parquet:1"),)
    assert adjusted.improve_counts.ruled_dropped_at_candidate == 1


def test_a_ruled_drop_the_improvement_block_does_not_declare_refuses(tmp_path):
    """The candidate dropped ruled rows; the change classes must declare the drop."""
    job = improve_job(tmp_path, dropped=["task-1"])
    witness = improve_ruled_witness(job)
    assert witness is not None
    served, manifest = witness
    policy = job.execution.policy.model_copy(deep=True)
    assert policy.improvement is not None
    job_no_class = StageJob(
        execution=job.execution.model_copy(
            update={
                "policy": policy.model_copy(
                    update={"improvement": policy.improvement.model_copy(update={"changes": ("grader-repair",)})}
                )
            }
        ),
        inputs=job.inputs,
        output_root=job.output_root,
    )
    with pytest.raises(ValueError, match="does not declare the ruled-row-exclusion"):
        improve_ruled_drop(job_no_class, _plan(tmp_path), (_exclusion("tasks.parquet:1"),), served, manifest)


def test_a_manifest_dropping_rows_beyond_the_ruled_document_refuses(tmp_path):
    """The manifest's dropped rows and the document's named rows must agree."""
    job = improve_job(tmp_path, dropped=["task-1", "task-2"])
    witness = improve_ruled_witness(job)
    assert witness is not None
    served, manifest = witness
    with pytest.raises(ValueError, match="records 2"):
        improve_ruled_drop(job, _plan(tmp_path), (_exclusion("tasks.parquet:1"),), served, manifest)


def test_the_witness_requires_both_the_served_release_and_the_diff(tmp_path):
    """A job without either witness runs the ordinary ruled branch."""
    policy = IngestConfig.model_validate(
        {
            "source_id": SOURCE,
            "upstream": {
                "repository": "open-athena/fixture-candidate",
                "revision": REVISION,
                "path": "tasks.parquet",
            },
            "intended_use": ["train"],
            "converter_module": "experiments.post_training.task_curation.datasets.tasktrove.multiturn_repair",
            "cluster": "cw-us-east-02a",
            "mode": "repair",
        }
    )
    execution = IngestExecution(
        policy=policy,
        source_revision=REVISION,
        artifact_version="2026.12.01.1",
        artifact_root=str(tmp_path / "artifacts"),
        worker_argv=("uv", "run", "python"),
        initial_artifacts={},
    )
    inputs = StageInputs(
        stage=IngestStage.DECLARE,
        source_id=SOURCE,
        config_sha256=policy.digest(),
        source_revision=REVISION,
        worker_argv_sha256="0" * 64,
        dependencies={},
        artifacts={},
    )
    job = StageJob(execution=execution, inputs=inputs, output_root=str(tmp_path / "out"))
    assert improve_ruled_witness(job) is None


def test_the_counts_block_conserves():
    with pytest.raises(ValidationError, match="does not conserve"):
        ImproveCounts(served_count=4, candidate_count=1, ruled_dropped_at_candidate=1)
