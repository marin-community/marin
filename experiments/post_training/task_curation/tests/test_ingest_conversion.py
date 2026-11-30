# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Real QUICK conversion feeds dedup and census from the sealed upstream map."""

from dataclasses import replace
from pathlib import Path

import pytest
from finestore.rl.curation import TaskFormat
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import Controls
from taskcompendium.pipeline.source_processing import ConversionResult

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.conversion import (
    ConvertedPopulation,
    convert_stage,
    converted_outputs,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding
from experiments.post_training.task_curation.ingest_stages.graph import execute_stage
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestMode, IngestStage
from experiments.post_training.task_curation.ingest_stages.normalized_population import census_stage, dedup_stage
from experiments.post_training.task_curation.ingest_stages.receipts import load_receipt
from experiments.post_training.task_curation.lexical_artifacts import ActorCensus, SourceTextPopulation
from experiments.post_training.task_curation.release_stages.manifest import read_ref
from experiments.post_training.task_curation.tests.ingest_fixtures import next_job


def test_conversion_dedup_census_preserve_the_complete_duplicate_drop_proof(staged_job):
    dedup_job, converted = next_job(staged_job, convert_stage, IngestStage.DEDUP)
    census_job, dedup = next_job(dedup_job, dedup_stage, IngestStage.CENSUS)
    artifact = execute_stage(census_stage, census_job)
    census = load_receipt(artifact.receipt, census_job.inputs)
    population = SourceTextPopulation.model_validate(read_ref(dedup.outputs["population"]))
    measured = ActorCensus.model_validate(read_ref(census.outputs["actor-integrity"]))
    evidence = population.within_source_dedup
    assert (evidence["raw_count"], evidence["unique_count"], evidence["within_source_duplicates"]) == (2, 1, 1)
    assert population.task_count == measured.task_count == 1
    assert population.task_specs_sha256 == measured.task_specs_sha256
    conversion_evidence = ConvertedPopulation.model_validate(read_ref(converted.outputs["converted"]))
    assert conversion_evidence.drops
    assert SourceTextPopulation.raw_load(population.path) == population
    # A retry reuses sealed outputs instead of mixing another conversion attempt.
    assert convert_stage(staged_job) == converted.outputs


def test_conversion_refuses_a_replaced_upstream_map_before_writing_tasks(staged_job, tmp_path):
    impostor = seal_manifest({"not": "the dependency's staged map"}, str(tmp_path / "impostor.json"))
    inputs = staged_job.inputs.model_copy(
        update={"artifacts": {**staged_job.inputs.artifacts, "stage-upstream/staged": impostor}}
    )
    with pytest.raises(ValueError, match="differs from the staged upstream dependency"):
        execute_stage(convert_stage, replace(staged_job, inputs=inputs))
    assert not Path(staged_job.output_root).exists()


def _conversion_result(tmp_path, rejections: dict[str, int]) -> ConversionResult:
    """A completed QUICK conversion result carrying the given rejection census."""
    normalized = tmp_path / "normalize"
    normalized.mkdir(exist_ok=True)
    (normalized / "part-00000.parquet").write_bytes(b"")
    drops = tmp_path / "drops"
    drops.mkdir(exist_ok=True)
    (drops / "part-00000.parquet").write_bytes(b"")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    return ConversionResult(
        normalized_path=str(normalized),
        manifest_path=str(tmp_path / "manifest.json"),
        input_rows=sum(rejections.values()) + 1,
        converted_rows=1,
        rejections=rejections,
        elapsed_seconds=0.0,
        grading_environment={},
        within_source_dedup={
            "revision": "1",
            "raw_count": 1,
            "unique_count": 1,
            "within_source_duplicates": 0,
            "drop_manifest_uri": str(drops / "*.parquet"),
        },
    )


def _repair_binding(census: dict[str, int] | None) -> RowConverterBinding:
    return RowConverterBinding(
        convert=lambda row, context: None,
        source_format=SourceFormat.PARQUET,
        task_format=TaskFormat.TASKSPEC,
        grader=None,
        controls=Controls(golden=None),
        expected_rejections=census,
    )


@pytest.mark.parametrize(
    ("rejections", "census"),
    [
        ({"unsupported:unparsable_reference": 15}, {"unsupported:unparsable_reference": 15}),
        (
            {"unsupported:unparsable_reference": 15, "source_defect:missing_instruction": 2},
            {"unsupported:unparsable_reference": 15, "source_defect:missing_instruction": 2},
        ),
    ],
)
def test_a_repair_reproducing_its_declared_rejection_census_passes(staged_job, tmp_path, rejections, census):
    """A population-deriving repair reproduces its family's reviewed rejection census exactly."""
    execution = staged_job.execution.model_copy(
        update={"policy": staged_job.execution.policy.model_copy(update={"mode": IngestMode.REPAIR})}
    )
    job = replace(staged_job, execution=execution)
    converted = converted_outputs(job, _conversion_result(tmp_path, rejections), {}, _repair_binding(census))
    assert converted.input_sha256 == job.inputs.digest()


@pytest.mark.parametrize(
    ("rejections", "census"),
    [
        ({"unsupported:unparsable_reference": 14}, {"unsupported:unparsable_reference": 15}),
        ({"unsupported:unparsable_reference": 15}, {}),
        (
            {"unsupported:unparsable_reference": 15},
            {"unsupported:unparsable_reference": 15, "source_defect:missing_instruction": 2},
        ),
        (
            {"unsupported:unparsable_reference": 15, "source_defect:missing_instruction": 2},
            {"unsupported:unparsable_reference": 15},
        ),
    ],
)
def test_a_repair_rejection_census_mismatch_refuses(staged_job, tmp_path, rejections, census):
    """A different count, a missing key or a novel key refuses the repair conversion."""
    execution = staged_job.execution.model_copy(
        update={"policy": staged_job.execution.policy.model_copy(update={"mode": IngestMode.REPAIR})}
    )
    job = replace(staged_job, execution=execution)
    with pytest.raises(ValueError, match="differ from the declared reviewed census"):
        converted_outputs(job, _conversion_result(tmp_path, rejections), {}, _repair_binding(census))


def test_a_repair_without_a_declared_census_keeps_the_unresolved_gate(staged_job, tmp_path):
    """A canonical-row repair (no family rejection surface) never allows unsupported rejections."""
    execution = staged_job.execution.model_copy(
        update={"policy": staged_job.execution.policy.model_copy(update={"mode": IngestMode.REPAIR})}
    )
    job = replace(staged_job, execution=execution)
    with pytest.raises(ValueError, match="unresolved unsupported"):
        converted_outputs(
            job, _conversion_result(tmp_path, {"unsupported:unparsable_reference": 15}), {}, _repair_binding(None)
        )


def test_a_fresh_ingest_keeps_the_unresolved_gate(staged_job, tmp_path):
    """The declared census is a repair-only contract; ingest never allows unsupported rejections."""
    with pytest.raises(ValueError, match="unresolved unsupported"):
        converted_outputs(
            staged_job,
            _conversion_result(tmp_path, {"unsupported:unparsable_reference": 15}),
            {},
            _repair_binding({"unsupported:unparsable_reference": 15}),
        )
