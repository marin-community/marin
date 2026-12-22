# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ported declarations keep the Atlas-served identities and pins."""

import pytest
from finestore.rl.curation import OracleValidation, OversightLevel

from experiments.post_training.task_curation.datasets import (
    crosscode_python,
    evalchemy_served,
    openresearcher_retained,
)
from experiments.post_training.task_curation.datasets.served_license import served_license_receipt
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.sources import all_sources

OPENRESEARCHER = "OpenResearcher:OpenResearcher-Dataset"
MMLU_SMOKE = "Evalchemy:mmlu-smoke"
CROSSCODE = "TaskTrove:laion__exp_rpt_crosscodeeval-python-v2"
GSM8K_ZERO_SHOT = "Evalchemy:gsm8k-0shot"
SERVED_IDS = (OPENRESEARCHER, MMLU_SMOKE, CROSSCODE, GSM8K_ZERO_SHOT)


@pytest.mark.parametrize("source_id", SERVED_IDS)
def test_every_served_source_is_available_under_its_exact_id(source_id):
    """The catalog publishes each served row as Available with no exclusion tag."""
    catalog = all_sources()
    assert source_id in catalog
    source = catalog[source_id]
    assert source.declaration.status == "Available"
    assert "excluded" not in source.info.tags
    assert source.info.task_format is TaskFormat.TASKCOMPENDIUM
    assert source.info.data_restriction.value == "open"


@pytest.mark.parametrize("source_id", SERVED_IDS)
def test_every_served_receipt_licenses_the_declared_pin(source_id):
    """The carried stage-0 receipt describes the dataset the declaration consumes."""
    receipt = served_license_receipt(source_id)
    source = all_sources()[source_id]
    assert (receipt.source_id, receipt.dataset_id, receipt.revision) == (
        source_id,
        source.declaration.dataset_id,
        source.declaration.dataset_revision,
    )
    assert source.info.license_receipt == receipt


def test_openresearcher_imports_its_retained_cohort():
    """The source reads the served retained TaskSpec cohort instead of the research runtime."""
    source = openresearcher_retained.sources()[0]
    cohort = source.config
    assert isinstance(cohort, PrebuiltCohort)
    assert source.pipeline is import_canonical_prebuilt
    assert cohort.name == "openresearcher-train-retained"
    assert (cohort.repo, cohort.revision, cohort.expected_rows) == (
        "open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1",
        "8d5a48bf4994f861c903cc90f34e1530c25ea052",
        283,
    )
    assert source.info.family == "offline-search"
    assert source.info.oversight is not None
    assert source.info.oversight.level is OversightLevel.SAMPLE
    assert source.declaration.is_benchmark is False


def test_crosscode_imports_its_oracle_filtered_cohort_as_available():
    """The served row is Available: the imported prefix carries no exclusion tag."""
    source = crosscode_python.sources()[0]
    cohort = source.config
    assert isinstance(cohort, PrebuiltCohort)
    assert source.pipeline is import_canonical_prebuilt
    assert cohort.name == "laion__exp_rpt_crosscodeeval-python-v2-oracle-filtered"
    assert cohort.version == "2026.11.15.1-code-final-qualification"
    assert (cohort.repo, cohort.revision, cohort.expected_rows) == (
        "open-athena/crosscode-python-b3fb68e4-oracle-filter-20261114-v1",
        "5c1270d7d2ec851e65d360e8efe752c556fe14ea",
        500,
    )
    assert source.info.tags == ("agentic", "single-turn", "eval")
    assert source.info.oracle_validation is OracleValidation.EXECUTED


def test_evalchemy_zero_shot_gsm8k_keeps_the_served_identity_and_recipe():
    """The zero-shot population is its own source, compiled from main's harness recipe."""
    source = evalchemy_served.gsm8k_zero_shot()
    declaration = source.declaration
    assert (declaration.dataset_id, declaration.dataset_revision) == (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
    )
    assert declaration.pipeline is not None
    assert declaration.pipeline.name == "evalchemy-gsm8k-0shot"
    assert declaration.pipeline.files == ["main/test-00000-of-00001.parquet"]
    assert source.info.family == "short-answer"
    assert declaration.tags == ["eval", "source:evalchemy", "benchmark", "family:short-answer", "task:gsm8k"]
    assert declaration.type == "eval"
    assert declaration.turns == ""


def test_evalchemy_mmlu_smoke_is_the_abstract_algebra_zero_shot_population():
    """The 100-row smoke population keeps its subject file and zero-shot template."""
    source = evalchemy_served.mmlu_smoke()
    declaration = source.declaration
    assert (declaration.dataset_id, declaration.dataset_revision) == (
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
    )
    assert declaration.pipeline is not None
    assert declaration.pipeline.name == "evalchemy-mmlu-smoke"
    assert declaration.pipeline.files == ["abstract_algebra/test-00000-of-00001.parquet"]
    assert source.config is not None
    assert source.config.protocol.num_fewshot == 0
    assert source.config.partition == "abstract_algebra"
    assert declaration.tags == [
        "eval",
        "source:evalchemy",
        "single-turn",
        "benchmark",
        "family:likelihood",
        "task:mmlu_abstract_algebra",
    ]
