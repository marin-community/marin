# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ported declarations publish and select the Atlas-served source identities."""

from collections.abc import Callable
from functools import partial

import pytest
from evalrecords.records import PromptFormat
from taskcompendium.models import TaskSpec

from experiments.evaluation.benchmark import ProtocolVariant
from experiments.evaluation.benchmarks import gsm8k as gsm8k_benchmark
from experiments.evaluation.benchmarks import mmlu as mmlu_benchmark
from experiments.post_training.task_curation.datasets import (
    crosscode_python,
    evalchemy_served,
    openresearcher_retained,
)
from experiments.post_training.task_curation.prebuilt import import_canonical_prebuilt
from experiments.post_training.task_curation.source import CurationPipeline, TaskFormat
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

OPENRESEARCHER = "OpenResearcher:OpenResearcher-Dataset"
MMLU_SMOKE = "Evalchemy:mmlu-smoke"
CROSSCODE = "TaskTrove:laion__exp_rpt_crosscodeeval-python-v2"
GSM8K_ZERO_SHOT = "Evalchemy:gsm8k-0shot"
SERVED_IDS = (OPENRESEARCHER, MMLU_SMOKE, CROSSCODE, GSM8K_ZERO_SHOT)


def _source_pin(source) -> tuple[str, str, tuple[str, ...]]:
    """The pinned input every recipe variant of these populations must share."""
    dataset = source.config.recipe.source
    return dataset.repo, dataset.revision, dataset.files


COHORT_READERS = (
    (openresearcher_retained, openresearcher_retained.retrieval_task),
    (crosscode_python, TaskSpec.model_validate_json),
)
"""Each published cohort and the row reader its module binds into the canonical import."""


def _bound_reader(pipeline: CurationPipeline) -> Callable[[str], TaskSpec]:
    """The row reader a cohort source binds into the canonical prebuilt import."""
    if isinstance(pipeline, partial):
        assert pipeline.func is import_canonical_prebuilt
        assert pipeline.args == ()
        assert tuple(pipeline.keywords) == ("read_task",)
        return pipeline.keywords["read_task"]
    assert pipeline is import_canonical_prebuilt
    return TaskSpec.model_validate_json


@pytest.mark.parametrize("source_id", SERVED_IDS)
def test_every_served_source_is_available_and_selectable(source_id):
    """Each declaration reaches the catalog and the runnable selection under its id."""
    source = all_sources()[source_id]
    assert source.declaration.id == source_id
    assert source.declaration.status == "Available"
    assert "excluded" not in source.info.tags
    assert source.info.task_format is TaskFormat.TASKCOMPENDIUM
    selected = runnable_sources()
    assert selected[source.name].declaration.id == source_id


def test_the_cohort_sources_import_their_published_cohorts():
    """OpenResearcher and CrossCode read back the cohort their module publishes."""
    for module, reader in COHORT_READERS:
        source = module.sources()[0]
        assert source.config is module.COHORT
        assert _bound_reader(source.pipeline) == reader
        assert source.declaration.dataset_id == module.COHORT.repo
        assert source.declaration.dataset_revision == module.COHORT.revision
        assert source.declaration.pipeline is not None
        assert source.declaration.pipeline.files == list(module.COHORT.files)


def test_the_zero_shot_gsm8k_source_reuses_the_benchmark_recipe():
    """Only the served identity and invocation name differ from main's benchmark source."""
    benchmark = next(item for item in gsm8k_benchmark.benchmarks() if item.name == "gsm8k")
    (compiled,) = benchmark.build(ProtocolVariant("harness", 0, PromptFormat.COMPLETION, trials=None))
    source = evalchemy_served.gsm8k_zero_shot()
    assert source.declaration.dataset_id == compiled.declaration.dataset_id
    assert source.declaration.dataset_revision == compiled.declaration.dataset_revision
    assert _source_pin(source) == _source_pin(compiled)
    assert source.config.recipe.grader == compiled.config.recipe.grader
    assert source.config.recipe.version == compiled.config.recipe.version
    assert source.config.protocol == compiled.config.protocol
    assert source.name != compiled.name


def test_the_mmlu_smoke_source_reuses_the_abstract_algebra_population():
    """The smoke source equals the benchmark's zero-shot abstract-algebra source but for its name."""
    (compiled,) = [source for source in mmlu_benchmark.sources(shots=0) if source.config.partition == "abstract_algebra"]
    source = evalchemy_served.mmlu_smoke()
    assert _source_pin(source) == _source_pin(compiled)
    assert source.config.protocol == compiled.config.protocol
    assert source.config.partition == compiled.config.partition
    assert source.name != compiled.name
