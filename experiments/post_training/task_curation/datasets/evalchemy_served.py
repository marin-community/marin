# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evalchemy harness populations the Atlas serves under their own source ids.

The evaluation catalog keys a shot variant to the benchmark's id
(`Evalchemy:gsm8k`). The Atlas serves the zero-shot gsm8k population and the mmlu
smoke population as separate sources, so each is declared here at its served
identity while reusing the catalog's compiled harness recipes instead of
installing a second evalchemy implementation.
"""

from dataclasses import replace

from evalrecords.records import PromptFormat
from taskcompendium.evaluation.spec import LikelihoodNormalization
from taskcompendium.importers.evaluation_harness import HarnessTemplate
from taskcompendium.pipeline.inputs import SourceFormat

from experiments.evaluation.benchmark import ProtocolVariant
from experiments.evaluation.benchmarks.gsm8k import benchmarks as gsm8k_benchmarks
from experiments.evaluation.benchmarks.mmlu import MMLU_REVISION
from experiments.evaluation.preparation import EvaluationCorpusRecipe
from experiments.evaluation.prompt_compilation import lm_eval_multiple_choice
from experiments.post_training.task_curation.datasets.served_license import served_license_receipt
from experiments.post_training.task_curation.pipeline import HfSource
from experiments.post_training.task_curation.source import RlDataSource, TaskFormat

MMLU_SMOKE_FILE = "abstract_algebra/test-00000-of-00001.parquet"
MMLU_SMOKE_POPULATION = 100
EVALCHEMY_VERSION = "2026.11.02"


def _served_identity(
    source: RlDataSource[EvaluationCorpusRecipe], source_id: str, tags: tuple[str, ...]
) -> RlDataSource[EvaluationCorpusRecipe]:
    """Publish a compiled harness source under the Atlas's own identity for it."""
    dataset = source.dataset
    assert dataset is not None
    return replace(
        source,
        info=replace(
            source.info,
            upstream_dataset=source_id.partition(":")[2],
            upstream_name=source_id.partition(":")[2],
            tags=tags,
            license_receipt=served_license_receipt(source_id, dataset),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    )


def gsm8k_zero_shot() -> RlDataSource[EvaluationCorpusRecipe]:
    """The zero-shot gsm8k generation population, compiled with main's harness recipe."""
    benchmark = next(item for item in gsm8k_benchmarks() if item.name == "gsm8k")
    (compiled,) = benchmark.build(ProtocolVariant("harness", 0, PromptFormat.COMPLETION, trials=None))
    recipe = replace(compiled.config.recipe, name="evalchemy-gsm8k-0shot")
    source = replace(compiled, config=replace(compiled.config, recipe=recipe))
    return _served_identity(
        source,
        "Evalchemy:gsm8k-0shot",
        ("eval", "source:evalchemy", "benchmark", "family:short-answer", "task:gsm8k"),
    )


def mmlu_smoke() -> RlDataSource[EvaluationCorpusRecipe]:
    """The 100-row abstract-algebra smoke population, at lm-eval's zero-shot template."""
    source = lm_eval_multiple_choice(
        name="mmlu-smoke",
        benchmark="mmlu",
        source=HfSource("cais/mmlu", MMLU_REVISION, (MMLU_SMOKE_FILE,), SourceFormat.PARQUET),
        template=HarnessTemplate("mmlu", 0, "abstract_algebra"),
        normalizations=(LikelihoodNormalization.RAW,),
        version=EVALCHEMY_VERSION,
        partition="abstract_algebra",
    )
    return _served_identity(
        source,
        "Evalchemy:mmlu-smoke",
        ("eval", "source:evalchemy", "single-turn", "benchmark", "family:likelihood", "task:mmlu_abstract_algebra"),
    )


def sources() -> list[RlDataSource[EvaluationCorpusRecipe]]:
    return [gsm8k_zero_shot(), mmlu_smoke()]
