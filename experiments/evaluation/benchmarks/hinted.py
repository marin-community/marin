# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hinted GSM8K base-model completion protocols (Hinted Scaling Laws, arXiv 2611.02270).

Each task has an unhinted H = 0 protocol and one protocol per hint method covering
H = 0.1, ..., 1.0. Every hinted item carries ``hint_method`` and ``hint_level`` groups, so the
reducer reports one score per level, such as ``hint_level=0.3/accuracy``. Every row keeps its
``reference_id`` and reference solution in the task evidence. Sampling, stops, output budgets and
trial counts follow the paper's Delphi runs (tatsu-lab/hinted-scaling-laws
``experiments/query_hinted_benchmarks``): temperature 0.4, top-p 1, top-k 1000 for hinted runs and
disabled for H = 0, 512 output tokens, 64 trials at H = 0 and 32 at H > 0.

References derive programmatically from the pinned GSM8K source (MIT), using its first 256 test problems.
"""

from dataclasses import replace
from functools import partial

from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    Metric,
    MetricKind,
    OperationKind,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.importers.tatsu_lab.hinted import (
    GSM8K_HINTED_POPULATION,
    GSM8K_SCORER_REVISION,
    GSM8K_SHOTS,
    HINT_LEVELS,
    HintMethod,
    convert_hinted_gsm8k,
    hinted_item,
    read_hinted_gsm8k,
)
from taskcompendium.pipeline.models import Converter

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks.environments import BASIC_GRADER
from experiments.evaluation.benchmarks.gsm8k import GSM8K_SOURCE
from experiments.evaluation.preparation import EvaluationCorpusRecipe
from experiments.evaluation.prompt_compilation import evaluation_source
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import RecipeSource
from experiments.post_training.task_curation.source import RlDataSource

VERSION = "2026.11.30"
PROTOCOL = "hinted"
GSM8K_POOL_FILE = "main/train-00000-of-00001.parquet"
GSM8K_STOPS = ("Question:", "</s>", "<|im_end|>")
GSM8K_MAX_TOKENS = 512
HINTED_TEMPERATURE = 0.4
HINTED_TOP_K = 1000
# vLLM reads -1 as "no top-k"; the paper's unhinted runs disable top-k.
UNHINTED_TOP_K = -1
GSM8K_TRIALS = ((HintMethod.NONE, 64), (HintMethod.TRUNCATION, 32), (HintMethod.MASKING, 32))
GSM8K_METRICS = (Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),)


def hinted_protocol(
    *,
    benchmark: str,
    method: HintMethod,
    trials: int,
    metrics: tuple[Metric, ...],
    shots: int,
    problems: int,
    stop: tuple[str, ...],
    max_tokens: int,
) -> EvaluationProtocol:
    return EvaluationProtocol(
        benchmark=benchmark,
        version=VERSION,
        operation=OperationKind.TEXT_GENERATION,
        sampling=Sampling(
            temperature=HINTED_TEMPERATURE,
            top_p=1.0,
            top_k=UNHINTED_TOP_K if method is HintMethod.NONE else HINTED_TOP_K,
            max_tokens=max_tokens,
            stop=stop,
            chat_template_kwargs={},
        ),
        trials=TrialPolicy(count=trials, seed=None),
        metrics=metrics,
        primary_metric=metrics[0].name,
        num_fewshot=shots,
        summary=SummaryKind.MEAN,
        expected_population=problems if method is HintMethod.NONE else problems * len(HINT_LEVELS),
    )


def hinted_source(
    *,
    name: str,
    source: RecipeSource,
    inputs: dict[str, RecipeSource],
    convert: Converter,
    scorer_revision: str,
    grader: Environment,
    protocol: EvaluationProtocol,
) -> RlDataSource[EvaluationCorpusRecipe]:
    return evaluation_source(
        name=name,
        source=source,
        inputs=inputs,
        convert=convert,
        version=VERSION + "-" + scorer_revision,
        protocol=protocol,
        item_builder=hinted_item,
        grader=grader,
    )


def gsm8k_sources() -> list[RlDataSource[EvaluationCorpusRecipe]]:
    sources = []
    for method, trials in GSM8K_TRIALS:
        benchmark = f"gsm8k-hinted-{method.value}"
        sources.append(
            hinted_source(
                name=benchmark,
                source=replace(
                    GSM8K_SOURCE,
                    read=partial(
                        read_hinted_gsm8k,
                        method=method,
                        pool_file=GSM8K_POOL_FILE,
                        source_row_prefix=f"{GSM8K_SOURCE.repo}@{GSM8K_SOURCE.revision[:8]}:test",
                    ),
                ),
                inputs={"fewshot": replace(GSM8K_SOURCE, files=(GSM8K_POOL_FILE,))},
                convert=partial(convert_hinted_gsm8k, benchmark=benchmark),
                scorer_revision=GSM8K_SCORER_REVISION,
                grader=BASIC_GRADER,
                protocol=hinted_protocol(
                    benchmark=benchmark,
                    method=method,
                    trials=trials,
                    metrics=GSM8K_METRICS,
                    shots=GSM8K_SHOTS,
                    problems=GSM8K_HINTED_POPULATION,
                    stop=GSM8K_STOPS,
                    max_tokens=GSM8K_MAX_TOKENS,
                ),
            )
        )
    return sources


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks(gsm8k_sources(), PROTOCOL)
