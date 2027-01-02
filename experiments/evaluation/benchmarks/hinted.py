# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hinted GSM8K and OlympiadBench base-model completion protocols (Hinted Scaling Laws, arXiv 2611.02270).

Each task has an unhinted H = 0 protocol and one protocol per hint method covering
H = 0.1, ..., 1.0. Every hinted item carries ``hint_method`` and ``hint_level`` groups, so the
reducer reports one score per level, such as ``hint_level=0.3/accuracy``. Every row keeps its
``reference_id`` and reference solution in the task evidence. Sampling, stops, output budgets and
trial counts follow the paper's Delphi runs (tatsu-lab/hinted-scaling-laws
``experiments/query_hinted_benchmarks``): temperature 0.4, top-p 1, top-k 1000 for hinted runs and
disabled for H = 0, 512 output tokens, 64 trials at H = 0 and 32 at H > 0 on GSM8K. OlympiadBench,
which the paper does not evaluate, uses the same sampling in the Minerva four-shot format with a
1024-token output budget, 32 trials at H = 0 and 16 at H > 0.

References derive programmatically from the pinned sources. GSM8K (MIT) uses the first 256 test
problems. OlympiadBench (Apache-2.0) uses the text-only English competition math split, whose rows
carry worked solutions; the curated OlympiadBench entry's bundled subset has none to hint from.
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
    GSM8K_SCORER_REVISION,
    GSM8K_SHOTS,
    MINERVA_SCORER_REVISION,
    MINERVA_SHOTS,
    HintMethod,
    convert_hinted_gsm8k,
    convert_hinted_minerva,
    hinted_item,
    read_hinted_gsm8k,
    read_hinted_olympiad,
)
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import Converter

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks.environments import BASIC_GRADER, MATH_GRADER
from experiments.evaluation.benchmarks.gsm8k import GSM8K_SOURCE
from experiments.evaluation.preparation import EvaluationCorpusRecipe
from experiments.evaluation.prompt_compilation import evaluation_source
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import HfSource, RecipeSource
from experiments.post_training.task_curation.source import RlDataSource

GSM8K_VERSION = "2026.11.30"
# Masks the answer in each reference before either hint method, matching it across whitespace and $.
OLYMPIAD_VERSION = "2026.12.12"
PROTOCOL = "hinted"
GSM8K_POOL_FILE = "main/train-00000-of-00001.parquet"
GSM8K_STOPS = ("Question:", "</s>", "<|im_end|>")
MINERVA_STOPS = ("Problem:",)
GSM8K_MAX_TOKENS = 512
# With the reference-length cap below, every H=1 prompt plus this budget fits the 4,096-token context of the
# hero-ladder checkpoints these evals target.
MINERVA_MAX_TOKENS = 1024
HINTED_TEMPERATURE = 0.4
HINTED_TOP_K = 1000
# vLLM reads -1 as "no top-k"; the paper's unhinted runs disable top-k.
UNHINTED_TOP_K = -1
GSM8K_TRIALS = ((HintMethod.NONE, 64), (HintMethod.TRUNCATION, 32), (HintMethod.MASKING, 32))
GSM8K_METRICS = (Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),)
MINERVA_TRIALS = ((HintMethod.NONE, 32), (HintMethod.TRUNCATION, 16), (HintMethod.MASKING, 16))
# math-verify first: it is the primary metric and the reward. lm-eval's Minerva exact match cannot score many
# LaTeX reference answers against themselves, which would read as problems no hint makes solvable.
MINERVA_METRICS = tuple(
    Metric(name=name, kind=MetricKind.BINARY, higher_is_better=True) for name in ("math_verify,none", "exact_match,none")
)
OLYMPIAD_REVISION = "91184b52131e7fc9455fef848035173aea8cc01a"
OLYMPIAD_FILE = "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"
OLYMPIAD_SOURCE = HfSource("Hothan/OlympiadBench", OLYMPIAD_REVISION, (OLYMPIAD_FILE,), SourceFormat.PARQUET)
# Solutions up to this length keep every H=1 prompt within the 3,072 tokens a 4,096-token context leaves
# beside the 1,024-token output budget (longest kept prompt: 3,015 tokens). The cap keeps 658 of 674 problems.
OLYMPIAD_MAX_REFERENCE_CHARS = 5000


def hinted_protocol(
    *,
    benchmark: str,
    version: str,
    method: HintMethod,
    trials: int,
    metrics: tuple[Metric, ...],
    shots: int,
    stop: tuple[str, ...],
    max_tokens: int,
) -> EvaluationProtocol:
    return EvaluationProtocol(
        benchmark=benchmark,
        version=version,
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
        version=protocol.version + "-" + scorer_revision,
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
                    version=GSM8K_VERSION,
                    method=method,
                    trials=trials,
                    metrics=GSM8K_METRICS,
                    shots=GSM8K_SHOTS,
                    stop=GSM8K_STOPS,
                    max_tokens=GSM8K_MAX_TOKENS,
                ),
            )
        )
    return sources


def olympiad_sources() -> list[RlDataSource[EvaluationCorpusRecipe]]:
    sources = []
    for method, trials in MINERVA_TRIALS:
        benchmark = f"olympiadbench-hinted-{method.value}"
        sources.append(
            hinted_source(
                name=benchmark,
                source=replace(
                    OLYMPIAD_SOURCE,
                    read=partial(
                        read_hinted_olympiad,
                        method=method,
                        max_reference_chars=OLYMPIAD_MAX_REFERENCE_CHARS,
                        source_row_prefix=f"{OLYMPIAD_SOURCE.repo}@{OLYMPIAD_REVISION[:8]}",
                    ),
                ),
                inputs={},
                convert=partial(convert_hinted_minerva, benchmark=benchmark),
                scorer_revision=MINERVA_SCORER_REVISION,
                grader=MATH_GRADER,
                protocol=hinted_protocol(
                    benchmark=benchmark,
                    version=OLYMPIAD_VERSION,
                    method=method,
                    trials=trials,
                    metrics=MINERVA_METRICS,
                    shots=MINERVA_SHOTS,
                    stop=MINERVA_STOPS,
                    max_tokens=MINERVA_MAX_TOKENS,
                ),
            )
        )
    return sources


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks([*gsm8k_sources(), *olympiad_sources()], PROTOCOL)
