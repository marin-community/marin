# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RULER (NVIDIA/RULER), pinned as a rendered task set rather than generated at build time.

Source: https://huggingface.co/datasets/self-long/RULER-llama3-1M, pinned at ``5da49ee`` (MIT). The
upstream project publishes generators plus the Paul Graham essays, SQuAD and HotpotQA inputs
(Apache-2.0), not rendered data; this release is a complete 13-task render at nine target lengths
including the 256k band the curriculum needs. Two deviations from the reference harness are
recorded here because they move scores:

1. The rendered rows carry a llama-3 chat wrapper; ``ruler_prompt`` strips it, leaving RULER's own
   input (haystack, question and answer prefix) so the served model's own chat template applies.
2. The reference decodes greedily with a per-task ``max_new_tokens`` cap. Marin scores one greedy
   trial per item with a 512-token cap and no reasoning, and reads the whole reply, which is what
   upstream's substring metrics do.

Scores are therefore comparable across Marin runs and to each other, not to the paper's table.
"""

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.evaluation.spec import (
    CohortOrder,
    CohortPolicy,
    EvaluationProtocol,
    Metric,
    MetricKind,
    OperationKind,
    Sampling,
    SummaryKind,
    TaskGroup,
    TrialPolicy,
)
from taskcompendium.importers.evalchemy.grader import scorer_revision
from taskcompendium.importers.ruler import (
    LENGTH_SUFFIX_TOKENS,
    RULER_LENGTH_LABEL,
    RULER_METRICS,
    RULER_TASK_LABEL,
    convert_ruler,
    read_ruler,
    ruler_item,
)
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks.environments import BASIC_GRADER
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

RULER_REVISION = "5da49e4000224d3289ffb14fc32cbd20211765ed"
RULER_TASKS = tuple(RULER_METRICS)
RULER_LENGTHS = ("32k", "64k", "128k", "256k")
RULER_LENGTH_TOKENS = {length: LENGTH_SUFFIX_TOKENS[length] for length in RULER_LENGTHS}
RULER_CONTEXT_WINDOW = 262_144
RULER_RESOURCE_BYTES = 64 * 1024 * 1024
VERSION = "2026.12.22"
# The rendered rows pin one shard per task and length. A 512-token reply cap keeps a looping model
# from spending the whole window re-reading its haystack.
RULER_SAMPLING = Sampling(
    temperature=0.0,
    top_p=None,
    top_k=None,
    max_tokens=512,
    stop=(),
    chat_template_kwargs={"enable_thinking": False},
)


def ruler_files(lengths: tuple[str, ...] = RULER_LENGTHS) -> tuple[str, ...]:
    return tuple(f"{task}_{length}/validation-00000-of-00001.parquet" for length in lengths for task in RULER_TASKS)


def ruler_cohort(lengths: tuple[str, ...] = RULER_LENGTHS) -> CohortPolicy:
    """One group per task and length, so a limited run samples every task in turn."""
    return CohortPolicy(
        groups=tuple(
            TaskGroup(
                labels={RULER_TASK_LABEL: task, RULER_LENGTH_LABEL: str(RULER_LENGTH_TOKENS[length])},
                minimum_context=RULER_LENGTH_TOKENS[length],
            )
            for length in lengths
            for task in RULER_TASKS
        ),
        order=CohortOrder.ROUND_ROBIN,
    )


def ruler_source(lengths: tuple[str, ...]) -> RlDataSource[EvaluationCorpusRecipe]:
    benchmark = "RULER"
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="RULER",
            upstream_name="RULER",
            variant="+".join(lengths),
            subset=None,
            build_path="self-long",
            origin=SourceOrigin.NVIDIA,
            family="long-context",
            tags=("eval", "benchmark:RULER", "long-context", "synthetic", "retrieval"),
        ),
        config=EvaluationCorpusRecipe(
            CurationRecipe(
                name="eval-ruler-" + "-".join(lengths),
                source=HfSource(
                    "self-long/RULER-llama3-1M",
                    RULER_REVISION,
                    ruler_files(lengths),
                    SourceFormat.PARQUET,
                    read=read_ruler,
                ),
                convert=convert_ruler,
                version=VERSION + "-" + scorer_revision("ruler"),
                intended_use=IntendedUse.EVAL,
                resource_budget_bytes=RULER_RESOURCE_BYTES,
                grader=BASIC_GRADER,
            ),
            EvaluationProtocol(
                benchmark=benchmark,
                version=VERSION,
                operation=OperationKind.CHAT_GENERATION,
                sampling=RULER_SAMPLING,
                trials=TrialPolicy(count=1, seed=None),
                metrics=(
                    Metric(name="accuracy", kind=MetricKind.CONTINUOUS, higher_is_better=True),
                    Metric(name="all_references", kind=MetricKind.BINARY, higher_is_better=True),
                    Metric(name="any_reference", kind=MetricKind.BINARY, higher_is_better=True),
                ),
                primary_metric="accuracy",
                summary=SummaryKind.MEAN,
                context_window=RULER_CONTEXT_WINDOW,
                cohort=ruler_cohort(lengths),
            ),
            ruler_item,
        ),
        pipeline=prepare_evaluation,
    )


def benchmarks() -> list[EvaluationBenchmark]:
    """One ``ruler`` benchmark with a protocol per window a run may serve, as MRCR publishes bins."""
    return [
        *fixed_benchmarks([ruler_source(("32k", "64k", "128k"))], "202k", {"RULER": "ruler"}),
        *fixed_benchmarks([ruler_source(("256k",))], "256k", {"RULER": "ruler"}),
    ]
