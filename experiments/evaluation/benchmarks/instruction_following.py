# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Full-population IFEval and IFBench instruction evaluations.

IFEval protocol 2026.11.22.1 grades through verifyit with corrected repeat and language checks.
IFBench keeps its source checkers and protocol.
"""

from functools import partial

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    Metric,
    MetricKind,
    OperationKind,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.importers.evalchemy.grader import scorer_revision
from taskcompendium.importers.evalchemy.instructions import convert_instructions, instruction_item
from taskcompendium.importers.evalchemy.scorers.instruction_spec import InstructionProfile
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks.environments import (
    IFBENCH_GRADER,
    IFEVAL_GRADER,
)
from experiments.evaluation.preparation import EvaluationCorpusRecipe, chat_source, prepare_evaluation
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFBENCH_REVISION = "2e8a48de45ff3bf41242f927254ca81b59ca3ae2"
IFEVAL_METRICS = (
    "prompt_level_strict_acc,none",
    "inst_level_strict_acc,none",
    "prompt_level_loose_acc,none",
    "inst_level_loose_acc,none",
)
IFBENCH_METRICS = (
    "strict_prompt_accuracy",
    "strict_instruction_accuracy",
    "loose_prompt_accuracy",
    "loose_instruction_accuracy",
)


def instruction_following_evaluation(
    *,
    name: str,
    benchmark: str,
    source: HfSource,
    population: int,
    profile: InstructionProfile,
    max_tokens: int | None,
) -> RlDataSource[EvaluationCorpusRecipe]:
    names = IFEVAL_METRICS if profile is InstructionProfile.HARNESS else IFBENCH_METRICS
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset=name,
            upstream_name=name,
            subset=None,
            build_path="Evalchemy",
            origin=SourceOrigin.EVALCHEMY,
            family="instruction-following",
            tags=("eval", "source:evalchemy", "benchmark", "single-turn", "instruction-following"),
            count=population,
        ),
        config=EvaluationCorpusRecipe(
            CurationRecipe(
                name="evalchemy-" + name,
                source=source,
                convert=partial(convert_instructions, profile=profile),
                version=scorer_revision("ifeval" if profile is InstructionProfile.HARNESS else "ifbench"),
                intended_use=IntendedUse.EVAL,
                grader=IFEVAL_GRADER if profile is InstructionProfile.HARNESS else IFBENCH_GRADER,
            ),
            EvaluationProtocol(
                benchmark=benchmark,
                version="2026.11.22.1" if profile is InstructionProfile.HARNESS else "2026.11.29",
                operation=(
                    OperationKind.TEXT_GENERATION
                    if profile is InstructionProfile.HARNESS
                    else OperationKind.CHAT_GENERATION
                ),
                sampling=Sampling(
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_tokens=max_tokens,
                    stop=(),
                    # IFBench runs thinking-on: thinking off, models whose "off" still reasons outscored stronger
                    # models whose reasoning truly stops, so the score tracked the reasoning setting.
                    chat_template_kwargs={} if profile is InstructionProfile.HARNESS else {"enable_thinking": True},
                ),
                trials=TrialPolicy(count=1, seed=None),
                metrics=tuple(
                    Metric(
                        name=name,
                        kind=MetricKind.BINARY if "prompt" in name else MetricKind.CONTINUOUS,
                        higher_is_better=True,
                    )
                    for name in names
                ),
                primary_metric=names[0],
                summary=SummaryKind.WEIGHTED_MEAN,
                expected_population=population,
            ),
            partial(instruction_item, profile=profile),
        ),
        pipeline=prepare_evaluation,
    )


def sources() -> list[RlDataSource[EvaluationCorpusRecipe]]:
    return [
        instruction_following_evaluation(
            name="ifeval",
            benchmark="ifeval",
            source=HfSource("google/IFEval", IFEVAL_REVISION, ("ifeval_input_data.jsonl",), SourceFormat.JSONL),
            population=541,
            profile=InstructionProfile.HARNESS,
            max_tokens=1280,
        ),
        instruction_following_evaluation(
            name="ifbench",
            benchmark="IFBench",
            source=HfSource(
                "allenai/IFBench_test", IFBENCH_REVISION, ("data/train-00000-of-00001.parquet",), SourceFormat.PARQUET
            ),
            population=300,
            profile=InstructionProfile.IFBENCH,
            max_tokens=None,
        ),
    ]


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks(
        [
            *sources(),
            *[
                chat_source(source, {}, response_selection="final_only")
                for source in sources()
                if source.config is not None and source.config.protocol.benchmark == "ifeval"
            ],
        ]
    )
