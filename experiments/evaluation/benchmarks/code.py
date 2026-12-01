# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned Python benchmark declarations."""

from dataclasses import replace
from functools import partial

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.evaluation.spec import (
    ChatGeneration,
    EvaluationProtocol,
    Metrics,
    OperationKind,
    Sampling,
    SummaryKind,
    TextGeneration,
    TrialPolicy,
)
from taskcompendium.importers.evalchemy.assets.code_protocol import HUMANEVAL_REQUEST_STOPS
from taskcompendium.importers.evalchemy.code import (
    CODE_REVISION,
    convert_python,
    python_item,
    read_crux,
    read_humaneval_fewshot,
    read_mbpp,
)
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks.environments import PYTHON_GRADER
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HUMANEVAL_FEWSHOT_VERSION = "2026.11.05.3"


def python_source(
    *,
    name: str,
    suite: str,
    source: HfSource,
    population: int,
    max_tokens: int | None,
    chat_template_kwargs: dict[str, bool],
    version: str,
) -> RlDataSource[EvaluationCorpusRecipe]:
    completion = suite == "humaneval"
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset=suite,
            upstream_name=suite,
            subset=None,
            build_path="Evalchemy",
            origin=SourceOrigin.EVALCHEMY,
            family="python-code",
            tags=("eval", "source:evalchemy", "benchmark", "code", "single-turn"),
            count=population,
        ),
        config=EvaluationCorpusRecipe(
            recipe=CurationRecipe(
                name="evalchemy-" + suite,
                source=source,
                convert=partial(convert_python, suite=suite),
                version=CODE_REVISION,
                intended_use=IntendedUse.EVAL,
                grader=PYTHON_GRADER,
            ),
            protocol=EvaluationProtocol(
                benchmark=name,
                version=version,
                operation=OperationKind.TEXT_GENERATION if completion else OperationKind.CHAT_GENERATION,
                sampling=Sampling(
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_tokens=max_tokens,
                    stop=HUMANEVAL_REQUEST_STOPS if completion else (),
                    chat_template_kwargs=chat_template_kwargs,
                ),
                trials=TrialPolicy(count=1, seed=None),
                num_fewshot=0 if completion else None,
                metrics=(Metrics.ACCURACY,),
                primary_metric="accuracy",
                summary=SummaryKind.MEAN,
                expected_population=population,
            ),
            item_builder=partial(
                python_item,
                generation=TextGeneration() if completion else ChatGeneration(response_selection="final_only"),
            ),
        ),
        pipeline=prepare_evaluation,
    )


def sources() -> list[RlDataSource[EvaluationCorpusRecipe]]:
    return [
        python_source(
            name="humaneval",
            suite="humaneval",
            source=HfSource(
                "openai/openai_humaneval",
                "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                ("openai_humaneval/test-00000-of-00001.parquet",),
                SourceFormat.PARQUET,
            ),
            population=164,
            max_tokens=1024,
            chat_template_kwargs={},
            version="2026.11.02",
        ),
        python_source(
            name="HumanEvalPlus",
            suite="humanevalplus",
            source=HfSource(
                "evalplus/humanevalplus",
                "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
                ("test.jsonl",),
                SourceFormat.JSONL,
            ),
            population=164,
            max_tokens=None,
            chat_template_kwargs={"enable_thinking": False},
            version="2026.11.02",
        ),
        python_source(
            name="MBPPPlus",
            suite="mbppplus",
            source=HfSource(
                "evalplus/mbppplus",
                "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                ("data/test-00000-of-00001-d5781c9c51e02795.parquet",),
                SourceFormat.PARQUET,
                read=read_mbpp,
            ),
            population=378,
            max_tokens=None,
            chat_template_kwargs={"enable_thinking": False},
            version="2026.11.02",
        ),
        python_source(
            name="CruxEval",
            suite="cruxeval",
            source=HfSource(
                "cruxeval-org/cruxeval",
                "b96af0450242eb4da433032b90998f25588a5d0f",
                ("test.jsonl",),
                SourceFormat.JSONL,
                read=read_crux,
            ),
            population=1600,
            max_tokens=None,
            # CruxEval runs thinking-on so the reasoning parser keeps step-by-step execution out of the graded answer.
            chat_template_kwargs={"enable_thinking": True},
            version="2026.11.30.1",
        ),
    ]


def fewshot_sources() -> list[RlDataSource[EvaluationCorpusRecipe]]:
    human = next(source for source in sources() if source.name == "evalchemy-humaneval")
    dataset = human.config
    assert dataset is not None and isinstance(dataset.recipe.source, HfSource)
    return [
        replace(
            human,
            info=replace(human.info, variant="10shot", build_path="Checkpoint"),
            config=replace(
                dataset,
                recipe=replace(
                    dataset.recipe,
                    name="checkpoint-humaneval-10shot",
                    version=HUMANEVAL_FEWSHOT_VERSION + "-" + dataset.recipe.version,
                    source=replace(dataset.recipe.source, read=read_humaneval_fewshot),
                ),
                protocol=dataset.protocol.model_copy(
                    update={
                        "benchmark": "humaneval-10shot",
                        "num_fewshot": 10,
                        "version": HUMANEVAL_FEWSHOT_VERSION,
                    }
                ),
            ),
        )
    ]


def benchmarks() -> list[EvaluationBenchmark]:
    return [
        *fixed_benchmarks(sources()),
        *fixed_benchmarks(fewshot_sources(), "evalchemy", {"humaneval-10shot": "humaneval"}),
    ]
