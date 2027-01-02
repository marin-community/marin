# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh contests: ICPC-style problems from contests held in September to November 2026, solved in C++.

The problems come from NWERC 2026, UKIEPC 2026, BAPC 2026 and DAPC 2026, whose problem packages carry the
``cc by-sa`` license; the dataset is CC BY-SA 4.0. Credit for each problem goes to its contest's jury, and each
row names its contest and authors. Rows include ``contest_date`` and every column that LiveCodeBench Pro's module
reads, and test archives have its layout, so selection, conversion and judging are LiveCodeBench Pro's
(:mod:`experiments.evaluation.benchmarks.livecodebench_pro`). Scores are also reported per contest date.
"""

from functools import partial
from pathlib import Path

from evalrecords.records import TaskEvidence
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_evidence
from taskcompendium.evaluation.spec import (
    EvaluationItem,
    EvaluationProtocol,
    Metrics,
    OperationKind,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.benchmarks import livecodebench_pro
from experiments.evaluation.benchmarks.environments import LIVECODEBENCH_PRO_GRADER
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

DATASET = "xiaoyuanwang/fresh-contest-problems-2026"
REVISION = "c1fc77b9c54e7bc4f2ca733e9f8140fd92a41a23"
PROBLEM_FILES = ("data/test-00000-of-00001.parquet",)
"""The dataset's only split."""
HERE = Path(__file__).parent
TEST_FILES = tuple(f"{problem}.zip" for problem in (HERE / "fresh_contests_tests.txt").read_text().split())
"""Every test archive in the dataset at :data:`REVISION`. They sit at the repository root, where the converter
looks for ``<problem_id>.zip``."""
RESOURCE_BUDGET_BYTES = 200 << 20
"""Above the largest test archive, 90 MiB (problem dapc2026-H-handingover)."""
EVIDENCE_FIELDS = (*livecodebench_pro.EVIDENCE_FIELDS, "contest_date")
TASK_TAGS = ("eval", "source:fresh-contests", "benchmark:fresh-contests", "code")


def fresh_contests_item(task: TaskSpec) -> EvaluationItem:
    """LiveCodeBench Pro's item, also grouped by contest date."""
    item = livecodebench_pro.livecodebench_pro_item(task)
    return item.model_copy(update={"groups": {**item.groups, "contest_date": source_evidence(task)["contest_date"]}})


def source() -> RlDataSource[EvaluationCorpusRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="fresh-contests",
            upstream_name="Fresh contests",
            build_path="Fresh-Contests",
            origin=SourceOrigin.MARIN,
            family="competitive-programming",
            tags=("eval", "source:fresh-contests", "benchmark", "code", "single-turn"),
        ),
        config=EvaluationCorpusRecipe(
            recipe=CurationRecipe(
                name="fresh-contests",
                source=HfSource(
                    DATASET,
                    REVISION,
                    PROBLEM_FILES,
                    SourceFormat.PARQUET,
                    # Bound by keyword so the corpus identity records the list itself.
                    select=partial(livecodebench_pro.offline_judgeable, test_files=TEST_FILES),
                ),
                convert=partial(livecodebench_pro.judged_task, tags=TASK_TAGS, evidence_fields=EVIDENCE_FIELDS),
                # The conversion and grade script are LiveCodeBench Pro's; a bump of its revision rebuilds this corpus.
                version=livecodebench_pro.CONVERSION_REVISION,
                intended_use=IntendedUse.EVAL,
                # The converter reads each archive as bytes; an auxiliary input's format is never parsed.
                inputs={livecodebench_pro.TESTS_INPUT: HfSource(DATASET, REVISION, TEST_FILES, SourceFormat.GENERATED)},
                grader=LIVECODEBENCH_PRO_GRADER,
                resource_budget_bytes=RESOURCE_BUDGET_BYTES,
            ),
            protocol=EvaluationProtocol(
                benchmark="Fresh-Contests",
                version="2026.12.23",
                operation=OperationKind.CHAT_GENERATION,
                sampling=Sampling(
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_tokens=None,
                    stop=(),
                    chat_template_kwargs={"enable_thinking": True},
                ),
                trials=TrialPolicy(count=1, seed=None),
                metrics=(Metrics.ACCURACY,),
                primary_metric="accuracy",
                summary=SummaryKind.MEAN,
            ),
            item_builder=fresh_contests_item,
            protocol_name="official",
            # Test archives reach 90 MiB per problem; an attempt keeps a corpus reference instead of a copy.
            task_evidence=TaskEvidence.REFERENCE,
        ),
        pipeline=prepare_evaluation,
    )


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks([source()])
