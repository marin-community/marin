# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Artificial Analysis Long Context Reasoning (AA-LCR), 100 questions over ~100k-token document sets.

Source: https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR, pinned at ``9a77ef5``
(version 1.1 of the questions and answer keys). The question set is Apache-2.0; the document set
is a text rendering of publicly available reports over which the publisher claims no license.

Reference implementation: Artificial Analysis's own harness is not published. The scoring
protocol is published in the dataset card (version 1.1): an LLM equality checker, whose system
and user prompts ``aa_lcr_spec`` reproduces verbatim. The prompt presentation of the documents is
not published, so ``render_aa_lcr_prompt`` states Marin's choice explicitly: every document in the
row's declared order inside ``<document name=...>`` tags, then the question. Scores are therefore
not directly comparable with the AA leaderboard, which also uses a specific closed judge
(GPT-5.6 Luna medium); runs name their own judge.
"""

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.evaluation.spec import (
    ContextPolicy,
    EvaluationProtocol,
    Metrics,
    OperationKind,
    OutputFit,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.importers.aa_lcr import (
    ARCHIVE_FILENAME,
    MAX_EXPECTED_INPUT_TOKENS,
    aa_lcr_item,
    convert_aa_lcr,
    read_aa_lcr,
)
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.preparation import EvaluationCorpusRecipe, prepare_evaluation
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, UrlSource
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

AA_LCR_REVISION = "9a77ef56b717057ade24ceab4d273712a0b4f19e"
AA_LCR_DATASET = "AA-LCR_Dataset.csv"
AA_LCR_DOCUMENTS_SHA256 = "5e839249826f6b9bd5324f0d139089c9dc481ccb3f212a6dfad00c51045d9d8a"
AA_LCR_DOCUMENTS_URL = (
    f"https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/{AA_LCR_REVISION}/"
    "extracted_text/AA-LCR_extracted-text.zip"
)
VERSION = "2026.12.30"
# Every question carries a ~100k-token document set. The pinned CSV's largest ``input_tokens`` is
# 114,563, so fit that bound and the benchmark stays available to a 128k-served model rather than
# only to a 262k one. The reader rejects any row over the same bound.
AA_LCR_CONTEXT_WINDOW = MAX_EXPECTED_INPUT_TOKENS


def aa_lcr_source() -> RlDataSource[EvaluationCorpusRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="AA-LCR",
            upstream_name="AA-LCR",
            subset=None,
            build_path="ArtificialAnalysis",
            origin=SourceOrigin.ARTIFICIAL_ANALYSIS,
            family="long-context",
            tags=("eval", "benchmark:AA-LCR", "long-context", "llm-judge", "multi-document"),
        ),
        config=EvaluationCorpusRecipe(
            CurationRecipe(
                name="eval-aa-lcr",
                source=HfSource(
                    "ArtificialAnalysis/AA-LCR",
                    AA_LCR_REVISION,
                    (AA_LCR_DATASET,),
                    SourceFormat.CSV,
                    read=read_aa_lcr,
                ),
                inputs={
                    "documents": UrlSource(
                        AA_LCR_DOCUMENTS_URL,
                        AA_LCR_DOCUMENTS_SHA256,
                        ARCHIVE_FILENAME,
                        SourceFormat.GENERATED,
                    )
                },
                convert=convert_aa_lcr,
                version=VERSION,
                intended_use=IntendedUse.EVAL,
            ),
            EvaluationProtocol(
                benchmark="AA-LCR",
                requires_judge=True,
                version=VERSION,
                operation=OperationKind.CHAT_GENERATION,
                sampling=Sampling(
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_tokens=16_384,
                    stop=(),
                    chat_template_kwargs={"enable_thinking": True},
                ),
                trials=TrialPolicy(count=1, seed=None),
                metrics=Metrics.CLASSIFICATION,
                primary_metric="accuracy",
                summary=SummaryKind.CLASSIFICATION,
                context_window=AA_LCR_CONTEXT_WINDOW,
                # The reference asks for reasoning followed by one committed answer, so the reply
                # needs room beyond the documents.
                context_policy=ContextPolicy(output_fit=OutputFit.REQUIRE, context_reserve=0),
            ),
            aa_lcr_item,
        ),
        pipeline=prepare_evaluation,
    )


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks([aa_lcr_source()], "chat")
