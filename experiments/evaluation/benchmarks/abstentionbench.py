# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AbstentionBench, following facebookresearch/AbstentionBench at e291841.

Source: a Parquet snapshot of ``facebook/AbstentionBench`` (loader commit af06080), without the gated
``gpqa_abstain`` split. License CC-BY-NC-4.0, evaluation only. The reference judge is Llama 3.1 8B
Instruct; scores are comparable only under the same judge. The model samples with the think block on,
matching the reasoning cold-start SFT model; like the reference, the judge reads only the final answer.
"""

from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    Metric,
    MetricKind,
    Metrics,
    OperationKind,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.importers.abstentionbench import SPLITS, abstentionbench_item, convert_abstentionbench
from taskcompendium.pipeline.inputs import SourceFormat

from experiments.evaluation.benchmark import EvaluationBenchmark, fixed_benchmarks
from experiments.evaluation.preparation import EvaluationCorpusRecipe
from experiments.evaluation.prompt_compilation import evaluation_source
from experiments.post_training.task_curation.pipeline import HfSource
from experiments.post_training.task_curation.source import RlDataSource

VERSION = "2026.12.12"
BENCHMARK = "abstentionbench"
ABSTENTIONBENCH_REVISION = "693e80c53a7f6aa19db815561b7dc2b3412a02a7"
ABSTENTIONBENCH_POPULATION = 35855
# Same cap as simpleqa-verified-thinking. The reference instead stops reasoning at 4,000 tokens and forces an answer.
MAX_TOKENS = 16384


def abstentionbench_source() -> RlDataSource[EvaluationCorpusRecipe]:
    protocol = EvaluationProtocol(
        benchmark=BENCHMARK,
        requires_judge=True,
        version=VERSION,
        operation=OperationKind.CHAT_GENERATION,
        sampling=Sampling(
            temperature=0.8,
            top_p=0.95,
            top_k=None,
            # A reply with no final answer at the cap scores 0 without a judge call (see the importer).
            max_tokens=MAX_TOKENS,
            stop=(),
            chat_template_kwargs={"enable_thinking": True},
        ),
        trials=TrialPolicy(count=1, seed=None),
        metrics=(Metrics.ACCURACY, Metric(name="abstained", kind=MetricKind.BINARY, higher_is_better=False)),
        primary_metric="accuracy",
        summary=SummaryKind.MEAN,
        expected_population=ABSTENTIONBENCH_POPULATION,
    )
    return evaluation_source(
        name=BENCHMARK,
        source=HfSource(
            "ymerkli/AbstentionBench",
            ABSTENTIONBENCH_REVISION,
            tuple(f"data/{split}-00000-of-00001.parquet" for split in SPLITS),
            SourceFormat.PARQUET,
        ),
        convert=convert_abstentionbench,
        version=VERSION,
        protocol=protocol,
        item_builder=abstentionbench_item,
        grader=None,
    )


def benchmarks() -> list[EvaluationBenchmark]:
    return fixed_benchmarks([abstentionbench_source()], "chat")
