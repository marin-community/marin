# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from evalrecords.records import BenchmarkMetricRef
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt
from evalrecords.rollout_results import benchmark_scores, upgraded_protocol
from finestore.eval import EvalSample, EvaluationStore, Grading, SampleKind, sample_to_archive_row
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection
from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    Metric,
    MetricKind,
    Metrics,
    Sampling,
    SummaryKind,
    TrialAggregation,
    TrialPolicy,
)

DATASET = "dataset"

PASS_AT_2 = EvaluationProtocol(
    benchmark="puzzles",
    version="1",
    operation="chat_generation",
    sampling=Sampling(temperature=None, top_p=None, top_k=None, max_tokens=None, stop=(), chat_template_kwargs={}),
    trials=TrialPolicy(count=2, seed=None),
    metrics=(
        Metric(
            name="pass_at_2",
            kind=MetricKind.BINARY,
            higher_is_better=True,
            trial_aggregation=TrialAggregation.PASS_AT_K,
            of="accuracy",
            k=2,
        ),
        Metrics.ACCURACY,
    ),
    primary_metric="pass_at_2",
    summary=SummaryKind.WEIGHTED_MEAN,
)


def write_trials(root: str, protocol: EvaluationProtocol, grades: dict[str, tuple[float, list[float]]]) -> None:
    """Archive one graded attempt per trial; ``grades`` maps a source row to its weight and per-trial scores."""
    with DataStore.open(root) as store:
        EvaluationStore(store)
        store.table(
            ATTEMPTS_TABLE,
            schema=arrow_schema(Attempt),
            primary_key=("dataset", "source_row", "trial", "retry", "phase"),
            schema_version=1,
        )
        store.table(
            SELECTIONS_TABLE, schema=arrow_schema(Selection), primary_key=("dataset", "source_row"), schema_version=1
        )
        with store.transaction() as transaction:
            transaction.write_object(
                RUN_OBJECT,
                json.dumps(
                    {
                        "datasets": [
                            {
                                "dataset": DATASET,
                                "protocol": protocol.model_dump(mode="json"),
                                "manifest": {"rows": len(grades), "source_dataset": "puzzles", "source_revision": "pin"},
                            }
                        ]
                    }
                ).encode(),
            )
            for ordinal, (row, (weight, scores)) in enumerate(grades.items()):
                transaction.table(SELECTIONS_TABLE).add(
                    Selection(
                        dataset=DATASET,
                        source_row=row,
                        source_ordinal=ordinal,
                        status="selected",
                        reason=None,
                        rank=ordinal,
                        context_window=1024,
                        max_tokens=16,
                        prompt_tokens=1,
                        reference_tokens=None,
                    ).model_dump(mode="json")
                )
                for trial, score in enumerate(scores):
                    attempt = Attempt(
                        dataset=DATASET,
                        task_id=row,
                        source_row=row,
                        trial=trial,
                        retry=0,
                        phase="finished",
                        seed=None,
                        outcome="graded",
                        error=None,
                        result_blob="evidence",
                        prompt_tokens=1,
                        completion_tokens=1,
                    )
                    transaction.table(ATTEMPTS_TABLE).add(attempt.model_dump(mode="json"))
                    sample = EvalSample(
                        task=protocol.benchmark,
                        doc_id=row,
                        kind=SampleKind.GENERATION,
                        output="grid",
                        metrics={"accuracy": score},
                        grading=Grading(
                            method="fixture",
                            metric="accuracy",
                            score=score,
                            detail=json.dumps({"detail": {"metric_weights": {"accuracy": weight}}}),
                        ),
                        doc=json.dumps({"groups": {}}),
                    )
                    transaction.table("samples").add(sample_to_archive_row(sample, trial_id=f"{DATASET}/{trial}/0"))


def test_pass_at_k_passes_an_item_on_any_trial_and_keeps_task_weights(tmp_path):
    root = str(tmp_path / "results")
    # Task "a" has two test inputs, each weighing 1/2; task "b" has one. Input a:0 passes only on its second trial.
    write_trials(root, PASS_AT_2, {"a:0": (0.5, [0.0, 1.0]), "a:1": (0.5, [0.0, 0.0]), "b:0": (1.0, [1.0, 0.0])})
    scores = benchmark_scores(ReadView(root))["puzzles"]
    # Each task weighs 1, so pass@2 = (0.5 * 1 + 0.5 * 0 + 1) / 2 (unweighted: 2/3) and pass@1 = (0.25 + 0 + 0.5) / 2.
    assert scores.metrics["pass_at_2"] == pytest.approx(0.75)
    assert scores.metrics["accuracy"] == pytest.approx(0.375)
    assert scores.coverage.n_scored == 6
    assert scores.coverage.n_correct == 2


def test_pass_at_k_leaves_out_an_item_missing_a_trial(tmp_path):
    root = str(tmp_path / "results")
    # Item "a" has only its passing first trial; it is not a pass@2 observation, so only "b" counts.
    write_trials(root, PASS_AT_2, {"a": (1.0, [1.0]), "b": (1.0, [0.0, 1.0]), "c": (1.0, [0.0, 0.0])})
    scores = benchmark_scores(ReadView(root))["puzzles"]
    assert scores.metrics["pass_at_2"] == pytest.approx(0.5)


def test_a_pass_at_k_metric_stored_under_its_earlier_name_reads_as_its_trial_aggregation():
    stored = PASS_AT_2.model_dump(mode="json")
    stored["metrics"][0] = {"name": "pass_at_2", "kind": "binary", "higher_is_better": True, "any_trial_of": "accuracy"}

    protocol = EvaluationProtocol.model_validate(upgraded_protocol(stored))
    metric = BenchmarkMetricRef.model_validate(
        {
            "name": "pass_at_2",
            "source_name": "pass_at_2",
            "kind": "binary",
            "higher_is_better": True,
            "any_trial_of": "accuracy",
        }
    )

    assert protocol == PASS_AT_2
    assert (metric.trial_aggregation, metric.of) == (TrialAggregation.PASS_AT_K, "accuracy")


def test_a_run_whose_trial_count_differs_from_its_pass_at_k_is_not_scored(tmp_path):
    root = str(tmp_path / "results")
    # A trial-count override that bypasses validation still reaches the stored run descriptor.
    one_trial = PASS_AT_2.model_copy(update={"trials": TrialPolicy(count=1, seed=None)})
    write_trials(root, one_trial, {"a": (1.0, [1.0])})
    with pytest.raises(ValueError):
        benchmark_scores(ReadView(root))
