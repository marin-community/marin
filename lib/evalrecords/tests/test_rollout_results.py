# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt
from evalrecords.rollout_results import benchmark_scores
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

BEST_OF_2 = EvaluationProtocol(
    benchmark="puzzles",
    version="1",
    operation="chat_generation",
    sampling=Sampling(temperature=None, top_p=None, top_k=None, max_tokens=None, stop=(), chat_template_kwargs={}),
    trials=TrialPolicy(count=2, seed=None),
    metrics=(
        Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True, trial_aggregation=TrialAggregation.MAX),
    ),
    primary_metric="accuracy",
    summary=SummaryKind.WEIGHTED_MEAN,
)
MEAN_OF_2 = BEST_OF_2.model_copy(update={"metrics": (Metrics.ACCURACY,)})


def write_trials(
    root: str,
    protocol: EvaluationProtocol,
    grades: dict[str, tuple[float, list[float]]],
    *,
    stop_reasons: dict[tuple[str, int], str | None] | None = None,
    groups: dict[str, dict[str, str]] | None = None,
) -> None:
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
                        stop_reason=stop_reasons.get((row, trial)) if stop_reasons is not None else None,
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
                        doc=json.dumps({"groups": (groups or {}).get(row, {})}),
                    )
                    transaction.table("samples").add(sample_to_archive_row(sample, trial_id=f"{DATASET}/{trial}/0"))


# Task "a" has two test inputs, each weighing 1/2; task "b" has one. Input a:0 passes only on its second trial.
TASK_WEIGHTED_GRADES = {"a:0": (0.5, [0.0, 1.0]), "a:1": (0.5, [0.0, 0.0]), "b:0": (1.0, [1.0, 0.0])}


def test_max_passes_an_item_on_any_trial_and_keeps_task_weights(tmp_path):
    root = str(tmp_path / "results")
    write_trials(root, BEST_OF_2, TASK_WEIGHTED_GRADES)
    scores = benchmark_scores(ReadView(root))["puzzles"]
    # Each task weighs 1, so pass@2 = (0.5 * 1 + 0.5 * 0 + 1) / 2.
    assert scores.metrics["accuracy"] == pytest.approx(0.75)
    assert scores.coverage.n_scored == 6
    assert scores.coverage.n_correct == 2


def test_mean_averages_every_trial(tmp_path):
    root = str(tmp_path / "results")
    write_trials(root, MEAN_OF_2, TASK_WEIGHTED_GRADES)
    # pass@1 = (0.5 * 1/2 + 0.5 * 0 + 1/2) / 2.
    score = benchmark_scores(ReadView(root), include_trials=True)["puzzles"]
    assert score.metrics["accuracy"] == pytest.approx(0.375)
    assert score.primary_trials == {
        (DATASET, row, trial): (value, weight)
        for row, (weight, values) in TASK_WEIGHTED_GRADES.items()
        for trial, value in enumerate(values)
    }


def test_max_leaves_out_an_item_missing_a_trial(tmp_path):
    root = str(tmp_path / "results")
    # Item "a" has only its passing first trial, so only "b" and "c" count.
    write_trials(root, BEST_OF_2, {"a": (1.0, [1.0]), "b": (1.0, [0.0, 1.0]), "c": (1.0, [0.0, 0.0])})
    assert benchmark_scores(ReadView(root))["puzzles"].metrics["accuracy"] == pytest.approx(0.5)


def test_max_reports_no_score_until_an_item_has_every_trial(tmp_path):
    root = str(tmp_path / "results")
    # Both items have only their first trial, as when a run starts or stops before any second trial.
    write_trials(root, BEST_OF_2, {"a": (1.0, [1.0]), "b": (1.0, [0.0])})
    scores = benchmark_scores(ReadView(root))["puzzles"]
    assert "accuracy" not in scores.metrics
    assert scores.coverage.n_scored == 2


def test_stop_reason_summary_reports_timeout_and_length_stops_when_complete(tmp_path):
    root = str(tmp_path / "results")
    write_trials(
        root,
        MEAN_OF_2,
        {"a": (1.0, [1.0, 0.0]), "b": (1.0, [0.0, 1.0])},
        stop_reasons={
            ("a", 0): "total_turn_timeout",
            ("a", 1): "length",
            ("b", 0): "total_turn_timeout",
            ("b", 1): "stop",
        },
        groups={"a": {"split": "hard"}, "b": {"split": "easy"}},
    )
    metrics = benchmark_scores(ReadView(root))["puzzles"].metrics
    assert metrics["timeout_stop_count"] == 2
    assert metrics["timeout_stop_fraction"] == pytest.approx(0.5)
    assert metrics["length_stop_count"] == 1
    assert metrics["length_stop_fraction"] == pytest.approx(0.25)
    assert metrics["split=hard/timeout_stop_count"] == 1
    assert metrics["split=hard/timeout_stop_fraction"] == pytest.approx(0.5)
    assert metrics["split=easy/timeout_stop_count"] == 1
    assert metrics["split=easy/timeout_stop_fraction"] == pytest.approx(0.5)

    # Missing stop reason on one attempt suppresses overall stop summaries while keeping complete groups.
    partial_root = str(tmp_path / "partial")
    write_trials(
        partial_root,
        MEAN_OF_2,
        {"a": (1.0, [1.0]), "b": (1.0, [0.0])},
        stop_reasons={("a", 0): "total_turn_timeout", ("b", 0): None},
        groups={"a": {"split": "hard"}, "b": {"split": "easy"}},
    )
    partial_metrics = benchmark_scores(ReadView(partial_root))["puzzles"].metrics
    assert "timeout_stop_count" not in partial_metrics
    assert "timeout_stop_fraction" not in partial_metrics
    assert partial_metrics["split=hard/timeout_stop_count"] == 1
    assert partial_metrics["split=hard/timeout_stop_fraction"] == pytest.approx(1.0)
