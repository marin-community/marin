# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pytest
from evalrecords.rollout_results import RUN_OBJECT, benchmark_scores, terminal_rollout_attempts
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    RolloutAttempt,
    RolloutGrade,
    RolloutMetric,
    RolloutOutcome,
    RolloutTokenUsage,
    TaskInputRow,
    register_rollout_tables,
)
from finestore.schema import arrow_schema
from finestore.store import DataStore
from rltypes.grading import GraderSource, GradeVerdict, Outcome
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


def write_trials(root: str, protocol: EvaluationProtocol, grades: dict[str, tuple[float, list[float]]]) -> None:
    """Archive one graded attempt per trial; ``grades`` maps a source row to its weight and per-trial scores."""
    with DataStore.open(root) as store:
        register_rollout_tables(store)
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
                    attempt = RolloutAttempt(
                        attempt_id="test-run",
                        rollout_id=f"{DATASET}/{row}/{trial}/0",
                        phase="eval",
                        evaluation=protocol.benchmark,
                        evaluation_step=-1,
                        group_id=f"{DATASET}:{row}",
                        repetition_index=trial,
                        retry_index=0,
                        seed=None,
                        task_id=row,
                        native_uid=row,
                        harness="exact_chat",
                        input_row=TaskInputRow(uri=DATASET, index=ordinal, identity=row),
                        usage=RolloutTokenUsage(prompt_tokens=1, completion_tokens=1),
                        grades=[
                            RolloutGrade(
                                source=GraderSource.TASK_GRADING,
                                status=Outcome.GRADED,
                                score=score,
                                verdict=GradeVerdict.PASS if score >= 1.0 else GradeVerdict.FAIL,
                                method="fixture",
                                metric="accuracy",
                                metric_weights={"accuracy": weight},
                            )
                        ],
                        outcome=RolloutOutcome(status=Outcome.GRADED, reward=score),
                        passed=score >= 1.0,
                        metrics=[RolloutMetric(name="accuracy", value=score)],
                    )
                    transaction.table(ROLLOUT_ATTEMPTS_TABLE).add(attempt.model_dump())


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
    assert benchmark_scores(ReadView(root))["puzzles"].metrics["accuracy"] == pytest.approx(0.375)


def test_max_leaves_out_an_item_missing_a_trial(tmp_path):
    root = str(tmp_path / "results")
    # Item "a" has only its passing first trial, so only "b" and "c" count.
    write_trials(root, BEST_OF_2, {"a": (1.0, [1.0]), "b": (1.0, [0.0, 1.0]), "c": (1.0, [0.0, 0.0])})
    assert benchmark_scores(ReadView(root))["puzzles"].metrics["accuracy"] == pytest.approx(0.5)


def test_terminal_rollout_attempts_and_scores_read_unmigrated_curated_roots_in_memory(tmp_path):
    canonical_root = str(tmp_path / "canonical")
    write_trials(canonical_root, BEST_OF_2, TASK_WEIGHTED_GRADES)

    legacy_root = str(tmp_path / "legacy-curated")
    attempts_schema = pa.schema(
        [
            ("dataset", pa.string()),
            ("task_id", pa.string()),
            ("source_row", pa.string()),
            ("trial", pa.int64()),
            ("retry", pa.int64()),
            ("phase", pa.string()),
            ("seed", pa.int64()),
            ("outcome", pa.string()),
            ("error", pa.string()),
            ("result_blob", pa.string()),
            ("prompt_tokens", pa.int64()),
            ("completion_tokens", pa.int64()),
            ("stop_reason", pa.string()),
        ]
    )
    with DataStore.open(legacy_root) as store:
        store.table(
            SELECTIONS_TABLE, schema=arrow_schema(Selection), primary_key=("dataset", "source_row"), schema_version=1
        )
        store.table(
            "evaluation_attempts",
            primary_key=("dataset", "source_row", "trial", "retry"),
            schema=attempts_schema,
        )
        with store.transaction() as tx:
            tx.write_object(RUN_OBJECT, ReadView(canonical_root).read_blob(RUN_OBJECT))
            for row in ReadView(canonical_root).iter_rows(SELECTIONS_TABLE):
                tx.table(SELECTIONS_TABLE).add({k: v for k, v in row.items() if not k.startswith("_")})
            for row_id, (weight, scores) in TASK_WEIGHTED_GRADES.items():
                for trial, score in enumerate(scores):
                    blob_name = f"evaluation/attempts/{DATASET}/{row_id}/{trial}/0.json"
                    tx.write_object(
                        blob_name,
                        json.dumps(
                            {
                                "outcome": Outcome.GRADED.value,
                                "stop_reason": None,
                                "grade": {
                                    "status": Outcome.GRADED.value,
                                    "reward": score,
                                    "passed": score == 1.0,
                                    "detail": {"metrics": {"accuracy": score}, "metric_weights": {"accuracy": weight}},
                                },
                                "task": {"grader": {"kind": "verifyit"}},
                            }
                        ).encode(),
                    )
                    tx.table("evaluation_attempts").add(
                        {
                            "dataset": DATASET,
                            "task_id": row_id,
                            "source_row": row_id,
                            "trial": trial,
                            "retry": 0,
                            "phase": "finished",
                            "seed": None,
                            "outcome": Outcome.GRADED.value,
                            "error": None,
                            "result_blob": blob_name,
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "stop_reason": None,
                        }
                    )

    before_files = sorted(str(p.relative_to(legacy_root)) for p in (tmp_path / "legacy-curated").rglob("*"))
    legacy_scores = benchmark_scores(ReadView(legacy_root))["puzzles"]
    canonical_scores = benchmark_scores(ReadView(canonical_root))["puzzles"]
    after_files = sorted(str(p.relative_to(legacy_root)) for p in (tmp_path / "legacy-curated").rglob("*"))

    assert after_files == before_files
    assert legacy_scores.coverage == canonical_scores.coverage
    assert legacy_scores.metrics == pytest.approx(canonical_scores.metrics)

    empty_legacy_root = str(tmp_path / "run-without-rollouts")
    with DataStore.open(empty_legacy_root) as store:
        store.write_object(RUN_OBJECT, b'{"datasets": []}')
    assert terminal_rollout_attempts(ReadView(empty_legacy_root)) == {}
