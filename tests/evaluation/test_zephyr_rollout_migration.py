# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pytest
from click.testing import CliRunner
from evalrecords.records import (
    CuratedRef,
    CuratedSettings,
    EvalRef,
    EvalRunRecord,
    HardwareRef,
    ModelRef,
    Provenance,
    RunStatus,
    read_record,
    record_path,
    write_record,
)
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt, AttemptPhase
from evalrecords.rollout_results import benchmark_scores, score_curated_record
from finestore.eval import (
    ARCHIVE_SAMPLES_TABLE,
    Choice,
    EvalSample,
    EvaluationStore,
    Grading,
    Message,
    SampleKind,
    sample_to_archive_row,
    write_sample_parquet,
)
from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    ModelGeneration,
    RolloutAttempt,
    RolloutConversation,
    RolloutGrade,
    RolloutOutcome,
    read_rollout_attempts,
    read_rollout_conversations,
    register_rollout_tables,
    rollout_message,
)
from finestore.rl.run_records import (
    ATTEMPTS_TABLE as RL_ATTEMPTS_TABLE,
)
from finestore.rl.run_records import (
    EVALUATION_TRACES_TABLE,
    EVALUATIONS_TABLE,
    METRICS_TABLE,
    AttemptRecord,
    EvaluationAnswerRow,
    EvaluationTaskRow,
    EvaluationTraceFailure,
    EvaluationTraceRow,
    EvaluationTraceVerification,
    MetricRow,
    register_run_tables,
    update_attempt,
)
from finestore.rl.strata import TaskStrata
from finestore.schema import arrow_schema
from finestore.store import DataStore
from fray.local_backend import LocalClient
from fsspec.core import url_to_fs
from rltypes.grading import GraderSource, GradeVerdict, Outcome
from rltypes.rollouts import ChatMessage as RolloutChatMessage
from rltypes.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, Selection
from taskcompendium.evaluation.spec import (
    EVALUATION_SCHEMA_VERSION,
    EvaluationProtocol,
    LikelihoodMetric,
    Metric,
    MetricKind,
    Metrics,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.identity import canonical_sha256

from experiments.evaluation.migrations import zephyr_migrate_rollouts as migration
from experiments.evaluation.migrations.zephyr_migrate_rollouts import (
    MigrationKind,
    MigrationStatus,
    MigrationTarget,
    StoragePartition,
    group_targets_by_partition,
    migrate_curated_eval_root,
    resolve_partition,
    run_migration,
)
from experiments.evaluation.migrations.zephyr_migrate_rollouts import (
    main as migration_cli,
)
from experiments.post_training.rl_scoring import answer_table, answer_table_from_rollouts

_MARINA_APPS = str(Path(__file__).resolve().parents[2] / "infra" / "marina" / "apps")
if _MARINA_APPS not in sys.path:
    sys.path.insert(0, _MARINA_APPS)

from evaldash import samples as evaldash_samples  # noqa: E402

CHAT_DATASET = "dataset-chat-sha"
MC_DATASET = "dataset-mc-sha"

CHAT_PROTOCOL = EvaluationProtocol(
    benchmark="math_chat",
    version="1",
    operation="chat_generation",
    sampling=Sampling(temperature=0.0, top_p=1.0, top_k=None, max_tokens=64, stop=(), chat_template_kwargs={}),
    trials=TrialPolicy(count=1, seed=42),
    metrics=(Metrics.ACCURACY,),
    primary_metric="accuracy",
    summary=SummaryKind.WEIGHTED_MEAN,
)

MC_PROTOCOL = EvaluationProtocol(
    benchmark="mmlu_mc",
    version="1",
    operation="choice_likelihood",
    sampling=None,
    trials=TrialPolicy(count=1, seed=42),
    metrics=(Metric(name="accuracy", kind=MetricKind.BINARY, higher_is_better=True),),
    likelihood_metrics=(LikelihoodMetric(name="accuracy", normalization="raw"),),
    primary_metric="accuracy",
    summary=SummaryKind.MEAN,
)


def _v3_protocol_dict(protocol: EvaluationProtocol, expected_population: int) -> dict:
    payload = protocol.model_dump(mode="json")
    payload["schema_version"] = 3
    payload["expected_population"] = expected_population
    return payload


def _build_legacy_curated_eval_root(root: Path) -> None:
    """Create a legacy curated evaluation archive exercising steps, canonical blobs, retries, and likelihood."""
    run_doc = {
        "schema_version": 1,
        "driver_revision": "2026.12.01",
        "config": {
            "model": {
                "name": "test-model",
                "revision": "rev-1",
                "tokenizer": "test-tok",
                "tokenizer_revision": "rev-1",
                "context_window": 4096,
                "serving": {},
            },
            "max_tokens": 64,
            "limits": {},
        },
        "datasets": [
            {
                "root": "gs://unused/math_chat",
                "dataset": CHAT_DATASET,
                "protocol": _v3_protocol_dict(CHAT_PROTOCOL, expected_population=2),
                "manifest": {"rows": 2, "source_dataset": "math_chat", "source_revision": "pin-1"},
            },
            {
                "root": "gs://unused/mmlu_mc",
                "dataset": MC_DATASET,
                "protocol": _v3_protocol_dict(MC_PROTOCOL, expected_population=1),
                "manifest": {"rows": 1, "source_dataset": "mmlu_mc", "source_revision": "pin-2"},
            },
        ],
    }

    with DataStore.open(str(root), writer_id="test-fixture") as store:
        EvaluationStore(store)
        store.table(
            ATTEMPTS_TABLE,
            schema=arrow_schema(Attempt),
            primary_key=("dataset", "source_row", "trial", "retry", "phase"),
            schema_version=1,
        )
        store.table(
            SELECTIONS_TABLE,
            schema=arrow_schema(Selection),
            primary_key=("dataset", "source_row"),
            schema_version=1,
        )

        with store.unbounded_transaction() as tx:
            tx.write_object(RUN_OBJECT, json.dumps(run_doc).encode())
            selections = [
                Selection(
                    dataset=CHAT_DATASET,
                    source_row="row-0",
                    source_ordinal=0,
                    status="selected",
                    reason=None,
                    rank=0,
                    context_window=4096,
                    max_tokens=64,
                    prompt_tokens=10,
                    reference_tokens=None,
                ),
                Selection(
                    dataset=CHAT_DATASET,
                    source_row="row-1",
                    source_ordinal=1,
                    status="selected",
                    reason=None,
                    rank=1,
                    context_window=4096,
                    max_tokens=64,
                    prompt_tokens=12,
                    reference_tokens=None,
                ),
                Selection(
                    dataset=MC_DATASET,
                    source_row="mc-0",
                    source_ordinal=0,
                    status="selected",
                    reason=None,
                    rank=0,
                    context_window=4096,
                    max_tokens=None,
                    prompt_tokens=8,
                    reference_tokens=None,
                ),
            ]
            tx.table(SELECTIONS_TABLE).extend(s.model_dump(mode="json") for s in selections)

            # 1) STARTED row for row-0 (must be dropped by migration)
            tx.table(ATTEMPTS_TABLE).add(
                Attempt(
                    dataset=CHAT_DATASET,
                    task_id="task-0",
                    source_row="row-0",
                    trial=0,
                    retry=0,
                    phase=AttemptPhase.STARTED,
                    seed=42,
                    outcome=None,
                    error=None,
                    result_blob=None,
                    prompt_tokens=None,
                    completion_tokens=None,
                ).model_dump(mode="json")
            )

            # 2) FINISHED retry 0 for row-0: INFRA_ERROR with legacy "steps" blob & failure
            blob_r0_retry0 = "evaluation/attempts/row0_retry0.json"
            req_r0 = {"messages": [{"role": "user", "content": "What is 2+2?"}], "options": {"temperature": 0.0}}
            tx.write_object(
                blob_r0_retry0,
                json.dumps(
                    {
                        "item": {
                            "source_row": "row-0",
                            "source_ordinal": 0,
                            "groups": {"topic": "algebra"},
                            "operation": {"kind": "chat_generation"},
                        },
                        "grade": {
                            "status": "infra_error",
                            "reward": None,
                            "error": "judge timeout",
                            "passed": None,
                            "detail": None,
                            "diagnostics": {"judge_attempt": 1},
                        },
                        "conversations": [
                            {
                                "messages": [
                                    {"role": "user", "content": "What is 2+2?"},
                                    {"role": "assistant", "content": "4"},
                                ],
                                "steps": [
                                    {
                                        "message_index": 1,
                                        "request_options": {"temperature": 0.0},
                                        "turn": {
                                            "message": {"role": "assistant", "content": "4"},
                                            "prompt_token_ids": [1, 2],
                                            "response_token_ids": [3],
                                            "stop_reason": "stop",
                                            "text": "4",
                                            "metadata": {
                                                "reasoning": "2 plus 2 equals 4",
                                                "evaluation_raw_message": {"role": "assistant", "content": "4"},
                                                "evaluation_request": req_r0,
                                            },
                                            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                                        },
                                    }
                                ],
                            }
                        ],
                        "stop_reason": "stop",
                        "failure": (
                            ErrorIdentity(
                                exception_type="TimeoutError",
                                category=ErrorCategory.INFRASTRUCTURE,
                                operation="grade",
                                retry_disposition=RetryDisposition.TRANSIENT,
                            ).model_dump(mode="json")
                        ),
                        "failure_evidence": {"timeout_seconds": 30},
                        "options": {"temperature": 0.0, "max_tokens": 64},
                        "reused_response_from_run": {"root": "gs://prev/run", "run": "prev-sha"},
                    }
                ).encode(),
            )
            tx.table(ATTEMPTS_TABLE).add(
                Attempt(
                    dataset=CHAT_DATASET,
                    task_id="task-0",
                    source_row="row-0",
                    trial=0,
                    retry=0,
                    phase=AttemptPhase.FINISHED,
                    seed=42,
                    outcome=Outcome.INFRA_ERROR,
                    error="judge timeout",
                    result_blob=blob_r0_retry0,
                    prompt_tokens=10,
                    completion_tokens=4,
                    stop_reason="stop",
                ).model_dump(mode="json")
            )
            tx.table(ARCHIVE_SAMPLES_TABLE).add(
                sample_to_archive_row(
                    EvalSample(
                        task="math_chat",
                        doc_id="task-0",
                        kind=SampleKind.GENERATION,
                        prompt_messages=[Message(role="user", content="What is 2+2?")],
                        output="4",
                        grading=Grading(method="taskcompendium:verify", metric="accuracy", score=None, passed=None),
                        metrics={},
                        doc=json.dumps({"source": "row-0", "groups": {"topic": "algebra"}}),
                    ),
                    trial_id=f"{CHAT_DATASET}/0/0",
                )
            )

            # 3) FINISHED retry 1 for row-0: GRADED with canonical RolloutConversation blob
            blob_r0_retry1 = "evaluation/attempts/row0_retry1.json"
            canonical_conv = RolloutConversation(
                attempt_id="old-attempt",
                rollout_id="old-rollout",
                conversation_index=0,
                messages=[
                    rollout_message(RolloutChatMessage(role="user", content="What is 2+2?")),
                    rollout_message(
                        RolloutChatMessage(role="assistant", content="4"),
                        ModelGeneration(
                            prompt_token_ids=[1, 2],
                            response_token_ids=[3],
                            stop_reason="stop",
                            reasoning="simple addition",
                        ),
                    ),
                ],
            )
            tx.write_object(
                blob_r0_retry1,
                json.dumps(
                    {
                        "item": {
                            "source_row": "row-0",
                            "source_ordinal": 0,
                            "groups": {"topic": "algebra"},
                            "operation": {"kind": "chat_generation"},
                        },
                        "grade": {
                            "status": "graded",
                            "reward": 1.0,
                            "error": None,
                            "passed": True,
                            "detail": {
                                "extracted": "4",
                                "metrics": {"accuracy": 1.0},
                                "metric_weights": {"accuracy": 1.0},
                            },
                            "diagnostics": {},
                        },
                        "conversations": [canonical_conv.model_dump(mode="json")],
                        "stop_reason": "stop",
                        "failure": None,
                        "options": {"temperature": 0.0, "max_tokens": 64},
                        "reused_response_from_retry": 0,
                        "reused_response_from_run": {"root": "gs://prev/run", "run": "prev-sha"},
                        "evaluation_raw_message": {"role": "assistant", "content": "4", "reasoning": "simple addition"},
                        "evaluation_request": req_r0,
                    }
                ).encode(),
            )
            tx.table(ATTEMPTS_TABLE).add(
                Attempt(
                    dataset=CHAT_DATASET,
                    task_id="task-0",
                    source_row="row-0",
                    trial=0,
                    retry=1,
                    phase=AttemptPhase.FINISHED,
                    seed=42,
                    outcome=Outcome.GRADED,
                    error=None,
                    result_blob=blob_r0_retry1,
                    prompt_tokens=10,
                    completion_tokens=4,
                    stop_reason="stop",
                ).model_dump(mode="json")
            )
            tx.table(ARCHIVE_SAMPLES_TABLE).add(
                sample_to_archive_row(
                    EvalSample(
                        task="math_chat",
                        doc_id="task-0",
                        kind=SampleKind.GENERATION,
                        prompt_messages=[Message(role="user", content="What is 2+2?")],
                        output="4",
                        extracted="4",
                        target_text="4",
                        grading=Grading(
                            method="taskcompendium:verify",
                            metric="accuracy",
                            score=1.0,
                            passed=True,
                            detail=json.dumps({"detail": {"metric_weights": {"accuracy": 1.0}}}),
                        ),
                        metrics={"accuracy": 1.0},
                        correct=True,
                        doc=json.dumps({"source": "row-0", "groups": {"topic": "algebra"}}),
                    ),
                    trial_id=f"{CHAT_DATASET}/0/1",
                )
            )

            # 4) FINISHED retry 0 for row-1: GRADED incorrect with legacy "steps" blob
            blob_r1 = "evaluation/attempts/row1_retry0.json"
            req_r1 = {
                "messages": [{"role": "user", "content": "Sum of triangle angles?"}],
                "options": {"temperature": 0.0},
            }
            tx.write_object(
                blob_r1,
                json.dumps(
                    {
                        "item": {
                            "source_row": "row-1",
                            "source_ordinal": 1,
                            "groups": {"topic": "geometry"},
                            "operation": {"kind": "chat_generation"},
                        },
                        "grade": {
                            "status": "graded",
                            "reward": 0.0,
                            "error": None,
                            "passed": False,
                            "detail": {
                                "extracted": "90",
                                "metrics": {"accuracy": 0.0},
                                "metric_weights": {"accuracy": 1.0},
                            },
                            "diagnostics": {},
                        },
                        "conversations": [
                            {
                                "messages": [
                                    {"role": "user", "content": "Sum of triangle angles?"},
                                    {"role": "assistant", "content": "90"},
                                ],
                                "steps": [
                                    {
                                        "message_index": 1,
                                        "request_options": {"temperature": 0.0},
                                        "turn": {
                                            "message": {"role": "assistant", "content": "90"},
                                            "prompt_token_ids": [4, 5],
                                            "response_token_ids": [6],
                                            "stop_reason": "length",
                                            "text": "90",
                                            "metadata": {
                                                "reasoning": "wrong guess",
                                                "evaluation_raw_message": {"role": "assistant", "content": "90"},
                                                "evaluation_request": req_r1,
                                            },
                                            "usage": {"prompt_tokens": 12, "completion_tokens": 64},
                                        },
                                    }
                                ],
                            }
                        ],
                        "stop_reason": "length",
                        "failure": None,
                        "options": {"temperature": 0.0, "max_tokens": 64},
                    }
                ).encode(),
            )
            tx.table(ATTEMPTS_TABLE).add(
                Attempt(
                    dataset=CHAT_DATASET,
                    task_id="task-1",
                    source_row="row-1",
                    trial=0,
                    retry=0,
                    phase=AttemptPhase.FINISHED,
                    seed=42,
                    outcome=Outcome.GRADED,
                    error=None,
                    result_blob=blob_r1,
                    prompt_tokens=12,
                    completion_tokens=64,
                    stop_reason="length",
                ).model_dump(mode="json")
            )
            tx.table(ARCHIVE_SAMPLES_TABLE).add(
                sample_to_archive_row(
                    EvalSample(
                        task="math_chat",
                        doc_id="task-1",
                        kind=SampleKind.GENERATION,
                        prompt_messages=[Message(role="user", content="Sum of triangle angles?")],
                        output="90",
                        extracted="90",
                        target_text="180",
                        grading=Grading(
                            method="taskcompendium:verify",
                            metric="accuracy",
                            score=0.0,
                            passed=False,
                            detail=json.dumps({"detail": {"metric_weights": {"accuracy": 1.0}}}),
                        ),
                        metrics={"accuracy": 0.0},
                        correct=False,
                        doc=json.dumps({"source": "row-1", "groups": {"topic": "geometry"}}),
                    ),
                    trial_id=f"{CHAT_DATASET}/0/0",
                )
            )

            # 5) FINISHED ChoiceLikelihood attempt for mc-0
            blob_mc0 = "evaluation/attempts/mc0_retry0.json"
            tx.write_object(
                blob_mc0,
                json.dumps(
                    {
                        "item": {
                            "source_row": "mc-0",
                            "source_ordinal": 0,
                            "groups": {"subject": "physics"},
                            "operation": {
                                "kind": "choice_likelihood",
                                "choices": ["Newton", "Einstein"],
                                "gold": [1],
                                "requests": [
                                    {"context": "Who formulated relativity?", "continuation": " Newton"},
                                    {"context": "Who formulated relativity?", "continuation": " Einstein"},
                                ],
                            },
                        },
                        "scores": [
                            {
                                "loglikelihood": -3.5,
                                "is_greedy": False,
                                "usage": {"prompt_tokens": 8, "completion_tokens": 1},
                            },
                            {
                                "loglikelihood": -0.2,
                                "is_greedy": True,
                                "usage": {"prompt_tokens": 8, "completion_tokens": 1},
                            },
                        ],
                        "outcome": "graded",
                        "error": None,
                        "failure_evidence": None,
                    }
                ).encode(),
            )
            tx.table(ATTEMPTS_TABLE).add(
                Attempt(
                    dataset=MC_DATASET,
                    task_id="mc-task-0",
                    source_row="mc-0",
                    trial=0,
                    retry=0,
                    phase=AttemptPhase.FINISHED,
                    seed=42,
                    outcome=Outcome.GRADED,
                    error=None,
                    result_blob=blob_mc0,
                    prompt_tokens=16,
                    completion_tokens=2,
                    stop_reason=None,
                ).model_dump(mode="json")
            )
            tx.table(ARCHIVE_SAMPLES_TABLE).add(
                sample_to_archive_row(
                    EvalSample(
                        task="mmlu_mc",
                        doc_id="mc-task-0",
                        kind=SampleKind.MULTIPLE_CHOICE,
                        prompt_text="Who formulated relativity?",
                        choices=[
                            Choice(label="0", text="Newton", loglikelihood=-3.5, is_greedy=False),
                            Choice(label="1", text="Einstein", loglikelihood=-0.2, is_greedy=True),
                        ],
                        model_choice=1,
                        target_choice=1,
                        grading=Grading(
                            method="taskcompendium:likelihood",
                            metric="accuracy",
                            score=1.0,
                            passed=True,
                        ),
                        metrics={"accuracy": 1.0},
                        correct=True,
                        doc=json.dumps({"source": "mc-0", "groups": {"subject": "physics"}}),
                    ),
                    trial_id=f"{MC_DATASET}/0/0",
                )
            )
        store.seal()


def test_curated_eval_migration_via_zephyr_preserves_scores_transcripts_and_reuse_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "curated_run" / "results"
    backup_root = tmp_path / "backups"
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(backup_root))
    _build_legacy_curated_eval_root(root)

    expected_scores = benchmark_scores(ReadView(str(root)))

    target = MigrationTarget(
        kind=MigrationKind.CURATED,
        source_root=str(root),
        target_root=str(root),
        partition=StoragePartition("local", "local"),
    )
    summary = run_migration([target], status_prefix=str(tmp_path / "status-run-1"), client=LocalClient())
    [report] = summary["reports"]
    assert report["status"] == MigrationStatus.MIGRATED.value
    assert report["attempts_written"] == 4
    assert report["conversations_written"] == 4
    assert report["parity"]["scores_matched"] is True
    assert report["parity"]["pass_fail_matched"] is True
    assert report["parity"]["non_empty_transcripts"] == 4
    assert report["backup_prefix"] is not None

    migrated_view = ReadView(str(root))
    assert ROLLOUT_ATTEMPTS_TABLE in migrated_view.table_names()
    assert ROLLOUT_CONVERSATIONS_TABLE in migrated_view.table_names()
    assert ATTEMPTS_TABLE not in migrated_view.table_names()
    assert ARCHIVE_SAMPLES_TABLE not in migrated_view.table_names()
    assert migrated_view.is_sealed()

    # Verify evaluation/run.json upgraded from schema v3 to v4.
    upgraded_run = json.loads(migrated_view.read_blob(RUN_OBJECT) or b"{}")
    for entry in upgraded_run["datasets"]:
        assert entry["protocol"]["schema_version"] == EVALUATION_SCHEMA_VERSION
        assert "expected_population" not in entry["protocol"]

    # Verify single-turn reuse diagnostics, failure, reused_from, and ChoiceLikelihood fields.
    attempts = {a.rollout_id: a for a in read_rollout_attempts(migrated_view)}
    retry0 = attempts[f"{CHAT_DATASET}/row-0/0/0"]
    retry1 = attempts[f"{CHAT_DATASET}/row-0/0/1"]
    row1 = attempts[f"{CHAT_DATASET}/row-1/0/0"]
    mc0 = attempts[f"{MC_DATASET}/mc-0/0/0"]

    assert retry0.failure is not None
    assert retry0.failure.exception_type == "TimeoutError"
    assert retry0.reused_from is not None and json.loads(retry0.reused_from)["run"] == "prev-sha"
    assert retry1.grades and retry1.grades[0].diagnostics_json is not None
    retry1_diag = json.loads(retry1.grades[0].diagnostics_json)
    assert retry1_diag["evaluation_raw_message"]["content"] == "4"
    expected_req_sha = canonical_sha256(
        {"messages": [{"role": "user", "content": "What is 2+2?"}], "options": {"temperature": 0.0}}
    )
    assert retry1_diag["evaluation_request_sha256"] == expected_req_sha
    assert retry1_diag["reused_response_from_retry"] == 0

    assert row1.grades and row1.grades[0].diagnostics_json is not None
    row1_diag = json.loads(row1.grades[0].diagnostics_json)
    assert row1_diag["evaluation_raw_message"] == {"role": "assistant", "content": "90"}
    assert "evaluation_request_sha256" in row1_diag

    assert mc0.choices is not None and len(mc0.choices) == 2
    assert mc0.choices[1].is_target is True and mc0.choices[1].is_selected is True

    # Verify evalrecords.rollout_results.benchmark_scores parity.
    actual_scores = benchmark_scores(migrated_view)
    assert set(actual_scores) == set(expected_scores)
    for bench_name, expected in expected_scores.items():
        actual = actual_scores[bench_name]
        assert actual.coverage == expected.coverage
        assert actual.metrics == pytest.approx(expected.metrics)

    # Verify evaldash.samples reads both chat generation and multiple-choice + resolves transcripts.
    tasks = evaldash_samples.list_sample_tasks(str(root))
    assert tasks.available is True
    assert [t.task for t in tasks.tasks] == ["math_chat", "mmlu_mc"]

    chat_page = evaldash_samples.fetch_samples(str(root), "math_chat", offset=0, limit=10, correct="all")
    assert chat_page.available is True
    assert chat_page.counts.model_dump() == {"all": 2, "correct": 1, "incorrect": 1, "ungraded": 0}
    rows_by_doc = {row.doc_id: row for row in chat_page.rows}
    assert rows_by_doc["task-0"].output == "4"
    assert rows_by_doc["task-0"].correct is True
    assert rows_by_doc["task-0"].trajectory_uri is not None
    artifact = evaldash_samples.fetch_artifact(str(root), rows_by_doc["task-0"].trajectory_uri)
    assert artifact.available is True
    atif = json.loads(artifact.text or "{}")
    assert atif["schema_version"] == "ATIF-v1.2"
    assert any(step["source"] == "agent" and step["message"] == "4" for step in atif["steps"])

    mc_page = evaldash_samples.fetch_samples(str(root), "mmlu_mc", offset=0, limit=10, correct="all")
    assert mc_page.available is True
    assert len(mc_page.rows) == 1
    mc_row = mc_page.rows[0]
    assert mc_row.kind is SampleKind.MULTIPLE_CHOICE
    assert mc_row.model_choice == 1
    assert mc_row.target_choice == 1
    assert mc_row.prompt_text == "Who formulated relativity?"

    # Idempotency: running a second time skips the already-migrated root.
    second_summary = run_migration([target], status_prefix=str(tmp_path / "status-run-2"), client=LocalClient())
    assert [r["status"] for r in second_summary["reports"]] == [MigrationStatus.SKIPPED.value]


def test_legacy_eval_archive_and_parquet_migration_via_zephyr_readable_by_evaldash(tmp_path: Path) -> None:
    # Archive A: FineStore samples archive with multi-filter lm-eval, multiple-choice, and Harbor trial artifacts.
    src_archive = tmp_path / "legacy_archive" / "results"
    dst_archive = tmp_path / "migrated_archive" / "results"

    trial_id = "sotopia-trial-42"
    attempt_dir = src_archive / "harbor_jobs" / "harbor_run_1" / trial_id / "attempts" / "001"
    (attempt_dir / "verifier").mkdir(parents=True)
    (attempt_dir / "agent").mkdir(parents=True)
    (src_archive / "harbor_jobs" / "harbor_run_1" / trial_id / "result.json").write_text(
        json.dumps({"trial_relpath": f"{trial_id}/attempts/001"})
    )
    (attempt_dir / "verifier" / "test-stdout.txt").write_text("pytest: 3 passed\n")
    (attempt_dir / "verifier" / "test-stderr.txt").write_text("warning: minor deprecation\n")
    sotopia_summary = {"goal_score": 1.0, "turns": 2}
    (attempt_dir / "agent" / "sotopia-summary.json").write_text(json.dumps(sotopia_summary))

    atif_trajectory = {
        "schema_version": "ATIF-v1.2",
        "steps": [
            {"step_id": 1, "source": "user", "message": "Fix the failing test."},
            {
                "step_id": 2,
                "source": "agent",
                "model_name": "agent-v1",
                "message": "Running pytest now.",
                "reasoning_content": "Inspect test failures first",
                "tool_calls": [
                    {"tool_call_id": "call-1", "function_name": "bash", "arguments": {"cmd": "pytest"}},
                ],
                "observation": {
                    "results": [{"source_call_id": "call-1", "content": "3 passed"}],
                },
                "metrics": {"prompt_tokens": 50, "completion_tokens": 20, "cost_usd": 0.002},
                "annotations": {"stop_reason": "stop"},
            },
        ],
    }

    with EvaluationStore.open(str(src_archive), writer_id="legacy-writer") as store:
        traj_uri = store.add_artifact(f"{trial_id}/trajectory.json", json.dumps(atif_trajectory).encode())
        # Two filter rows for the same (task="gsm8k", doc_id="q1", trial_id="").
        store.add_sample(
            EvalSample(
                task="gsm8k",
                doc_id="q1",
                kind=SampleKind.GENERATION,
                prompt_text="What is 6 * 7?",
                output="The answer is 42.",
                extracted="41",
                target_text="42",
                grading=Grading(
                    method="lm-eval:exact_match",
                    metric="exact_match,strict-match",
                    filter="strict-match",
                    score=0.0,
                    passed=False,
                ),
                metrics={"exact_match,strict-match": 0.0},
                correct=False,
            ),
            extraction_filter="strict-match",
        )
        store.add_sample(
            EvalSample(
                task="gsm8k",
                doc_id="q1",
                kind=SampleKind.GENERATION,
                prompt_text="What is 6 * 7?",
                output="The answer is 42.",
                extracted="42",
                target_text="42",
                grading=Grading(
                    method="lm-eval:exact_match",
                    metric="exact_match,flexible-extract",
                    filter="flexible-extract",
                    score=1.0,
                    passed=True,
                ),
                metrics={"exact_match,flexible-extract": 1.0},
                correct=True,
            ),
            extraction_filter="flexible-extract",
        )
        store.add_sample(
            EvalSample(
                task="arc",
                doc_id="a1",
                kind=SampleKind.MULTIPLE_CHOICE,
                prompt_text="Water boils at?",
                choices=[
                    Choice(label="A", text="100C", loglikelihood=-0.1, is_greedy=True),
                    Choice(label="B", text="50C", loglikelihood=-4.2, is_greedy=False),
                ],
                model_choice=0,
                target_choice=0,
                grading=Grading(
                    method="lm-eval:acc_norm", metric="acc_norm,none", filter="none", score=1.0, passed=True
                ),
                metrics={"acc_norm,none": 1.0},
                correct=True,
            ),
            extraction_filter="none",
        )
        store.add_sample(
            EvalSample(
                task="sotopia-hard-harbor",
                doc_id="s1",
                kind=SampleKind.AGENTIC,
                trajectory_uri=traj_uri,
                grading=Grading(method="harbor:verifier", metric="reward", score=1.0, passed=True),
                metrics={"reward": 1.0},
                correct=True,
            ),
            trial_id=trial_id,
        )
        store.seal()

    # Archive B: pure legacy samples_*.parquet directory (no FineStore archive at all).
    src_parquet = tmp_path / "legacy_parquet" / "results"
    dst_parquet = tmp_path / "migrated_parquet" / "results"
    src_parquet.mkdir(parents=True)
    parquet_trial_dir = src_parquet / "harbor_jobs" / "job1" / "trial-9"
    (parquet_trial_dir / "agent").mkdir(parents=True)
    (parquet_trial_dir / "verifier").mkdir(parents=True)
    parquet_traj_file = parquet_trial_dir / "agent" / "trajectory.json"
    parquet_traj_file.write_text(
        json.dumps(
            {
                "steps": [
                    {"step_id": 1, "source": "user", "message": "Solve"},
                    {"step_id": 2, "source": "agent", "message": "Done"},
                ]
            }
        )
    )
    (parquet_trial_dir / "verifier" / "test-stdout.txt").write_text("ok\n")

    fs, root_str = url_to_fs(str(src_parquet))
    write_sample_parquet(
        fs,
        f"{root_str}/samples_hellaswag_20260719.parquet",
        [
            EvalSample(
                task="hellaswag",
                doc_id="h1",
                kind=SampleKind.GENERATION,
                prompt_text="Complete the sentence",
                output="finished",
                target_text="finished",
                grading=Grading(method="lm-eval:acc", metric="acc,none", filter="none", score=1.0, passed=True),
                metrics={"acc,none": 1.0},
                correct=True,
            )
        ],
    )
    write_sample_parquet(
        fs,
        f"{root_str}/samples_swe_20260719.parquet",
        [
            EvalSample(
                task="swe",
                doc_id="swe-1",
                kind=SampleKind.AGENTIC,
                trajectory_uri=str(parquet_traj_file),
                grading=Grading(method="harbor:verifier", metric="reward", score=1.0, passed=True),
                metrics={"reward": 1.0},
                correct=True,
            )
        ],
    )

    targets = [
        MigrationTarget(
            MigrationKind.LEGACY_EVAL, str(src_archive), str(dst_archive), StoragePartition("local", "local")
        ),
        MigrationTarget(
            MigrationKind.LEGACY_EVAL, str(src_parquet), str(dst_parquet), StoragePartition("local", "local")
        ),
    ]
    summary = run_migration(targets, status_prefix=str(tmp_path / "status-legacy"), client=LocalClient())
    reports = {r["source_root"]: r for r in summary["reports"]}

    assert reports[str(src_archive)]["status"] == MigrationStatus.MIGRATED.value
    # 4 source rows collapse to 3 RolloutAttempts because gsm8k strict-match + flexible-extract merge into 1!
    assert reports[str(src_archive)]["attempts_written"] == 3
    assert reports[str(src_parquet)]["status"] == MigrationStatus.MIGRATED.value
    assert reports[str(src_parquet)]["attempts_written"] == 2

    # Verify EvalDash reads Archive A's multi-filter gsm8k, MC arc, and Harbor trajectory + verifier streams.
    tasks_a = evaldash_samples.list_sample_tasks(str(dst_archive))
    assert tasks_a.available is True
    assert [t.task for t in tasks_a.tasks] == ["arc", "gsm8k", "sotopia-hard-harbor"]

    gsm_strict = evaldash_samples.fetch_samples(
        str(dst_archive), "gsm8k", offset=0, limit=10, correct="all", extraction_filter="strict-match"
    )
    assert gsm_strict.extraction_filters == ("flexible-extract", "strict-match")
    assert gsm_strict.extraction_filter == "strict-match"
    assert gsm_strict.total == 1
    assert gsm_strict.rows[0].extracted == "41"
    assert gsm_strict.rows[0].target_text == "42"
    assert gsm_strict.rows[0].grading is not None and gsm_strict.rows[0].grading.score == 0.0

    gsm_flex = evaldash_samples.fetch_samples(
        str(dst_archive), "gsm8k", offset=0, limit=10, correct="all", extraction_filter="flexible-extract"
    )
    assert gsm_flex.extraction_filter == "flexible-extract"
    assert gsm_flex.rows[0].extracted == "42"
    assert gsm_flex.rows[0].grading is not None and gsm_flex.rows[0].grading.score == 1.0

    harbor_page = evaldash_samples.fetch_samples(
        str(dst_archive), "sotopia-hard-harbor", offset=0, limit=10, correct="all"
    )
    assert len(harbor_page.rows) == 1
    h_row = harbor_page.rows[0]
    assert h_row.kind is SampleKind.AGENTIC
    assert h_row.trajectory_uri is not None
    traj_resp = evaldash_samples.fetch_artifact(str(dst_archive), h_row.trajectory_uri)
    assert traj_resp.available is True
    traj_json = json.loads(traj_resp.text or "{}")
    assert traj_json["final_metrics"] == {"total_prompt_tokens": 50, "total_completion_tokens": 20}
    agent_step = next(s for s in traj_json["steps"] if s["source"] == "agent")
    assert agent_step["tool_calls"][0]["function_name"] == "bash"
    assert agent_step["observation"]["results"][0]["content"] == "3 passed"

    assert h_row.verifier_uris is not None
    stdout_resp = evaldash_samples.fetch_artifact(str(dst_archive), h_row.verifier_uris.stdout)
    stderr_resp = evaldash_samples.fetch_artifact(str(dst_archive), h_row.verifier_uris.stderr)
    assert stdout_resp.available is True and stdout_resp.text == "pytest: 3 passed\n"
    assert stderr_resp.available is True and stderr_resp.text == "warning: minor deprecation\n"

    # Verify sotopia-summary.json was archived as a RolloutArtifact blob.
    [harbor_attempt] = list(read_rollout_attempts(ReadView(str(dst_archive)), evaluation="sotopia-hard-harbor"))
    summary_artifact = next(a for a in harbor_attempt.artifacts if a.path == "agent/sotopia-summary.json")
    summary_resp = evaldash_samples.fetch_artifact(str(dst_archive), summary_artifact.uri)
    assert summary_resp.available is True
    assert json.loads(summary_resp.text or "{}") == sotopia_summary

    # Verify Archive B (migrated from pure samples_*.parquet).
    tasks_b = evaldash_samples.list_sample_tasks(str(dst_parquet))
    assert [t.task for t in tasks_b.tasks] == ["hellaswag", "swe"]
    swe_page = evaldash_samples.fetch_samples(str(dst_parquet), "swe", offset=0, limit=10, correct="all")
    assert len(swe_page.rows) == 1
    assert swe_page.rows[0].verifier_uris is not None
    swe_stdout = evaldash_samples.fetch_artifact(str(dst_parquet), swe_page.rows[0].verifier_uris.stdout)
    assert swe_stdout.available is True and swe_stdout.text == "ok\n"


def test_rl_run_records_migration_via_zephyr_matches_answer_table_from_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_records_dir = tmp_path / "rl_export" / "run-records"
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "rl_backups"))
    attempt_id = "rl-attempt-1"
    eval_name = "eval/"

    # Build raw RL run-records archive with:
    # - attempts & metrics metadata tables
    # - 1 v1 rollout_attempts row needing enrichment from evaluations
    # - 2 unarchived evaluations rows (legacy "verified" + legacy_agentic=True, and legacy "error") + evaluation_traces
    with DataStore.open(str(run_records_dir), writer_id="rl-fixture") as store:
        register_run_tables(store)
        register_rollout_tables(store)
        update_attempt(store, AttemptRecord(run_id="run-1", attempt_id=attempt_id, evaluation_storage_version=1))
        with store.unbounded_transaction() as tx:
            tx.table(METRICS_TABLE).add(
                MetricRow(attempt_id=attempt_id, step=10, name="train/loss", value=0.42).model_dump()
            )

            # Existing v1 rollout_attempts row (missing task_identity, data_source, usage, passed, error_treatment).
            v1_attempt = RolloutAttempt(
                schema_version=1,
                attempt_id=attempt_id,
                rollout_id="v1-rollout-0",
                phase="eval",
                evaluation=eval_name,
                evaluation_step=10,
                group_id=f"{eval_name}:task-v1",
                repetition_index=0,
                retry_index=0,
                task_id="task-v1",
                native_uid="uid-v1",
                harness="exact_chat",
                grades=[
                    RolloutGrade(
                        source=GraderSource.TASK_GRADING,
                        status=Outcome.GRADED,
                        score=1.0,
                        verdict=GradeVerdict.PASS,
                    )
                ],
                outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
            )
            tx.table(ROLLOUT_ATTEMPTS_TABLE).add(v1_attempt.model_dump())
            tx.table(ROLLOUT_CONVERSATIONS_TABLE).add(
                RolloutConversation(
                    attempt_id=attempt_id,
                    rollout_id="v1-rollout-0",
                    conversation_index=0,
                    messages=[
                        rollout_message(RolloutChatMessage(role="user", content="Q v1")),
                        rollout_message(
                            RolloutChatMessage(role="assistant", content="A v1"),
                            ModelGeneration(prompt_token_ids=[1, 2, 3], response_token_ids=[4, 5]),
                        ),
                    ],
                ).model_dump()
            )

            # Evaluations rows (write raw dicts with legacy "verified", "error", and legacy_agentic column!).
            eval_schema = arrow_schema(EvaluationTaskRow).append(pa.field("legacy_agentic", pa.bool_()))
            tx.drop_table(EVALUATIONS_TABLE)
            staged_evals = tx.create_table(
                "_raw_evals",
                metadata=migration.TableMetadata(
                    primary_key=("attempt_id", "step", "evaluation", "task_id"), on_conflict=OnConflict.SUPERSEDE
                ),
                schema=eval_schema,
            )
            staged_evals.extend(
                [
                    {
                        **EvaluationTaskRow(
                            attempt_id=attempt_id,
                            step=10,
                            evaluation=eval_name,
                            panel_name="heldout",
                            panel_version="v2",
                            task_id="task-v1",
                            data_source="math_src",
                            strata=TaskStrata(family="math", aai_category="scientific_reasoning", agentic=False),
                            task_digest="digest-v1",
                            score=1.0,
                            outcome="graded",
                            error_type=None,
                            answers=[
                                EvaluationAnswerRow(
                                    ordinal=0,
                                    native_uid="uid-v1",
                                    optimization_reward=1.0,
                                    verifier_score=1.0,
                                    raw_verifier_score=1.0,
                                    score_min=0.0,
                                    score_max=1.0,
                                    verification_status="graded",
                                    passed=True,
                                    outcome="graded",
                                    error_type=None,
                                    error_treatment=None,
                                    response_token_count=2,
                                    rollout_id="v1-rollout-0",
                                )
                            ],
                        ).model_dump(),
                        "legacy_agentic": None,
                    },
                    {
                        "attempt_id": attempt_id,
                        "step": 10,
                        "evaluation": eval_name,
                        "panel_name": "heldout",
                        "panel_version": "v2",
                        "task_id": "task-agentic",
                        "data_source": "swe_src",
                        "strata": {
                            "aai_category": "agents",
                            "family": "swe",
                            "source": "swe_bench",
                            "topic": "python",
                            "difficulty": "hard",
                            "agentic": False,
                        },
                        "task_digest": "digest-agentic",
                        "score": 0.5,
                        "outcome": "verified",
                        "error_type": None,
                        "answers": [
                            {
                                "ordinal": 0,
                                "native_uid": "uid-agentic",
                                "optimization_reward": 0.5,
                                "verifier_score": 0.5,
                                "raw_verifier_score": 5.0,
                                "score_min": 0.0,
                                "score_max": 10.0,
                                "verification_status": "verified",
                                "passed": True,
                                "outcome": "verified",
                                "error_type": None,
                                "error_treatment": None,
                                "response_token_count": 3,
                                "rollout_id": None,
                            }
                        ],
                        "model": None,
                        "model_source_identity": None,
                        "starting_checkpoint_identity": None,
                        "legacy_agentic": True,
                    },
                    {
                        "attempt_id": attempt_id,
                        "step": 10,
                        "evaluation": eval_name,
                        "panel_name": "heldout",
                        "panel_version": "v2",
                        "task_id": "task-err",
                        "data_source": "code_src",
                        "strata": {
                            "aai_category": "coding",
                            "family": "code",
                            "source": "livecode",
                            "topic": "algo",
                            "difficulty": "medium",
                            "agentic": False,
                        },
                        "task_digest": "digest-err",
                        "score": None,
                        "outcome": "error",
                        "error_type": "TimeoutError",
                        "answers": [
                            {
                                "ordinal": 0,
                                "native_uid": "uid-err",
                                "optimization_reward": 0.0,
                                "verifier_score": None,
                                "raw_verifier_score": None,
                                "score_min": 0.0,
                                "score_max": 1.0,
                                "verification_status": "error",
                                "passed": False,
                                "outcome": "error",
                                "error_type": "TimeoutError",
                                "error_treatment": "zero_reward",
                                "response_token_count": 1,
                                "rollout_id": None,
                            }
                        ],
                        "model": None,
                        "model_source_identity": None,
                        "starting_checkpoint_identity": None,
                        "legacy_agentic": False,
                    },
                ]
            )
            tx.rename_table("_raw_evals", EVALUATIONS_TABLE, on_conflict=migration.TableNameConflict.REPLACE)

            # Traces for the two unarchived answers.
            tx.table(EVALUATION_TRACES_TABLE).extend(
                [
                    EvaluationTraceRow(
                        attempt_id=attempt_id,
                        step=10,
                        evaluation=eval_name,
                        trace_index=0,
                        ordinal=0,
                        native_uid="uid-agentic",
                        task_id="task-agentic",
                        data_source="swe_src",
                        is_last_step=True,
                        prompt_token_ids=[10, 11],
                        response_token_ids=[12, 13, 14],
                        input_prompt=None,
                        output_response=None,
                        score=0.5,
                        token_rewards=None,
                        stop_reason="stop",
                        exception_type=None,
                        error_treatment=None,
                        failure=None,
                        env_class="swe_harness",
                        subset_id=None,
                        verification=EvaluationTraceVerification(
                            status="verified",
                            reason=None,
                            score=5.0,
                            passed=True,
                            score_min=0.0,
                            score_max=10.0,
                        ),
                        messages_json=json.dumps(
                            [
                                {"role": "user", "content": "Fix bug"},
                                {"role": "assistant", "content": "Applied patch"},
                            ]
                        ),
                    ).model_dump(),
                    EvaluationTraceRow(
                        attempt_id=attempt_id,
                        step=10,
                        evaluation=eval_name,
                        trace_index=1,
                        ordinal=0,
                        native_uid="uid-err",
                        task_id="task-err",
                        data_source="code_src",
                        is_last_step=True,
                        prompt_token_ids=[20],
                        response_token_ids=[21],
                        input_prompt="Write quicksort",
                        output_response="def qs(): ...",
                        score=0.0,
                        token_rewards=None,
                        stop_reason="error",
                        exception_type="TimeoutError",
                        error_treatment="zero_reward",
                        failure=EvaluationTraceFailure(
                            exception_type="TimeoutError",
                            category=ErrorCategory.INFRASTRUCTURE,
                            cause_type=None,
                            operation="grade",
                            provider_status_code=None,
                            retry_disposition=RetryDisposition.TRANSIENT,
                        ),
                        env_class="code_harness",
                        subset_id=None,
                        verification=EvaluationTraceVerification(
                            status="error",
                            reason="timed out",
                            score=None,
                            passed=False,
                            score_min=0.0,
                            score_max=1.0,
                        ),
                        messages_json=None,
                    ).model_dump(),
                ]
            )

    # Capture expected normalized answer_table before migration.
    pre_view = ReadView(str(run_records_dir))
    normalized_evals = [migration._normalize_eval_task_row(row) for row in pre_view.iter_rows(EVALUATIONS_TABLE)]
    expected_answers = answer_table(eval_name, normalized_evals)

    target = MigrationTarget(
        kind=MigrationKind.RL,
        source_root=str(run_records_dir),
        target_root=str(run_records_dir),
        partition=StoragePartition("local", "local"),
    )
    summary = run_migration([target], status_prefix=str(tmp_path / "status-rl"), client=LocalClient())
    [report] = summary["reports"]
    assert report["status"] == MigrationStatus.MIGRATED.value
    assert report["attempts_written"] == 3
    assert report["conversations_written"] == 3

    post_view = ReadView(str(run_records_dir))
    assert RL_ATTEMPTS_TABLE in post_view.table_names()
    assert METRICS_TABLE in post_view.table_names()
    assert EVALUATIONS_TABLE not in post_view.table_names()
    assert EVALUATION_TRACES_TABLE not in post_view.table_names()
    assert sum(1 for _ in post_view.iter_rows(METRICS_TABLE)) == 1

    migrated = list(read_rollout_attempts(post_view, attempt_id=attempt_id, phase="eval", evaluation=eval_name))
    by_task = {a.task_id: a for a in migrated}
    assert all(a.schema_version == 2 for a in migrated)

    # Verify v1 enrichment.
    assert by_task["task-v1"].task_identity is not None
    assert by_task["task-v1"].task_identity.panel_name == "heldout"
    assert by_task["task-v1"].data_source == "math_src"
    assert by_task["task-v1"].usage is not None and by_task["task-v1"].usage.completion_tokens == 2
    assert by_task["task-v1"].passed is True

    # Verify legacy status + legacy_agentic normalization.
    assert by_task["task-agentic"].outcome.status is Outcome.GRADED
    assert by_task["task-agentic"].task_identity is not None
    assert by_task["task-agentic"].task_identity.strata.agentic is True
    assert by_task["task-err"].outcome.status is Outcome.INFRA_ERROR
    assert by_task["task-err"].error_treatment == "zero_reward"

    # Verify answer_table_from_rollouts matches expected answer_table row for row!
    actual_answers = answer_table_from_rollouts(eval_name, migrated)
    assert actual_answers.to_pylist() == expected_answers.to_pylist()

    # Verify transcripts exist for all 3 RL rollouts.
    for attempt in migrated:
        convs = list(read_rollout_conversations(post_view, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id))
        assert len(convs) == 1 and len(convs[0].messages) >= 2


def test_target_prefix_swap_over_updates_records_and_is_idempotent_via_cli(tmp_path: Path) -> None:
    records_prefix = tmp_path / "src_evals"
    target_prefix = tmp_path / "dst_evals"
    run_id = "curated-run-001"
    src_results = records_prefix / run_id / "results"
    _build_legacy_curated_eval_root(src_results)

    record = EvalRunRecord(
        run_id=run_id,
        group_id=run_id,
        created_at="2026-12-01T00:00:00Z",
        user="tester",
        model=ModelRef(name="test-model", location="hf://test/model", backend="vllm"),
        eval=EvalRef(
            name="math_chat",
            mechanism="curated",
            curated=CuratedRef(datasets=(CHAT_DATASET, MC_DATASET), settings=CuratedSettings()),
        ),
        hardware=HardwareRef(platform="local", accelerator="cpu", region_or_cluster="local"),
        status=RunStatus.SUCCEEDED,
        error=None,
        results_path=str(src_results),
        metrics={},
        jobs={},
        log_tails={},
        provenance=Provenance(git_sha="deadbeef", launch_host="localhost"),
    )
    write_record(record, str(records_prefix))
    expected_scored = score_curated_record(record)

    runner = CliRunner()
    # 1) --plan produces JSON plan without writing to target_prefix.
    plan_res = runner.invoke(
        migration_cli,
        [
            "--plan",
            "--target-prefix",
            str(target_prefix),
            "--records-prefix",
            str(records_prefix),
            "--kind",
            "curated",
        ],
    )
    assert plan_res.exit_code == 0, plan_res.output
    plan_payload = json.loads(plan_res.stdout)
    assert plan_payload["status"] == "dry_run"
    assert plan_payload["total_targets"] == 1
    assert not target_prefix.exists()

    # 2) --run --local migrates archive and atomically copies/updates record.json under target_prefix.
    run_res = runner.invoke(
        migration_cli,
        [
            "--run",
            "--local",
            "--target-prefix",
            str(target_prefix),
            "--records-prefix",
            str(records_prefix),
            "--kind",
            "curated",
            "--status-prefix",
            str(tmp_path / "cli-status-1"),
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    run_payload = json.loads(run_res.stdout)
    assert run_payload["status"] == "complete"
    [migrated_report] = run_payload["reports"]
    assert migrated_report["status"] == "migrated"
    assert migrated_report["records_updated"] == 1

    new_record_file = record_path(str(target_prefix), run_id)
    swapped_record = read_record(new_record_file)
    assert swapped_record.results_path == str(target_prefix / run_id / "results")
    # Source archive was untouched in --target-prefix mode.
    assert ATTEMPTS_TABLE in ReadView(str(src_results)).table_names()
    # Swapped record scores identically from the migrated archive!
    actual_scored = score_curated_record(swapped_record)
    assert actual_scored.metrics == expected_scored.metrics
    assert actual_scored.coverage == expected_scored.coverage

    # 3) Idempotency: second run skips already-migrated target.
    rerun_res = runner.invoke(
        migration_cli,
        [
            "--run",
            "--local",
            "--target-prefix",
            str(target_prefix),
            "--records-prefix",
            str(records_prefix),
            "--kind",
            "curated",
            "--status-prefix",
            str(tmp_path / "cli-status-2"),
        ],
    )
    assert rerun_res.exit_code == 0, rerun_res.output
    rerun_payload = json.loads(rerun_res.stdout)
    assert [r["status"] for r in rerun_payload["reports"]] == ["skipped"]


def test_partitioning_uses_gcs_location_coreweave_config_and_blocks_cross_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration._gcs_bucket_region.cache_clear()
    bucket_regions = {
        "marin-us-central1": "us-central1",
        "marin-eu-west4": "europe-west4",
    }
    monkeypatch.setattr(migration, "get_bucket_location", lambda bucket: bucket_regions[bucket])

    p_us = resolve_partition("gs://marin-us-central1/evals/run-1/results")
    p_eu = resolve_partition("gs://marin-eu-west4/evals/run-2/results")
    p_cw_east = resolve_partition("s3://marin-us-east-02a/marin/evals/run-3/results")
    p_cw_rno = resolve_partition("s3://marin-rno2a/marin/evals/run-4/results")

    assert p_us == StoragePartition("gcs", "us-central1")
    assert p_eu == StoragePartition("gcs", "europe-west4")
    assert p_cw_east == StoragePartition("coreweave", "us-east-02a")
    assert p_cw_rno == StoragePartition("coreweave", "rno2a")

    grouped = group_targets_by_partition(
        [
            MigrationTarget(MigrationKind.CURATED, "gs://marin-eu-west4/a", "gs://marin-eu-west4/b", p_eu),
            MigrationTarget(MigrationKind.CURATED, "gs://marin-us-central1/a", "gs://marin-us-central1/b", p_us),
            MigrationTarget(
                MigrationKind.LEGACY_EVAL, "s3://marin-us-east-02a/a", "s3://marin-us-east-02a/b", p_cw_east
            ),
        ]
    )
    assert [p.label for p in grouped] == ["coreweave:us-east-02a", "gcs:europe-west4", "gcs:us-central1"]

    with pytest.raises(ValueError, match="cross-region"):
        migrate_curated_eval_root(
            "gs://marin-us-central1/evals/run-1/results",
            "gs://marin-eu-west4/evals-v2/run-1/results",
        )
