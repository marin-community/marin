# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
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
    TaskCoverage,
    read_record,
    record_path,
    write_record,
)
from evalrecords.rollout_results import RUN_OBJECT, benchmark_scores, score_curated_record
from finestore.layout import OnConflict
from finestore.reader import ReadView
from finestore.rl import legacy_read
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    ModelGeneration,
    RolloutAttempt,
    RolloutConversation,
    RolloutGrade,
    RolloutOutcome,
    UnmigratedRolloutStorageError,
    iter_rollouts,
    open_rollout_view,
    read_rollout_attempt,
    read_rollout_attempts,
    read_rollout_conversations,
    register_rollout_tables,
    require_rollout_storage,
    rollout_failure,
    rollout_grade,
    rollout_message,
)
from finestore.rl.run_records import (
    ATTEMPTS_TABLE as RL_ATTEMPTS_TABLE,
)
from finestore.rl.run_records import (
    METRICS_TABLE,
    AttemptRecord,
    MetricRow,
    attempt_evidence_digest,
    register_run_tables,
    update_attempt,
)
from finestore.rl.strata import TaskStrata
from finestore.schema import arrow_schema
from finestore.store import DataStore
from fray.local_backend import LocalClient
from rltypes.grading import GradeResult, GraderProcess, GraderSource, GradeVerdict, GradingFailure, Outcome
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
    LEGACY_ATTEMPTS_TABLE,
    LEGACY_EVALUATION_TRACES_TABLE,
    LEGACY_EVALUATIONS_TABLE,
    LEGACY_SAMPLES_TABLE,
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
from experiments.post_training.rl_scoring import answer_table_from_rollouts

_MARINA_APPS = str(Path(__file__).resolve().parents[2] / "infra" / "marina" / "apps")
if _MARINA_APPS not in sys.path:
    sys.path.insert(0, _MARINA_APPS)

from evaldash import samples as evaldash_samples  # noqa: E402
from evaldash.samples import SampleKind  # noqa: E402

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

_LEGACY_ATTEMPTS_SCHEMA = pa.schema(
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

_LEGACY_SAMPLES_SCHEMA = pa.schema(
    [
        ("schema_version", pa.int64()),
        ("task", pa.string()),
        ("doc_id", pa.string()),
        ("kind", pa.string()),
        ("prompt_text", pa.string()),
        ("prompt_messages", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
        (
            "choices",
            pa.list_(
                pa.struct(
                    [
                        ("label", pa.string()),
                        ("text", pa.string()),
                        ("loglikelihood", pa.float64()),
                        ("is_greedy", pa.bool_()),
                    ]
                )
            ),
        ),
        ("model_choice", pa.int64()),
        ("target_choice", pa.int64()),
        ("output", pa.string()),
        ("extracted", pa.string()),
        ("target_text", pa.string()),
        ("trajectory_uri", pa.string()),
        (
            "grading",
            pa.struct(
                [
                    ("method", pa.string()),
                    ("metric", pa.string()),
                    ("filter", pa.string()),
                    ("score", pa.float64()),
                    ("passed", pa.bool_()),
                    ("detail", pa.string()),
                ]
            ),
        ),
        ("metrics", pa.map_(pa.string(), pa.float64())),
        ("correct", pa.bool_()),
        ("doc", pa.string()),
        ("trial_id", pa.string()),
        ("filter", pa.string()),
    ]
)

_LEGACY_RL_EVALUATIONS_SCHEMA = pa.schema(
    [
        ("attempt_id", pa.string()),
        ("step", pa.int64()),
        ("evaluation", pa.string()),
        ("panel_name", pa.string()),
        ("panel_version", pa.string()),
        ("task_id", pa.string()),
        ("data_source", pa.string()),
        ("strata", pa.struct(list(arrow_schema(TaskStrata)))),
        ("task_digest", pa.string()),
        ("score", pa.float64()),
        ("outcome", pa.string()),
        ("error_type", pa.string()),
        (
            "answers",
            pa.list_(
                pa.struct(
                    [
                        ("ordinal", pa.int64()),
                        ("native_uid", pa.string()),
                        ("optimization_reward", pa.float64()),
                        ("verifier_score", pa.float64()),
                        ("raw_verifier_score", pa.float64()),
                        ("score_min", pa.float64()),
                        ("score_max", pa.float64()),
                        ("verification_status", pa.string()),
                        ("passed", pa.bool_()),
                        ("outcome", pa.string()),
                        ("error_type", pa.string()),
                        ("error_treatment", pa.string()),
                        ("response_token_count", pa.int64()),
                        ("rollout_id", pa.string()),
                    ]
                )
            ),
        ),
        ("legacy_agentic", pa.bool_()),
    ]
)

_LEGACY_RL_TRACES_SCHEMA = pa.schema(
    [
        ("attempt_id", pa.string()),
        ("step", pa.int64()),
        ("evaluation", pa.string()),
        ("trace_index", pa.int64()),
        ("ordinal", pa.int64()),
        ("native_uid", pa.string()),
        ("task_id", pa.string()),
        ("data_source", pa.string()),
        ("is_last_step", pa.bool_()),
        ("prompt_token_ids", pa.list_(pa.int64())),
        ("response_token_ids", pa.list_(pa.int64())),
        ("input_prompt", pa.string()),
        ("output_response", pa.string()),
        ("score", pa.float64()),
        ("token_rewards", pa.list_(pa.float64())),
        ("stop_reason", pa.string()),
        ("exception_type", pa.string()),
        ("error_treatment", pa.string()),
        (
            "failure",
            pa.struct(
                [
                    ("exception_type", pa.string()),
                    ("category", pa.string()),
                    ("cause_type", pa.string()),
                    ("operation", pa.string()),
                    ("provider_status_code", pa.int64()),
                    ("retry_disposition", pa.string()),
                ]
            ),
        ),
        ("env_class", pa.string()),
        ("subset_id", pa.string()),
        (
            "verification",
            pa.struct(
                [
                    ("status", pa.string()),
                    ("reason", pa.string()),
                    ("score", pa.float64()),
                    ("passed", pa.bool_()),
                    ("score_min", pa.float64()),
                    ("score_max", pa.float64()),
                ]
            ),
        ),
        ("messages_json", pa.string()),
    ]
)


def _v3_protocol_dict(protocol: EvaluationProtocol, expected_population: int) -> dict[str, Any]:
    return {**protocol.model_dump(mode="json"), "schema_version": 3, "expected_population": expected_population}


def _selection(
    dataset: str, row: str, ordinal: int, *, max_tokens: int | None = 64, prompt_tokens: int = 10
) -> dict[str, Any]:
    return Selection(
        dataset=dataset,
        source_row=row,
        source_ordinal=ordinal,
        status="selected",
        reason=None,
        rank=ordinal,
        context_window=4096,
        max_tokens=max_tokens,
        prompt_tokens=prompt_tokens,
        reference_tokens=None,
    ).model_dump(mode="json")


def _legacy_attempt_row(
    dataset: str,
    task_id: str,
    source_row: str,
    *,
    retry: int = 0,
    phase: str = "finished",
    outcome: str | None = Outcome.GRADED.value,
    error: str | None = None,
    result_blob: str | None = None,
    prompt_tokens: int | None = 10,
    completion_tokens: int | None = 4,
    stop_reason: str | None = "stop",
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "task_id": task_id,
        "source_row": source_row,
        "trial": 0,
        "retry": retry,
        "phase": phase,
        "seed": 42,
        "outcome": outcome,
        "error": error,
        "result_blob": result_blob,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "stop_reason": stop_reason,
    }


def _legacy_sample_row(
    *,
    task: str,
    doc_id: str,
    kind: SampleKind,
    trial_id: str = "",
    extraction_filter: str = "",
    prompt_text: str | None = None,
    prompt_messages: list[dict[str, str]] | None = None,
    choices: list[dict[str, Any]] | None = None,
    model_choice: int | None = None,
    target_choice: int | None = None,
    output: str | None = None,
    extracted: str | None = None,
    target_text: str | None = None,
    trajectory_uri: str | None = None,
    grading: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    correct: bool | None = None,
    doc: str = "{}",
) -> dict[str, Any]:
    normalized_grading = (
        {
            "method": grading.get("method"),
            "metric": grading.get("metric"),
            "filter": grading.get("filter"),
            "score": grading.get("score"),
            "passed": grading.get("passed"),
            "detail": grading.get("detail", "{}"),
        }
        if grading is not None
        else None
    )
    resolved_filter = extraction_filter or (normalized_grading["filter"] if normalized_grading else None) or ""
    return {
        "schema_version": 4,
        "task": task,
        "doc_id": doc_id,
        "kind": kind.value,
        "prompt_text": prompt_text,
        "prompt_messages": prompt_messages,
        "choices": choices,
        "model_choice": model_choice,
        "target_choice": target_choice,
        "output": output,
        "extracted": extracted,
        "target_text": target_text,
        "trajectory_uri": trajectory_uri,
        "grading": normalized_grading,
        "metrics": list((metrics or {}).items()),
        "correct": correct,
        "doc": doc,
        "trial_id": trial_id,
        "filter": resolved_filter,
    }


def _legacy_steps_conversation(
    prompt: str,
    answer: str,
    *,
    request: dict[str, Any],
    stop_reason: str,
    reasoning: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        "steps": [
            {
                "message_index": 1,
                "request_options": {"temperature": 0.0},
                "turn": {
                    "message": {"role": "assistant", "content": answer},
                    "prompt_token_ids": [1, 2],
                    "response_token_ids": [3],
                    "stop_reason": stop_reason,
                    "text": answer,
                    "metadata": {
                        "reasoning": reasoning,
                        "evaluation_raw_message": {"role": "assistant", "content": answer},
                        "evaluation_request": request,
                    },
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
                },
            }
        ],
    }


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
    req_r0 = {"messages": [{"role": "user", "content": "What is 2+2?"}], "options": {"temperature": 0.0}}
    req_r1 = {"messages": [{"role": "user", "content": "Sum of triangle angles?"}], "options": {"temperature": 0.0}}
    canonical_conv = RolloutConversation(
        attempt_id="old-attempt",
        rollout_id="old-rollout",
        conversation_index=0,
        messages=[
            rollout_message(RolloutChatMessage(role="user", content="What is 2+2?")),
            rollout_message(
                RolloutChatMessage(role="assistant", content="4"),
                ModelGeneration(
                    prompt_token_ids=[1, 2], response_token_ids=[3], stop_reason="stop", reasoning="simple addition"
                ),
            ),
        ],
    )

    with DataStore.open(str(root), writer_id="test-fixture") as store:
        store.table(
            LEGACY_SAMPLES_TABLE,
            schema=_LEGACY_SAMPLES_SCHEMA,
            primary_key=("task", "doc_id", "trial_id", "filter"),
            schema_version=4,
        )
        store.table(
            LEGACY_ATTEMPTS_TABLE,
            schema=_LEGACY_ATTEMPTS_SCHEMA,
            primary_key=("dataset", "source_row", "trial", "retry", "phase"),
            schema_version=1,
        )
        store.table(
            SELECTIONS_TABLE, schema=arrow_schema(Selection), primary_key=("dataset", "source_row"), schema_version=1
        )
        with store.unbounded_transaction() as tx:
            tx.write_object(RUN_OBJECT, json.dumps(run_doc).encode())
            tx.table(SELECTIONS_TABLE).extend(
                [
                    _selection(CHAT_DATASET, "row-0", 0),
                    _selection(CHAT_DATASET, "row-1", 1, prompt_tokens=12),
                    _selection(MC_DATASET, "mc-0", 0, max_tokens=None, prompt_tokens=8),
                ]
            )

            blobs = {
                "evaluation/attempts/row0_retry0.json": {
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
                        _legacy_steps_conversation(
                            "What is 2+2?",
                            "4",
                            request=req_r0,
                            stop_reason="stop",
                            reasoning="2 plus 2 equals 4",
                            prompt_tokens=10,
                            completion_tokens=4,
                        )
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
                },
                "evaluation/attempts/row0_retry1.json": {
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
                        "detail": {"extracted": "4", "metrics": {"accuracy": 1.0}, "metric_weights": {"accuracy": 1.0}},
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
                },
                "evaluation/attempts/row1_retry0.json": {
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
                        "detail": {"extracted": "90", "metrics": {"accuracy": 0.0}, "metric_weights": {"accuracy": 1.0}},
                        "diagnostics": {},
                    },
                    "conversations": [
                        _legacy_steps_conversation(
                            "Sum of triangle angles?",
                            "90",
                            request=req_r1,
                            stop_reason="length",
                            reasoning="wrong guess",
                            prompt_tokens=12,
                            completion_tokens=64,
                        )
                    ],
                    "stop_reason": "length",
                    "failure": None,
                    "options": {"temperature": 0.0, "max_tokens": 64},
                },
                "evaluation/attempts/mc0_retry0.json": {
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
                },
            }
            for blob_name, payload in blobs.items():
                tx.write_object(blob_name, json.dumps(payload).encode())

            tx.table(LEGACY_ATTEMPTS_TABLE).extend(
                [
                    _legacy_attempt_row(
                        CHAT_DATASET,
                        "task-0",
                        "row-0",
                        phase="started",
                        outcome=None,
                        prompt_tokens=None,
                        completion_tokens=None,
                        stop_reason=None,
                    ),
                    _legacy_attempt_row(
                        CHAT_DATASET,
                        "task-0",
                        "row-0",
                        retry=0,
                        outcome=Outcome.INFRA_ERROR.value,
                        error="judge timeout",
                        result_blob="evaluation/attempts/row0_retry0.json",
                    ),
                    _legacy_attempt_row(
                        CHAT_DATASET, "task-0", "row-0", retry=1, result_blob="evaluation/attempts/row0_retry1.json"
                    ),
                    _legacy_attempt_row(
                        CHAT_DATASET,
                        "task-1",
                        "row-1",
                        result_blob="evaluation/attempts/row1_retry0.json",
                        prompt_tokens=12,
                        completion_tokens=64,
                        stop_reason="length",
                    ),
                    _legacy_attempt_row(
                        MC_DATASET,
                        "mc-task-0",
                        "mc-0",
                        result_blob="evaluation/attempts/mc0_retry0.json",
                        prompt_tokens=16,
                        completion_tokens=2,
                        stop_reason=None,
                    ),
                ]
            )
            tx.table(LEGACY_SAMPLES_TABLE).extend(
                [
                    _legacy_sample_row(
                        task="math_chat",
                        doc_id="task-0",
                        kind=SampleKind.GENERATION,
                        trial_id=f"{CHAT_DATASET}/0/0",
                        prompt_messages=[{"role": "user", "content": "What is 2+2?"}],
                        output="4",
                        grading={"method": "taskcompendium:verify", "metric": "accuracy", "score": None, "passed": None},
                        metrics={},
                        doc=json.dumps({"source": "row-0", "groups": {"topic": "algebra"}}),
                    ),
                    _legacy_sample_row(
                        task="math_chat",
                        doc_id="task-0",
                        kind=SampleKind.GENERATION,
                        trial_id=f"{CHAT_DATASET}/0/1",
                        prompt_messages=[{"role": "user", "content": "What is 2+2?"}],
                        output="4",
                        extracted="4",
                        target_text="4",
                        grading={
                            "method": "taskcompendium:verify",
                            "metric": "accuracy",
                            "score": 1.0,
                            "passed": True,
                            "detail": json.dumps({"detail": {"metric_weights": {"accuracy": 1.0}}}),
                        },
                        metrics={"accuracy": 1.0},
                        correct=True,
                        doc=json.dumps({"source": "row-0", "groups": {"topic": "algebra"}}),
                    ),
                    _legacy_sample_row(
                        task="math_chat",
                        doc_id="task-1",
                        kind=SampleKind.GENERATION,
                        trial_id=f"{CHAT_DATASET}/0/0",
                        prompt_messages=[{"role": "user", "content": "Sum of triangle angles?"}],
                        output="90",
                        extracted="90",
                        target_text="180",
                        grading={
                            "method": "taskcompendium:verify",
                            "metric": "accuracy",
                            "score": 0.0,
                            "passed": False,
                            "detail": json.dumps({"detail": {"metric_weights": {"accuracy": 1.0}}}),
                        },
                        metrics={"accuracy": 0.0},
                        correct=False,
                        doc=json.dumps({"source": "row-1", "groups": {"topic": "geometry"}}),
                    ),
                    _legacy_sample_row(
                        task="mmlu_mc",
                        doc_id="mc-task-0",
                        kind=SampleKind.MULTIPLE_CHOICE,
                        trial_id=f"{MC_DATASET}/0/0",
                        prompt_text="Who formulated relativity?",
                        choices=[
                            {"label": "0", "text": "Newton", "loglikelihood": -3.5, "is_greedy": False},
                            {"label": "1", "text": "Einstein", "loglikelihood": -0.2, "is_greedy": True},
                        ],
                        model_choice=1,
                        target_choice=1,
                        grading={
                            "method": "taskcompendium:likelihood",
                            "metric": "accuracy",
                            "score": 1.0,
                            "passed": True,
                        },
                        metrics={"accuracy": 1.0},
                        correct=True,
                        doc=json.dumps({"source": "mc-0", "groups": {"subject": "physics"}}),
                    ),
                ]
            )
        store.seal()


_EXPECTED_CURATED_COVERAGE = {
    "math_chat": TaskCoverage(n_benchmark=2, n_attempted=2, n_scored=2, n_correct=1, errors={}),
    "mmlu_mc": TaskCoverage(n_benchmark=1, n_attempted=1, n_scored=1, n_correct=1, errors={}),
}
_EXPECTED_CURATED_METRICS = {
    "math_chat": {
        "accuracy": 0.5,
        "accuracy_stderr": 0.5,
        "topic=algebra/accuracy": 1.0,
        "topic=geometry/accuracy": 0.0,
        "length_stop_count": 1,
        "length_stop_fraction": 0.5,
        "topic=algebra/length_stop_count": 0,
        "topic=algebra/length_stop_fraction": 0.0,
        "topic=geometry/length_stop_count": 1,
        "topic=geometry/length_stop_fraction": 1.0,
    },
    "mmlu_mc": {"accuracy": 1.0, "subject=physics/accuracy": 1.0},
}


def test_curated_eval_migration_via_zephyr_preserves_scores_transcripts_and_reuse_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "curated_run" / "results"
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "backups"))
    _build_legacy_curated_eval_root(root)

    target = MigrationTarget(MigrationKind.CURATED, str(root), str(root), StoragePartition("local", "local"))
    [report] = run_migration([target], status_prefix=str(tmp_path / "status-1"), client=LocalClient())["reports"]
    assert (report["status"], report["attempts_written"], report["conversations_written"]) == ("migrated", 4, 4)
    assert (
        report["parity"]["scores_matched"],
        report["parity"]["pass_fail_matched"],
        report["parity"]["non_empty_transcripts"],
    ) == (True, True, 4)
    backup_dir = Path(report["backup_prefix"].removeprefix("file://"))
    assert (backup_dir / LEGACY_ATTEMPTS_TABLE / "_schema.json").exists()

    migrated_view = ReadView(str(root))
    tables = set(migrated_view.table_names())
    assert {ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE} <= tables
    assert not ({LEGACY_ATTEMPTS_TABLE, LEGACY_SAMPLES_TABLE} & tables)
    assert migrated_view.is_sealed()

    upgraded_run = json.loads(migrated_view.read_blob(RUN_OBJECT) or b"{}")
    for entry in upgraded_run["datasets"]:
        assert entry["protocol"]["schema_version"] == EVALUATION_SCHEMA_VERSION
        assert "expected_population" not in entry["protocol"]

    attempts = {a.rollout_id: a for a in read_rollout_attempts(migrated_view)}
    retry0 = attempts[f"{CHAT_DATASET}/row-0/0/0"]
    retry1 = attempts[f"{CHAT_DATASET}/row-0/0/1"]
    row1 = attempts[f"{CHAT_DATASET}/row-1/0/0"]
    mc0 = attempts[f"{MC_DATASET}/mc-0/0/0"]

    assert retry0.failure is not None and retry0.failure.exception_type == "TimeoutError"
    assert retry0.reused_from is not None and json.loads(retry0.reused_from)["run"] == "prev-sha"
    assert retry1.grades and retry1.grades[0].diagnostics_json is not None
    retry1_diag = json.loads(retry1.grades[0].diagnostics_json)
    expected_req_sha = canonical_sha256(
        {"messages": [{"role": "user", "content": "What is 2+2?"}], "options": {"temperature": 0.0}}
    )
    assert retry1_diag["evaluation_raw_message"]["content"] == "4"
    assert retry1_diag["evaluation_request_sha256"] == expected_req_sha
    assert retry1_diag["reused_response_from_retry"] == 0

    assert row1.grades and row1.grades[0].diagnostics_json is not None
    row1_diag = json.loads(row1.grades[0].diagnostics_json)
    assert row1_diag["evaluation_raw_message"] == {"role": "assistant", "content": "90"}
    assert "evaluation_request_sha256" in row1_diag

    assert mc0.choices is not None and len(mc0.choices) == 2
    assert (mc0.choices[1].is_target, mc0.choices[1].is_selected) == (True, True)

    actual_scores = benchmark_scores(migrated_view)
    assert set(actual_scores) == set(_EXPECTED_CURATED_COVERAGE)
    for bench_name, expected_cov in _EXPECTED_CURATED_COVERAGE.items():
        assert actual_scores[bench_name].coverage == expected_cov
        assert actual_scores[bench_name].metrics == pytest.approx(_EXPECTED_CURATED_METRICS[bench_name])

    tasks = evaldash_samples.list_sample_tasks(str(root))
    assert tasks.available and [t.task for t in tasks.tasks] == ["math_chat", "mmlu_mc"]

    chat_page = evaldash_samples.fetch_samples(str(root), "math_chat", offset=0, limit=10, correct="all")
    assert chat_page.counts.model_dump() == {"all": 2, "correct": 1, "incorrect": 1, "ungraded": 0}
    rows_by_doc = {row.doc_id: row for row in chat_page.rows}
    assert (rows_by_doc["task-0"].output, rows_by_doc["task-0"].correct) == ("4", True)
    assert rows_by_doc["task-0"].trajectory_uri is not None
    artifact = evaldash_samples.fetch_artifact(str(root), rows_by_doc["task-0"].trajectory_uri)
    atif = json.loads(artifact.text or "{}")
    assert atif["schema_version"] == "ATIF-v1.2"
    assert any(step["source"] == "agent" and step["message"] == "4" for step in atif["steps"])

    mc_page = evaldash_samples.fetch_samples(str(root), "mmlu_mc", offset=0, limit=10, correct="all")
    [mc_row] = mc_page.rows
    assert (mc_row.kind, mc_row.model_choice, mc_row.target_choice, mc_row.prompt_text) == (
        SampleKind.MULTIPLE_CHOICE,
        1,
        1,
        "Who formulated relativity?",
    )

    second_summary = run_migration([target], status_prefix=str(tmp_path / "status-2"), client=LocalClient())
    assert [r["status"] for r in second_summary["reports"]] == [MigrationStatus.SKIPPED.value]


def test_legacy_eval_archive_and_parquet_migration_via_zephyr_readable_by_evaldash(tmp_path: Path) -> None:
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
                "tool_calls": [{"tool_call_id": "call-1", "function_name": "bash", "arguments": {"cmd": "pytest"}}],
                "observation": {"results": [{"source_call_id": "call-1", "content": "3 passed"}]},
                "metrics": {"prompt_tokens": 50, "completion_tokens": 20, "cost_usd": 0.002},
                "annotations": {"stop_reason": "stop"},
            },
        ],
    }

    with DataStore.open(str(src_archive), writer_id="legacy-writer") as store:
        store.table(
            LEGACY_SAMPLES_TABLE,
            schema=_LEGACY_SAMPLES_SCHEMA,
            primary_key=("task", "doc_id", "trial_id", "filter"),
            schema_version=4,
        )
        traj_uri = store.write_object(f"{trial_id}/trajectory.json", json.dumps(atif_trajectory).encode())
        with store.unbounded_transaction() as tx:
            tx.table(LEGACY_SAMPLES_TABLE).extend(
                [
                    _legacy_sample_row(
                        task="gsm8k",
                        doc_id="q1",
                        kind=SampleKind.GENERATION,
                        extraction_filter=filter_name,
                        prompt_text="What is 6 * 7?",
                        output="The answer is 42.",
                        extracted=extracted,
                        target_text="42",
                        grading={
                            "method": "lm-eval:exact_match",
                            "metric": f"exact_match,{filter_name}",
                            "filter": filter_name,
                            "score": score,
                            "passed": passed,
                        },
                        metrics={f"exact_match,{filter_name}": score},
                        correct=passed,
                    )
                    for filter_name, extracted, score, passed in (
                        ("strict-match", "41", 0.0, False),
                        ("flexible-extract", "42", 1.0, True),
                    )
                ]
                + [
                    _legacy_sample_row(
                        task="arc",
                        doc_id="a1",
                        kind=SampleKind.MULTIPLE_CHOICE,
                        extraction_filter="none",
                        prompt_text="Water boils at?",
                        choices=[
                            {"label": "A", "text": "100C", "loglikelihood": -0.1, "is_greedy": True},
                            {"label": "B", "text": "50C", "loglikelihood": -4.2, "is_greedy": False},
                        ],
                        model_choice=0,
                        target_choice=0,
                        grading={
                            "method": "lm-eval:acc_norm",
                            "metric": "acc_norm,none",
                            "filter": "none",
                            "score": 1.0,
                            "passed": True,
                        },
                        metrics={"acc_norm,none": 1.0},
                        correct=True,
                    ),
                    _legacy_sample_row(
                        task="sotopia-hard-harbor",
                        doc_id="s1",
                        kind=SampleKind.AGENTIC,
                        trial_id=trial_id,
                        trajectory_uri=traj_uri,
                        grading={"method": "harbor:verifier", "metric": "reward", "score": 1.0, "passed": True},
                        metrics={"reward": 1.0},
                        correct=True,
                    ),
                ]
            )
        store.seal()

    # Pure legacy samples_*.parquet directory without a FineStore archive.
    src_parquet = tmp_path / "legacy_parquet" / "results"
    dst_parquet = tmp_path / "migrated_parquet" / "results"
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

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "task": "hellaswag",
                    "doc_id": "h1",
                    "kind": SampleKind.GENERATION.value,
                    "prompt_text": "Complete the sentence",
                    "output": "finished",
                    "target_text": "finished",
                    "grading": {
                        "method": "lm-eval:acc",
                        "metric": "acc,none",
                        "filter": "none",
                        "score": 1.0,
                        "passed": True,
                        "detail": "{}",
                    },
                    "metrics": {"acc,none": 1.0},
                    "correct": True,
                    "doc": "{}",
                }
            ]
        ),
        src_parquet / "samples_hellaswag_20260719.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "task": "swe",
                    "doc_id": "swe-1",
                    "kind": SampleKind.AGENTIC.value,
                    "trajectory_uri": str(parquet_traj_file),
                    "grading": {
                        "method": "harbor:verifier",
                        "metric": "reward",
                        "filter": None,
                        "score": 1.0,
                        "passed": True,
                        "detail": "{}",
                    },
                    "metrics": {"reward": 1.0},
                    "correct": True,
                    "doc": "{}",
                }
            ]
        ),
        src_parquet / "samples_swe_20260719.parquet",
    )

    targets = [
        MigrationTarget(
            MigrationKind.LEGACY_EVAL, str(src_archive), str(dst_archive), StoragePartition("local", "local")
        ),
        MigrationTarget(
            MigrationKind.LEGACY_EVAL, str(src_parquet), str(dst_parquet), StoragePartition("local", "local")
        ),
    ]
    reports = {
        r["source_root"]: r
        for r in run_migration(targets, status_prefix=str(tmp_path / "status-legacy"), client=LocalClient())["reports"]
    }
    # gsm8k strict-match + flexible-extract merge into 1 RolloutAttempt, collapsing 4 source rows to 3.
    assert (reports[str(src_archive)]["status"], reports[str(src_archive)]["attempts_written"]) == ("migrated", 3)
    assert (reports[str(src_parquet)]["status"], reports[str(src_parquet)]["attempts_written"]) == ("migrated", 2)

    assert [t.task for t in evaldash_samples.list_sample_tasks(str(dst_archive)).tasks] == [
        "arc",
        "gsm8k",
        "sotopia-hard-harbor",
    ]

    gsm_strict = evaldash_samples.fetch_samples(
        str(dst_archive), "gsm8k", offset=0, limit=10, correct="all", extraction_filter="strict-match"
    )
    assert gsm_strict.extraction_filters == ("flexible-extract", "strict-match")
    assert (
        gsm_strict.rows[0].extracted == "41"
        and gsm_strict.rows[0].grading is not None
        and gsm_strict.rows[0].grading.score == 0.0
    )

    gsm_flex = evaldash_samples.fetch_samples(
        str(dst_archive), "gsm8k", offset=0, limit=10, correct="all", extraction_filter="flexible-extract"
    )
    assert (
        gsm_flex.rows[0].extracted == "42"
        and gsm_flex.rows[0].grading is not None
        and gsm_flex.rows[0].grading.score == 1.0
    )

    [h_row] = evaldash_samples.fetch_samples(
        str(dst_archive), "sotopia-hard-harbor", offset=0, limit=10, correct="all"
    ).rows
    assert h_row.kind is SampleKind.AGENTIC and h_row.trajectory_uri is not None
    traj_json = json.loads(evaldash_samples.fetch_artifact(str(dst_archive), h_row.trajectory_uri).text or "{}")
    assert traj_json["final_metrics"] == {"total_prompt_tokens": 50, "total_completion_tokens": 20}
    agent_step = next(s for s in traj_json["steps"] if s["source"] == "agent")
    assert agent_step["tool_calls"][0]["function_name"] == "bash"
    assert agent_step["observation"]["results"][0]["content"] == "3 passed"

    assert h_row.verifier_uris is not None
    assert evaldash_samples.fetch_artifact(str(dst_archive), h_row.verifier_uris.stdout).text == "pytest: 3 passed\n"
    assert (
        evaldash_samples.fetch_artifact(str(dst_archive), h_row.verifier_uris.stderr).text
        == "warning: minor deprecation\n"
    )

    [harbor_attempt] = list(read_rollout_attempts(ReadView(str(dst_archive)), evaluation="sotopia-hard-harbor"))
    summary_artifact = next(a for a in harbor_attempt.artifacts if a.path == "agent/sotopia-summary.json")
    assert (
        json.loads(evaldash_samples.fetch_artifact(str(dst_archive), summary_artifact.uri).text or "{}")
        == sotopia_summary
    )

    assert [t.task for t in evaldash_samples.list_sample_tasks(str(dst_parquet)).tasks] == ["hellaswag", "swe"]
    [swe_row] = evaldash_samples.fetch_samples(str(dst_parquet), "swe", offset=0, limit=10, correct="all").rows
    assert swe_row.verifier_uris is not None
    assert evaldash_samples.fetch_artifact(str(dst_parquet), swe_row.verifier_uris.stdout).text == "ok\n"


def test_rl_run_records_migration_via_zephyr_matches_answer_table_from_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_records_dir = tmp_path / "rl_export" / "run-records"
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "rl_backups"))
    attempt_id = "rl-attempt-1"
    eval_name = "eval/"

    # Write legacy variants on disk: "verified" + legacy_agentic=True on task-agentic, "error" on task-err.
    raw_eval_rows = [
        {
            "attempt_id": attempt_id,
            "step": 10,
            "evaluation": eval_name,
            "panel_name": "heldout",
            "panel_version": "v2",
            "task_id": "task-v1",
            "data_source": "math_src",
            "strata": TaskStrata(family="math", aai_category="scientific_reasoning", agentic=False).model_dump(),
            "task_digest": "digest-v1",
            "score": 1.0,
            "outcome": "graded",
            "error_type": None,
            "answers": [
                {
                    "ordinal": 0,
                    "native_uid": "uid-v1",
                    "optimization_reward": 1.0,
                    "verifier_score": 1.0,
                    "raw_verifier_score": 1.0,
                    "score_min": 0.0,
                    "score_max": 1.0,
                    "verification_status": "graded",
                    "passed": True,
                    "outcome": "graded",
                    "error_type": None,
                    "error_treatment": None,
                    "response_token_count": 2,
                    "rollout_id": "v1-rollout-0",
                }
            ],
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
            "strata": (
                TaskStrata(
                    aai_category="agents",
                    family="swe",
                    source="swe_bench",
                    topic="python",
                    difficulty="hard",
                    agentic=False,
                ).model_dump()
            ),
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
            "strata": (
                TaskStrata(
                    aai_category="coding",
                    family="code",
                    source="livecode",
                    topic="algo",
                    difficulty="medium",
                    agentic=False,
                ).model_dump()
            ),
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
            "legacy_agentic": False,
        },
    ]

    expected_answer_rows = [
        {
            "evaluation": eval_name,
            "step": 10,
            "task_id": "task-agentic",
            "answer": 0,
            "family": "swe",
            "aai_category": "agents",
            "source": "swe_bench",
            "topic": "python",
            "difficulty": "hard",
            "agentic": True,
            "score": 0.5,
            "scored": True,
            "response_token_count": 3,
        },
        {
            "evaluation": eval_name,
            "step": 10,
            "task_id": "task-err",
            "answer": 0,
            "family": "code",
            "aai_category": "coding",
            "source": "livecode",
            "topic": "algo",
            "difficulty": "medium",
            "agentic": False,
            "score": 0.0,
            "scored": False,
            "response_token_count": 1,
        },
        {
            "evaluation": eval_name,
            "step": 10,
            "task_id": "task-v1",
            "answer": 0,
            "family": "math",
            "aai_category": "scientific_reasoning",
            "source": "untagged",
            "topic": "untagged",
            "difficulty": "untagged",
            "agentic": False,
            "score": 1.0,
            "scored": True,
            "response_token_count": 2,
        },
    ]

    with DataStore.open(str(run_records_dir), writer_id="rl-fixture") as store:
        register_run_tables(store)
        register_rollout_tables(store)
        store.table(
            LEGACY_EVALUATIONS_TABLE,
            schema=_LEGACY_RL_EVALUATIONS_SCHEMA,
            primary_key=("attempt_id", "step", "evaluation", "task_id"),
            on_conflict=OnConflict.SUPERSEDE,
        )
        store.table(
            LEGACY_EVALUATION_TRACES_TABLE,
            schema=_LEGACY_RL_TRACES_SCHEMA,
            primary_key=("attempt_id", "step", "evaluation", "trace_index"),
            on_conflict=OnConflict.SUPERSEDE,
        )
        update_attempt(store, AttemptRecord(run_id="run-1", attempt_id=attempt_id, evaluation_storage_version=1))
        with store.unbounded_transaction() as tx:
            tx.table(METRICS_TABLE).add(
                MetricRow(attempt_id=attempt_id, step=10, name="train/loss", value=0.42).model_dump()
            )
            tx.table(ROLLOUT_ATTEMPTS_TABLE).add(
                RolloutAttempt(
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
                            source=GraderSource.TASK_GRADING, status=Outcome.GRADED, score=1.0, verdict=GradeVerdict.PASS
                        )
                    ],
                    outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
                ).model_dump()
            )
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
            tx.table(LEGACY_EVALUATIONS_TABLE).extend(raw_eval_rows)
            tx.table(LEGACY_EVALUATION_TRACES_TABLE).extend(
                [
                    {
                        "attempt_id": attempt_id,
                        "step": 10,
                        "evaluation": eval_name,
                        "trace_index": 0,
                        "ordinal": 0,
                        "native_uid": "uid-agentic",
                        "task_id": "task-agentic",
                        "data_source": "swe_src",
                        "is_last_step": True,
                        "prompt_token_ids": [10, 11],
                        "response_token_ids": [12, 13, 14],
                        "input_prompt": None,
                        "output_response": None,
                        "score": 0.5,
                        "token_rewards": None,
                        "stop_reason": "stop",
                        "exception_type": None,
                        "error_treatment": None,
                        "failure": None,
                        "env_class": "swe_harness",
                        "subset_id": None,
                        "verification": {
                            "status": "verified",
                            "reason": None,
                            "score": 5.0,
                            "passed": True,
                            "score_min": 0.0,
                            "score_max": 10.0,
                        },
                        "messages_json": json.dumps(
                            [{"role": "user", "content": "Fix bug"}, {"role": "assistant", "content": "Applied patch"}]
                        ),
                    },
                    {
                        "attempt_id": attempt_id,
                        "step": 10,
                        "evaluation": eval_name,
                        "trace_index": 1,
                        "ordinal": 0,
                        "native_uid": "uid-err",
                        "task_id": "task-err",
                        "data_source": "code_src",
                        "is_last_step": True,
                        "prompt_token_ids": [20],
                        "response_token_ids": [21],
                        "input_prompt": "Write quicksort",
                        "output_response": "def qs(): ...",
                        "score": 0.0,
                        "token_rewards": None,
                        "stop_reason": "error",
                        "exception_type": "TimeoutError",
                        "error_treatment": "zero_reward",
                        "failure": {
                            "exception_type": "TimeoutError",
                            "category": ErrorCategory.INFRASTRUCTURE.value,
                            "cause_type": None,
                            "operation": "grade",
                            "provider_status_code": None,
                            "retry_disposition": RetryDisposition.TRANSIENT.value,
                        },
                        "env_class": "code_harness",
                        "subset_id": None,
                        "verification": {
                            "status": "error",
                            "reason": "timed out",
                            "score": None,
                            "passed": False,
                            "score_min": 0.0,
                            "score_max": 1.0,
                        },
                        "messages_json": None,
                    },
                ]
            )

    target = MigrationTarget(
        MigrationKind.RL, str(run_records_dir), str(run_records_dir), StoragePartition("local", "local")
    )
    [report] = run_migration([target], status_prefix=str(tmp_path / "status-rl"), client=LocalClient())["reports"]
    assert (report["status"], report["attempts_written"], report["conversations_written"]) == ("migrated", 3, 3)

    post_view = ReadView(str(run_records_dir))
    tables = set(post_view.table_names())
    assert {RL_ATTEMPTS_TABLE, METRICS_TABLE} <= tables
    assert not ({LEGACY_EVALUATIONS_TABLE, LEGACY_EVALUATION_TRACES_TABLE} & tables)
    assert sum(1 for _ in post_view.iter_rows(METRICS_TABLE)) == 1

    migrated = list(read_rollout_attempts(post_view, attempt_id=attempt_id, phase="eval", evaluation=eval_name))
    by_task = {a.task_id: a for a in migrated}
    assert all(a.schema_version == 2 for a in migrated)

    v1 = by_task["task-v1"]
    assert v1.task_identity is not None and v1.task_identity.panel_name == "heldout"
    assert (v1.data_source, v1.passed) == ("math_src", True)
    assert v1.usage is not None and v1.usage.completion_tokens == 2

    agentic = by_task["task-agentic"]
    assert agentic.outcome.status is Outcome.GRADED
    assert agentic.task_identity is not None and agentic.task_identity.strata.agentic is True
    assert (by_task["task-err"].outcome.status, by_task["task-err"].error_treatment) == (
        Outcome.INFRA_ERROR,
        "zero_reward",
    )

    assert sorted(answer_table_from_rollouts(eval_name, migrated).to_pylist(), key=lambda r: r["task_id"]) == sorted(
        expected_answer_rows, key=lambda r: r["task_id"]
    )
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
    common_args = ["--target-prefix", str(target_prefix), "--records-prefix", str(records_prefix), "--kind", "curated"]

    runner = CliRunner()
    in_place_plan = runner.invoke(
        migration_cli, ["--plan", "--in-place", "--records-prefix", str(records_prefix), "--kind", "curated"]
    )
    assert in_place_plan.exit_code == 0, in_place_plan.output
    in_place_payload = json.loads(in_place_plan.stdout)
    assert (in_place_payload["status"], in_place_payload["total_targets"]) == ("dry_run", 1)

    plan_res = runner.invoke(migration_cli, ["--plan", *common_args])
    assert plan_res.exit_code == 0, plan_res.output
    plan_payload = json.loads(plan_res.stdout)
    assert (plan_payload["status"], plan_payload["total_targets"]) == ("dry_run", 1)
    assert not target_prefix.exists()

    run_res = runner.invoke(
        migration_cli, ["--run", "--local", *common_args, "--status-prefix", str(tmp_path / "cli-1")]
    )
    assert run_res.exit_code == 0, run_res.output
    [migrated_report] = json.loads(run_res.stdout)["reports"]
    assert (migrated_report["status"], migrated_report["records_updated"]) == ("migrated", 1)

    swapped_record = read_record(record_path(str(target_prefix), run_id))
    assert swapped_record.results_path == str(target_prefix / run_id / "results")
    assert LEGACY_ATTEMPTS_TABLE in ReadView(str(src_results)).table_names()
    actual_scored = score_curated_record(swapped_record)
    assert actual_scored.coverage == _EXPECTED_CURATED_COVERAGE
    for bench_name, expected_metrics in _EXPECTED_CURATED_METRICS.items():
        assert actual_scored.metrics[bench_name] == pytest.approx(expected_metrics)

    rerun_res = runner.invoke(
        migration_cli, ["--run", "--local", *common_args, "--status-prefix", str(tmp_path / "cli-2")]
    )
    assert rerun_res.exit_code == 0, rerun_res.output
    assert [r["status"] for r in json.loads(rerun_res.stdout)["reports"]] == ["skipped"]


def test_partitioning_uses_gcs_location_coreweave_config_and_blocks_cross_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration._gcs_bucket_region.cache_clear()
    bucket_regions = {"marin-us-central1": "us-central1", "marin-eu-west4": "europe-west4"}
    monkeypatch.setattr(migration, "get_bucket_location", lambda bucket: bucket_regions[bucket])
    try:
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
    finally:
        migration._gcs_bucket_region.cache_clear()


def test_curated_migration_delegates_grade_and_failure_to_canonical_codecs() -> None:
    live_grade = GradeResult(
        status=Outcome.GRADED,
        reward=0.75,
        error="partial credit",
        detail={"extracted": "42", "metric_weights": {"accuracy": 2.0}},
        passed=False,
        diagnostics={"grader_version": "v2"},
        failure=GradingFailure.GRADER_EXIT,
        score_min=0.0,
        score_max=1.0,
        duration_seconds=1.25,
        process=GraderProcess(exit_reason="exited", exit_code=1),
    )
    raw_grade = {
        "status": "graded",
        "reward": 0.75,
        "error": "partial credit",
        "detail": {"extracted": "42", "metric_weights": {"accuracy": 2.0}},
        "passed": False,
        "diagnostics": {"grader_version": "v2"},
        "failure": "grader_exit",
        "duration_seconds": 1.25,
        "process": {"exit_reason": "exited", "exit_code": 1},
    }
    raw_blob = {
        "task": {"grader": {"kind": "verifyit"}},
        "evaluation_raw_message": {"role": "assistant", "content": "42"},
        "evaluation_request_sha256": "deadbeef",
        "reused_response_from_retry": 0,
    }
    [migrated_grade] = legacy_read._curated_grades(
        {"error": None},
        protocol=CHAT_PROTOCOL.model_dump(mode="json"),
        sample={},
        raw_blob=raw_blob,
        raw_convs=(),
        raw_grade=raw_grade,
        metrics_dict={"accuracy": 0.75},
        outcome_status=Outcome.GRADED,
        is_likelihood=False,
    )
    expected_grade = rollout_grade(
        live_grade,
        GraderSource.TASK_GRADING,
        method="taskcompendium:verifyit",
        metric=CHAT_PROTOCOL.primary_metric,
        extracted="42",
        metric_weights={"accuracy": 2.0},
        extra_diagnostics={
            "evaluation_raw_message": {"role": "assistant", "content": "42"},
            "evaluation_request_sha256": "deadbeef",
            "reused_response_from_retry": 0,
        },
    )
    assert migrated_grade == expected_grade

    live_error = ErrorIdentity(
        exception_type="APITimeoutError",
        category=ErrorCategory.INFRASTRUCTURE,
        cause_type="TimeoutError",
        operation="generate",
        provider_status_code=504,
        retry_disposition=RetryDisposition.TRANSIENT,
        diagnostics={"attempt": 1},
    )
    migrated_failure = legacy_read._build_failure(
        live_error.model_dump(mode="json"),
        diagnostics={"provider_error": "gateway timeout"},
    )
    expected_failure = rollout_failure(live_error, extra_diagnostics={"provider_error": "gateway timeout"})
    assert migrated_failure == expected_failure


def _snapshot_tree(root: Path) -> list[tuple[str, int]]:
    return sorted((str(p.relative_to(root)), p.stat().st_size if p.is_file() else -1) for p in root.rglob("*"))


def _clear_evaldash_caches() -> None:
    for cache in (
        evaldash_samples._rollout_task_cache,
        evaldash_samples._artifact_cache,
        evaldash_samples._discovery_cache,
        evaldash_samples._view_cache,
    ):
        with cache._lock:
            cache._entries.clear()


def test_in_memory_legacy_reads_match_post_migration_across_all_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "backups"))

    # 1. Curated evaluation archive (evaluation_attempts + samples + blobs)
    curated_root = tmp_path / "curated"
    _build_legacy_curated_eval_root(curated_root)
    curated_record = EvalRunRecord(
        run_id="curated-parity-1",
        group_id="curated-parity-1",
        created_at="2026-12-01T00:00:00Z",
        user="tester",
        model=ModelRef(name="test-model", location="hf://test/model", backend="vllm"),
        eval=EvalRef(
            name="curated",
            mechanism="curated",
            curated=CuratedRef(datasets=(CHAT_DATASET, MC_DATASET), settings=CuratedSettings()),
        ),
        hardware=HardwareRef(platform="local", accelerator="cpu", region_or_cluster="local"),
        status=RunStatus.SUCCEEDED,
        error=None,
        results_path=str(curated_root),
        metrics={},
        jobs={},
        log_tails={},
        provenance=Provenance(git_sha="deadbeef", launch_host="localhost"),
    )

    before_tree = _snapshot_tree(curated_root)
    pre_scores = benchmark_scores(open_rollout_view(str(curated_root)))
    pre_scored_record = score_curated_record(curated_record)
    pre_tasks = evaldash_samples.list_sample_tasks(str(curated_root))
    pre_pages = {
        t.task: evaldash_samples.fetch_samples(str(curated_root), t.task, offset=0, limit=50, correct="all")
        for t in pre_tasks.tasks
    }
    pre_artifacts = {
        (task, row.doc_id): evaldash_samples.fetch_artifact(str(curated_root), row.trajectory_uri)
        for task, page in pre_pages.items()
        for row in page.rows
        if row.trajectory_uri is not None
    }
    pre_attempts = sorted(
        read_rollout_attempts(open_rollout_view(str(curated_root))), key=lambda a: (a.attempt_id, a.rollout_id)
    )
    assert pre_attempts
    pre_convs = list(
        read_rollout_conversations(open_rollout_view(str(curated_root)), attempt_id=pre_attempts[0].attempt_id)
    )
    assert _snapshot_tree(curated_root) == before_tree

    report = migrate_curated_eval_root(str(curated_root), str(curated_root))
    assert report.status is MigrationStatus.MIGRATED
    _clear_evaldash_caches()

    post_scores = benchmark_scores(open_rollout_view(str(curated_root)))
    post_scored_record = score_curated_record(curated_record)
    post_tasks = evaldash_samples.list_sample_tasks(str(curated_root))
    post_pages = {
        t.task: evaldash_samples.fetch_samples(str(curated_root), t.task, offset=0, limit=50, correct="all")
        for t in post_tasks.tasks
    }
    post_artifacts = {
        (task, row.doc_id): evaldash_samples.fetch_artifact(str(curated_root), row.trajectory_uri)
        for task, page in post_pages.items()
        for row in page.rows
        if row.trajectory_uri is not None
    }
    post_attempts = sorted(
        read_rollout_attempts(open_rollout_view(str(curated_root))), key=lambda a: (a.attempt_id, a.rollout_id)
    )
    post_convs = list(
        read_rollout_conversations(open_rollout_view(str(curated_root)), attempt_id=post_attempts[0].attempt_id)
    )

    assert pre_scores == post_scores
    assert pre_scored_record == post_scored_record
    assert [t.task for t in pre_tasks.tasks] == [t.task for t in post_tasks.tasks]
    assert pre_pages == post_pages
    assert pre_artifacts == post_artifacts
    assert pre_attempts == post_attempts
    assert pre_convs == post_convs

    # 2. Legacy lm-eval FineStore `samples` archive (multi-filter + MC)
    lm_eval_root = tmp_path / "legacy-lm-eval"
    lm_rows = [
        _legacy_sample_row(
            task="gsm8k",
            doc_id="0",
            kind=SampleKind.GENERATION,
            extraction_filter="strict-match",
            prompt_text="1+1?",
            output="2",
            extracted="2",
            target_text="2",
            grading={
                "method": "lm-eval:exact",
                "metric": "exact_match",
                "filter": "strict-match",
                "score": 0.0,
                "passed": False,
            },
            metrics={"exact_match": 0.0},
            correct=False,
        ),
        _legacy_sample_row(
            task="gsm8k",
            doc_id="0",
            kind=SampleKind.GENERATION,
            extraction_filter="flexible-extract",
            prompt_text="1+1?",
            output="2",
            extracted="2",
            target_text="2",
            grading={
                "method": "lm-eval:exact",
                "metric": "exact_match",
                "filter": "flexible-extract",
                "score": 1.0,
                "passed": True,
            },
            metrics={"exact_match": 1.0},
            correct=True,
        ),
        _legacy_sample_row(
            task="arc",
            doc_id="1",
            kind=SampleKind.MULTIPLE_CHOICE,
            prompt_text="Sky color?",
            choices=[
                {"label": "A", "text": "blue", "loglikelihood": -0.1, "is_greedy": True},
                {"label": "B", "text": "green", "loglikelihood": -2.0, "is_greedy": False},
            ],
            model_choice=0,
            target_choice=0,
            metrics={"acc": 1.0},
            correct=True,
        ),
    ]
    with DataStore.open(str(lm_eval_root)) as store:
        store.table(
            LEGACY_SAMPLES_TABLE,
            primary_key=("task", "doc_id", "trial_id", "filter"),
            schema=_LEGACY_SAMPLES_SCHEMA,
        ).extend(lm_rows)

    before_lm = _snapshot_tree(lm_eval_root)
    pre_lm_tasks = evaldash_samples.list_sample_tasks(str(lm_eval_root))
    pre_lm_pages = {
        t.task: evaldash_samples.fetch_samples(str(lm_eval_root), t.task, offset=0, limit=50, correct="all")
        for t in pre_lm_tasks.tasks
    }
    pre_lm_attempts = sorted(
        read_rollout_attempts(open_rollout_view(str(lm_eval_root))), key=lambda a: (a.attempt_id, a.rollout_id)
    )
    pre_lm_convs = list(
        read_rollout_conversations(open_rollout_view(str(lm_eval_root)), attempt_id=pre_lm_attempts[0].attempt_id)
    )
    assert _snapshot_tree(lm_eval_root) == before_lm

    lm_report = migration.migrate_legacy_eval_root(str(lm_eval_root), str(lm_eval_root))
    assert lm_report.status is MigrationStatus.MIGRATED
    _clear_evaldash_caches()

    post_lm_tasks = evaldash_samples.list_sample_tasks(str(lm_eval_root))
    post_lm_pages = {
        t.task: evaldash_samples.fetch_samples(str(lm_eval_root), t.task, offset=0, limit=50, correct="all")
        for t in post_lm_tasks.tasks
    }
    post_lm_attempts = sorted(
        read_rollout_attempts(open_rollout_view(str(lm_eval_root))), key=lambda a: (a.attempt_id, a.rollout_id)
    )
    post_lm_convs = list(
        read_rollout_conversations(open_rollout_view(str(lm_eval_root)), attempt_id=post_lm_attempts[0].attempt_id)
    )
    assert [t.task for t in pre_lm_tasks.tasks] == [t.task for t in post_lm_tasks.tasks]
    assert pre_lm_pages == post_lm_pages
    assert pre_lm_attempts == post_lm_attempts
    assert pre_lm_convs == post_lm_convs

    # 3. Loose `samples_*.parquet`-only directory (no FineStore archive)
    loose_root = tmp_path / "loose-samples"
    loose_root.mkdir()
    pq.write_table(pa.Table.from_pylist(lm_rows, schema=_LEGACY_SAMPLES_SCHEMA), loose_root / "samples_all.parquet")

    before_loose = _snapshot_tree(loose_root)
    pre_loose_tasks = evaldash_samples.list_sample_tasks(str(loose_root))
    pre_loose_pages = {
        t.task: evaldash_samples.fetch_samples(str(loose_root), t.task, offset=0, limit=50, correct="all")
        for t in pre_loose_tasks.tasks
    }
    pre_loose_attempts = sorted(
        read_rollout_attempts(open_rollout_view(str(loose_root))), key=lambda a: (a.attempt_id, a.rollout_id)
    )
    pre_loose_convs = list(
        read_rollout_conversations(open_rollout_view(str(loose_root)), attempt_id=pre_loose_attempts[0].attempt_id)
    )
    assert _snapshot_tree(loose_root) == before_loose

    loose_report = migration.migrate_legacy_eval_root(str(loose_root), str(loose_root))
    assert loose_report.status is MigrationStatus.MIGRATED
    _clear_evaldash_caches()

    post_loose_tasks = evaldash_samples.list_sample_tasks(str(loose_root))
    post_loose_pages = {
        t.task: evaldash_samples.fetch_samples(str(loose_root), t.task, offset=0, limit=50, correct="all")
        for t in post_loose_tasks.tasks
    }
    post_loose_attempts = sorted(
        read_rollout_attempts(open_rollout_view(str(loose_root))), key=lambda a: (a.attempt_id, a.rollout_id)
    )
    post_loose_convs = list(
        read_rollout_conversations(open_rollout_view(str(loose_root)), attempt_id=post_loose_attempts[0].attempt_id)
    )
    assert [t.task for t in pre_loose_tasks.tasks] == [t.task for t in post_loose_tasks.tasks]
    assert pre_loose_pages == post_loose_pages
    assert pre_loose_attempts == post_loose_attempts
    assert pre_loose_convs == post_loose_convs

    # 4. Legacy RL `run-records` archive (`evaluations` + `evaluation_traces` + v1 `rollout_attempts`)
    rl_export = tmp_path / "rl-parity-export"
    rl_records = rl_export / "run-records"
    aid = "rl-parity-attempt"
    with DataStore.open(str(rl_records)) as store:
        tables = register_run_tables(store)
        register_rollout_tables(store)
        update_attempt(store, AttemptRecord(run_id="rl-run", attempt_id=aid, evaluation_storage_version=1))
        tables[METRICS_TABLE].extend([MetricRow(attempt_id=aid, step=10, name="loss", value=0.25).model_dump()])
        store.table(
            LEGACY_EVALUATIONS_TABLE,
            primary_key=("attempt_id", "evaluation", "step", "task_id"),
            schema=_LEGACY_RL_EVALUATIONS_SCHEMA,
        ).extend(
            [
                {
                    "attempt_id": aid,
                    "step": 10,
                    "evaluation": "eval/",
                    "panel_name": "heldout",
                    "panel_version": "v1",
                    "task_id": "task-1",
                    "data_source": "math",
                    "strata": TaskStrata(family="math", aai_category="math", agentic=False).model_dump(),
                    "task_digest": "dig-1",
                    "score": 1.0,
                    "outcome": "verified",
                    "error_type": None,
                    "answers": [
                        {
                            "ordinal": 0,
                            "native_uid": "uid-1",
                            "optimization_reward": 1.0,
                            "verifier_score": 1.0,
                            "raw_verifier_score": 1.0,
                            "score_min": 0.0,
                            "score_max": 1.0,
                            "verification_status": "verified",
                            "passed": True,
                            "outcome": "verified",
                            "error_type": None,
                            "error_treatment": None,
                            "response_token_count": 4,
                            "rollout_id": None,
                        }
                    ],
                    "legacy_agentic": None,
                }
            ]
        )
        store.table(
            LEGACY_EVALUATION_TRACES_TABLE,
            primary_key=("attempt_id", "evaluation", "step", "native_uid", "ordinal", "trace_index"),
            schema=_LEGACY_RL_TRACES_SCHEMA,
        ).extend(
            [
                {
                    "attempt_id": aid,
                    "step": 10,
                    "evaluation": "eval/",
                    "trace_index": 0,
                    "ordinal": 0,
                    "native_uid": "uid-1",
                    "task_id": "task-1",
                    "data_source": "math",
                    "is_last_step": True,
                    "prompt_token_ids": [1, 2],
                    "response_token_ids": [3, 4, 5, 6],
                    "input_prompt": "Solve 2+2",
                    "output_response": "4",
                    "score": 1.0,
                    "token_rewards": None,
                    "stop_reason": "stop",
                    "exception_type": None,
                    "error_treatment": None,
                    "failure": None,
                    "env_class": "math_env",
                    "subset_id": None,
                    "verification": {
                        "status": "verified",
                        "reason": None,
                        "score": 1.0,
                        "passed": True,
                        "score_min": 0.0,
                        "score_max": 1.0,
                    },
                    "messages_json": json.dumps(
                        [{"role": "user", "content": "Solve 2+2"}, {"role": "assistant", "content": "4"}]
                    ),
                }
            ]
        )
        train_v1 = RolloutAttempt(
            schema_version=1,
            attempt_id=aid,
            rollout_id="train-0",
            phase="train",
            policy_step=1,
            group_id="g1",
            repetition_index=0,
            retry_index=0,
            task_id="task-1",
            native_uid="uid-1",
            harness="math_env",
            outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
        )
        train_conv = RolloutConversation(
            attempt_id=aid,
            rollout_id="train-0",
            conversation_index=0,
            messages=[rollout_message(RolloutChatMessage(role="user", content="hi"))],
        )
        with store.transaction() as tx:
            tx.table(ROLLOUT_ATTEMPTS_TABLE).add(train_v1.model_dump())
            tx.table(ROLLOUT_CONVERSATIONS_TABLE).add(train_conv.model_dump())

    before_rl = _snapshot_tree(rl_records)
    pre_rl_digest = attempt_evidence_digest(str(rl_export), aid)
    pre_rl_eval = sorted(
        read_rollout_attempts(open_rollout_view(str(rl_records)), attempt_id=aid, phase="eval"),
        key=lambda a: (a.attempt_id, a.rollout_id),
    )
    pre_rl_train = sorted(
        read_rollout_attempts(open_rollout_view(str(rl_records)), attempt_id=aid, phase="train"),
        key=lambda a: (a.attempt_id, a.rollout_id),
    )
    pre_rl_answers = answer_table_from_rollouts("eval/", pre_rl_eval).to_pylist()
    pre_rl_convs = list(read_rollout_conversations(open_rollout_view(str(rl_records)), attempt_id=aid))
    assert _snapshot_tree(rl_records) == before_rl

    rl_report = migration.migrate_rl_run_records_root(str(rl_records), str(rl_records))
    assert rl_report.status is MigrationStatus.MIGRATED

    post_rl_digest = attempt_evidence_digest(str(rl_export), aid)
    post_rl_eval = sorted(
        read_rollout_attempts(open_rollout_view(str(rl_records)), attempt_id=aid, phase="eval"),
        key=lambda a: (a.attempt_id, a.rollout_id),
    )
    post_rl_train = sorted(
        read_rollout_attempts(open_rollout_view(str(rl_records)), attempt_id=aid, phase="train"),
        key=lambda a: (a.attempt_id, a.rollout_id),
    )
    post_rl_answers = answer_table_from_rollouts("eval/", post_rl_eval).to_pylist()
    post_rl_convs = list(read_rollout_conversations(open_rollout_view(str(rl_records)), attempt_id=aid))

    assert pre_rl_digest == post_rl_digest
    assert pre_rl_eval == post_rl_eval
    assert pre_rl_train == post_rl_train
    assert pre_rl_answers == post_rl_answers
    assert pre_rl_convs == post_rl_convs


def test_in_memory_harbor_artifacts_parity_and_single_conversion_memoization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "backups"))

    harbor_root = tmp_path / "harbor_eval" / "results"
    trial_id = "sotopia-trial-99"
    attempt_dir = harbor_root / "harbor_jobs" / "job_2026" / trial_id / "attempts" / "001"
    (attempt_dir / "verifier").mkdir(parents=True)
    (attempt_dir / "agent").mkdir(parents=True)
    (harbor_root / "harbor_jobs" / "job_2026" / trial_id / "result.json").write_text(
        json.dumps({"trial_relpath": f"{trial_id}/attempts/001"})
    )
    (attempt_dir / "verifier" / "test-stdout.txt").write_text("pytest: 5 passed\n")
    (attempt_dir / "verifier" / "test-stderr.txt").write_text("warning: deprecations\n")
    sotopia_summary = {"goal_score": 1.0, "turns": 3}
    (attempt_dir / "agent" / "sotopia-summary.json").write_text(json.dumps(sotopia_summary))
    trajectory_file = attempt_dir / "agent" / "trajectory.json"
    trajectory_payload = {
        "schema_version": "ATIF-v1.2",
        "steps": [
            {"step_id": 1, "source": "user", "message": "Solve the coding issue."},
            {
                "step_id": 2,
                "source": "agent",
                "model_name": "agent-v2",
                "message": "Running tests.",
                "tool_calls": [{"tool_call_id": "call-1", "function_name": "bash", "arguments": {"cmd": "pytest"}}],
                "observation": {"results": [{"source_call_id": "call-1", "content": "5 passed"}]},
                "metrics": {"prompt_tokens": 40, "completion_tokens": 15},
                "annotations": {"stop_reason": "stop"},
            },
        ],
    }
    trajectory_file.write_text(json.dumps(trajectory_payload))

    with DataStore.open(str(harbor_root), writer_id="legacy-harbor") as store:
        store.table(
            LEGACY_SAMPLES_TABLE,
            schema=_LEGACY_SAMPLES_SCHEMA,
            primary_key=("task", "doc_id", "trial_id", "filter"),
            schema_version=4,
        ).extend(
            [
                _legacy_sample_row(
                    task="sotopia-hard-harbor",
                    doc_id="s1",
                    kind=SampleKind.AGENTIC,
                    trial_id=trial_id,
                    trajectory_uri=str(trajectory_file),
                    grading={"method": "harbor:verifier", "metric": "reward", "score": 1.0, "passed": True},
                    metrics={"reward": 1.0},
                    correct=True,
                ),
                _legacy_sample_row(
                    task="gsm8k",
                    doc_id="g1",
                    kind=SampleKind.GENERATION,
                    prompt_text="2+2?",
                    output="4",
                    extracted="4",
                    target_text="4",
                    grading={"method": "lm-eval:exact", "metric": "exact_match", "score": 1.0, "passed": True},
                    metrics={"exact_match": 1.0},
                    correct=True,
                ),
            ]
        )

    before_tree = _snapshot_tree(harbor_root)
    _clear_evaldash_caches()

    convert_calls = 0
    orig_convert = legacy_read.convert_legacy_eval_archive

    def _counting_convert(*args: Any, **kwargs: Any):
        nonlocal convert_calls
        convert_calls += 1
        return orig_convert(*args, **kwargs)

    monkeypatch.setattr(legacy_read, "convert_legacy_eval_archive", _counting_convert)

    # Pre-migration EvalDash must serve identical tasks, rows, trajectory, verifier logs, and Sotopia summary,
    # converting the legacy root only once across discovery, paging, and all artifact requests.
    pre_tasks = evaldash_samples.list_sample_tasks(str(harbor_root))
    pre_pages = {
        t.task: evaldash_samples.fetch_samples(str(harbor_root), t.task, offset=0, limit=50, correct="all")
        for t in pre_tasks.tasks
    }
    [pre_harbor_row] = pre_pages["sotopia-hard-harbor"].rows
    assert pre_harbor_row.trajectory_uri is not None
    assert pre_harbor_row.verifier_uris is not None
    assert pre_harbor_row.summary_uri is not None

    pre_traj = evaldash_samples.fetch_artifact(str(harbor_root), pre_harbor_row.trajectory_uri)
    pre_stdout = evaldash_samples.fetch_artifact(str(harbor_root), pre_harbor_row.verifier_uris.stdout)
    pre_stderr = evaldash_samples.fetch_artifact(str(harbor_root), pre_harbor_row.verifier_uris.stderr)
    pre_summary = evaldash_samples.fetch_artifact(str(harbor_root), pre_harbor_row.summary_uri)
    assert pre_traj.available and pre_stdout.text == "pytest: 5 passed\n"
    assert pre_stderr.text == "warning: deprecations\n"
    assert json.loads(pre_summary.text or "{}") == sotopia_summary
    assert convert_calls == 1

    # Verify LegacyRolloutView is rejected by write guards and memoizes conversion across repeated per-attempt calls.
    legacy_view = open_rollout_view(str(harbor_root))
    assert isinstance(legacy_view, legacy_read.LegacyRolloutView)
    with pytest.raises(UnmigratedRolloutStorageError):
        require_rollout_storage(legacy_view)

    memoized_view = open_rollout_view(str(harbor_root))
    attempts = list(read_rollout_attempts(memoized_view))
    assert len(attempts) == 2
    for att in attempts:
        assert read_rollout_attempt(memoized_view, attempt_id=att.attempt_id, rollout_id=att.rollout_id) == att
        convs = list(read_rollout_conversations(memoized_view, attempt_id=att.attempt_id, rollout_id=att.rollout_id))
        assert len(convs) == 1
    assert convert_calls == 2

    # Raw ReadView passed directly to rollouts.py also gets memoized in the WeakKeyDictionary cache.
    raw_view = ReadView(str(harbor_root))
    raw_attempts = list(read_rollout_attempts(raw_view))
    for att in raw_attempts:
        convs = list(read_rollout_conversations(raw_view, attempt_id=att.attempt_id, rollout_id=att.rollout_id))
        assert len(convs) == 1
    assert convert_calls == 3

    # iter_rollouts on a legacy root also converts only once.
    records = list(iter_rollouts(str(harbor_root), attempt_id=attempts[0].attempt_id))
    assert len(records) == 2
    assert convert_calls == 4

    monkeypatch.setattr(legacy_read, "convert_legacy_eval_archive", orig_convert)
    assert _snapshot_tree(harbor_root) == before_tree

    # Migrate in-place and assert byte-for-byte EvalDash parity with pre-migration reads.
    report = migration.migrate_legacy_eval_root(str(harbor_root), str(harbor_root))
    assert report.status is MigrationStatus.MIGRATED
    _clear_evaldash_caches()

    post_tasks = evaldash_samples.list_sample_tasks(str(harbor_root))
    post_pages = {
        t.task: evaldash_samples.fetch_samples(str(harbor_root), t.task, offset=0, limit=50, correct="all")
        for t in post_tasks.tasks
    }
    [post_harbor_row] = post_pages["sotopia-hard-harbor"].rows
    assert post_harbor_row.trajectory_uri is not None
    assert post_harbor_row.verifier_uris is not None
    assert post_harbor_row.summary_uri is not None

    post_traj = evaldash_samples.fetch_artifact(str(harbor_root), post_harbor_row.trajectory_uri)
    post_stdout = evaldash_samples.fetch_artifact(str(harbor_root), post_harbor_row.verifier_uris.stdout)
    post_stderr = evaldash_samples.fetch_artifact(str(harbor_root), post_harbor_row.verifier_uris.stderr)
    post_summary = evaldash_samples.fetch_artifact(str(harbor_root), post_harbor_row.summary_uri)

    assert [t.task for t in pre_tasks.tasks] == [t.task for t in post_tasks.tasks]
    assert pre_pages == post_pages
    assert pre_traj == post_traj
    assert pre_stdout == post_stdout
    assert pre_stderr == post_stderr
    assert pre_summary == post_summary


def test_legacy_rl_eval_reads_skip_training_attempts_and_conversations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rl_records = tmp_path / "rl_scoped" / "run-records"
    attempt_id = "rl-scoped-attempt"
    eval_name = "eval/"
    with DataStore.open(str(rl_records)) as store:
        register_run_tables(store)
        register_rollout_tables(store)
        update_attempt(store, AttemptRecord(run_id="rl-run", attempt_id=attempt_id, evaluation_storage_version=1))
        store.table(
            LEGACY_EVALUATIONS_TABLE,
            primary_key=("attempt_id", "evaluation", "step", "task_id"),
            schema=_LEGACY_RL_EVALUATIONS_SCHEMA,
        ).extend(
            [
                {
                    "attempt_id": attempt_id,
                    "step": 10,
                    "evaluation": eval_name,
                    "panel_name": "heldout",
                    "panel_version": "v1",
                    "task_id": "task-1",
                    "data_source": "math",
                    "strata": TaskStrata(family="math", aai_category="math", agentic=False).model_dump(),
                    "task_digest": "dig-1",
                    "score": 1.0,
                    "outcome": "verified",
                    "error_type": None,
                    "answers": [
                        {
                            "ordinal": 0,
                            "native_uid": "uid-1",
                            "optimization_reward": 1.0,
                            "verifier_score": 1.0,
                            "raw_verifier_score": 1.0,
                            "score_min": 0.0,
                            "score_max": 1.0,
                            "verification_status": "verified",
                            "passed": True,
                            "outcome": "verified",
                            "error_type": None,
                            "error_treatment": None,
                            "response_token_count": 4,
                            "rollout_id": None,
                        }
                    ],
                    "legacy_agentic": None,
                }
            ]
        )
        train_v1 = RolloutAttempt(
            schema_version=1,
            attempt_id=attempt_id,
            rollout_id="train-0",
            phase="train",
            policy_step=1,
            group_id="g1",
            repetition_index=0,
            retry_index=0,
            task_id="task-1",
            native_uid="uid-1",
            harness="math_env",
            outcome=RolloutOutcome(status=Outcome.GRADED, reward=1.0),
        )
        train_conv = RolloutConversation(
            attempt_id=attempt_id,
            rollout_id="train-0",
            conversation_index=0,
            messages=[rollout_message(RolloutChatMessage(role="user", content="train prompt"))],
        )
        with store.transaction() as tx:
            tx.table(ROLLOUT_ATTEMPTS_TABLE).add(train_v1.model_dump())
            tx.table(ROLLOUT_CONVERSATIONS_TABLE).add(train_conv.model_dump())

    raw = ReadView(str(rl_records))
    scanned_tables: list[tuple[str, Any]] = []
    orig_iter_rows = raw.iter_rows

    def _recording_iter_rows(table: str, *, columns: Any = None, where: Any = None):
        scanned_tables.append((table, where))
        return orig_iter_rows(table, columns=columns, where=where)

    monkeypatch.setattr(raw, "iter_rows", _recording_iter_rows)
    view = legacy_read.LegacyRolloutView.from_view(raw)

    eval_attempts = list(read_rollout_attempts(view, attempt_id=attempt_id, phase="eval", evaluation=eval_name))
    assert len(eval_attempts) == 1
    assert eval_attempts[0].phase == "eval"
    # Must push attempt_id and phase=="eval" down and never scan training rollout_conversations.
    assert not any(table == ROLLOUT_CONVERSATIONS_TABLE for table, _ in scanned_tables)
    att_scans = [where for table, where in scanned_tables if table == ROLLOUT_ATTEMPTS_TABLE]
    assert att_scans and all(("phase", "==", "eval") in (w or []) for w in att_scans)
    eval_scans = [where for table, where in scanned_tables if table == LEGACY_EVALUATIONS_TABLE]
    assert eval_scans and all(("attempt_id", "==", attempt_id) in (w or []) for w in eval_scans)

    # Second eval read on the same view hits the memoized slice without re-scanning anything.
    before_second = len(scanned_tables)
    again = list(read_rollout_attempts(view, attempt_id=attempt_id, phase="eval"))
    assert len(again) == len(eval_attempts)
    assert len(scanned_tables) == before_second
