# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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
from finestore.layout import OnConflict, TableMetadata, TableNameConflict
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


def _attempt_row(
    dataset: str,
    task_id: str,
    source_row: str,
    *,
    retry: int = 0,
    phase: AttemptPhase = AttemptPhase.FINISHED,
    outcome: Outcome | None = Outcome.GRADED,
    error: str | None = None,
    result_blob: str | None = None,
    prompt_tokens: int | None = 10,
    completion_tokens: int | None = 4,
    stop_reason: str | None = "stop",
) -> dict[str, Any]:
    return Attempt(
        dataset=dataset,
        task_id=task_id,
        source_row=source_row,
        trial=0,
        retry=retry,
        phase=phase,
        seed=42,
        outcome=outcome,
        error=error,
        result_blob=result_blob,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        stop_reason=stop_reason,
    ).model_dump(mode="json")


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

            tx.table(ATTEMPTS_TABLE).extend(
                [
                    _attempt_row(
                        CHAT_DATASET,
                        "task-0",
                        "row-0",
                        phase=AttemptPhase.STARTED,
                        outcome=None,
                        prompt_tokens=None,
                        completion_tokens=None,
                        stop_reason=None,
                    ),
                    _attempt_row(
                        CHAT_DATASET,
                        "task-0",
                        "row-0",
                        retry=0,
                        outcome=Outcome.INFRA_ERROR,
                        error="judge timeout",
                        result_blob="evaluation/attempts/row0_retry0.json",
                    ),
                    _attempt_row(
                        CHAT_DATASET, "task-0", "row-0", retry=1, result_blob="evaluation/attempts/row0_retry1.json"
                    ),
                    _attempt_row(
                        CHAT_DATASET,
                        "task-1",
                        "row-1",
                        result_blob="evaluation/attempts/row1_retry0.json",
                        prompt_tokens=12,
                        completion_tokens=64,
                        stop_reason="length",
                    ),
                    _attempt_row(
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
            sample_rows = [
                (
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
                    f"{CHAT_DATASET}/0/0",
                ),
                (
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
                    f"{CHAT_DATASET}/0/1",
                ),
                (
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
                    f"{CHAT_DATASET}/0/0",
                ),
                (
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
                        grading=Grading(method="taskcompendium:likelihood", metric="accuracy", score=1.0, passed=True),
                        metrics={"accuracy": 1.0},
                        correct=True,
                        doc=json.dumps({"source": "mc-0", "groups": {"subject": "physics"}}),
                    ),
                    f"{MC_DATASET}/0/0",
                ),
            ]
            tx.table(ARCHIVE_SAMPLES_TABLE).extend(
                sample_to_archive_row(sample, trial_id=tid) for sample, tid in sample_rows
            )
        store.seal()


def test_curated_eval_migration_via_zephyr_preserves_scores_transcripts_and_reuse_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "curated_run" / "results"
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "backups"))
    _build_legacy_curated_eval_root(root)
    expected_scores = benchmark_scores(ReadView(str(root)))

    target = MigrationTarget(MigrationKind.CURATED, str(root), str(root), StoragePartition("local", "local"))
    [report] = run_migration([target], status_prefix=str(tmp_path / "status-1"), client=LocalClient())["reports"]
    assert (report["status"], report["attempts_written"], report["conversations_written"]) == ("migrated", 4, 4)
    assert (
        report["parity"]["scores_matched"],
        report["parity"]["pass_fail_matched"],
        report["parity"]["non_empty_transcripts"],
    ) == (True, True, 4)
    backup_dir = Path(report["backup_prefix"].removeprefix("file://"))
    assert (backup_dir / ATTEMPTS_TABLE / "_schema.json").exists()

    migrated_view = ReadView(str(root))
    tables = set(migrated_view.table_names())
    assert {ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE} <= tables
    assert not ({ATTEMPTS_TABLE, ARCHIVE_SAMPLES_TABLE} & tables)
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
    assert set(actual_scores) == set(expected_scores)
    for bench_name, expected in expected_scores.items():
        assert actual_scores[bench_name].coverage == expected.coverage
        assert actual_scores[bench_name].metrics == pytest.approx(expected.metrics)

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

    with EvaluationStore.open(str(src_archive), writer_id="legacy-writer") as store:
        traj_uri = store.add_artifact(f"{trial_id}/trajectory.json", json.dumps(atif_trajectory).encode())
        for filter_name, extracted, score, passed in (
            ("strict-match", "41", 0.0, False),
            ("flexible-extract", "42", 1.0, True),
        ):
            store.add_sample(
                EvalSample(
                    task="gsm8k",
                    doc_id="q1",
                    kind=SampleKind.GENERATION,
                    prompt_text="What is 6 * 7?",
                    output="The answer is 42.",
                    extracted=extracted,
                    target_text="42",
                    grading=Grading(
                        method="lm-eval:exact_match",
                        metric=f"exact_match,{filter_name}",
                        filter=filter_name,
                        score=score,
                        passed=passed,
                    ),
                    metrics={f"exact_match,{filter_name}": score},
                    correct=passed,
                ),
                extraction_filter=filter_name,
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

    expected_eval_rows = [
        EvaluationTaskRow(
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
        ),
        EvaluationTaskRow(
            attempt_id=attempt_id,
            step=10,
            evaluation=eval_name,
            panel_name="heldout",
            panel_version="v2",
            task_id="task-agentic",
            data_source="swe_src",
            strata=TaskStrata(
                aai_category="agents", family="swe", source="swe_bench", topic="python", difficulty="hard", agentic=True
            ),
            task_digest="digest-agentic",
            score=0.5,
            outcome="graded",
            error_type=None,
            answers=[
                EvaluationAnswerRow(
                    ordinal=0,
                    native_uid="uid-agentic",
                    optimization_reward=0.5,
                    verifier_score=0.5,
                    raw_verifier_score=5.0,
                    score_min=0.0,
                    score_max=10.0,
                    verification_status="graded",
                    passed=True,
                    outcome="graded",
                    error_type=None,
                    error_treatment=None,
                    response_token_count=3,
                    rollout_id=None,
                )
            ],
        ),
        EvaluationTaskRow(
            attempt_id=attempt_id,
            step=10,
            evaluation=eval_name,
            panel_name="heldout",
            panel_version="v2",
            task_id="task-err",
            data_source="code_src",
            strata=TaskStrata(
                aai_category="coding", family="code", source="livecode", topic="algo", difficulty="medium", agentic=False
            ),
            task_digest="digest-err",
            score=None,
            outcome="infra_error",
            error_type="TimeoutError",
            answers=[
                EvaluationAnswerRow(
                    ordinal=0,
                    native_uid="uid-err",
                    optimization_reward=0.0,
                    verifier_score=None,
                    raw_verifier_score=None,
                    score_min=0.0,
                    score_max=1.0,
                    verification_status="infra_error",
                    passed=False,
                    outcome="infra_error",
                    error_type="TimeoutError",
                    error_treatment="zero_reward",
                    response_token_count=1,
                    rollout_id=None,
                )
            ],
        ),
    ]
    expected_answers = answer_table(eval_name, expected_eval_rows)

    # Write legacy variants on disk: "verified" + legacy_agentic=True on task-agentic, "error" on task-err.
    raw_eval_rows = [
        {**expected_eval_rows[0].model_dump(), "legacy_agentic": None},
        {
            **expected_eval_rows[1].model_dump(),
            "strata": {**expected_eval_rows[1].strata.model_dump(), "agentic": False},
            "outcome": "verified",
            "answers": [
                {
                    **expected_eval_rows[1].answers[0].model_dump(),
                    "verification_status": "verified",
                    "outcome": "verified",
                }
            ],
            "legacy_agentic": True,
        },
        {
            **expected_eval_rows[2].model_dump(),
            "outcome": "error",
            "answers": [
                {**expected_eval_rows[2].answers[0].model_dump(), "verification_status": "error", "outcome": "error"}
            ],
            "legacy_agentic": False,
        },
    ]

    with DataStore.open(str(run_records_dir), writer_id="rl-fixture") as store:
        register_run_tables(store)
        register_rollout_tables(store)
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

            eval_schema = arrow_schema(EvaluationTaskRow).append(pa.field("legacy_agentic", pa.bool_()))
            tx.drop_table(EVALUATIONS_TABLE)
            staged_evals = tx.create_table(
                "_raw_evals",
                metadata=TableMetadata(
                    primary_key=("attempt_id", "step", "evaluation", "task_id"), on_conflict=OnConflict.SUPERSEDE
                ),
                schema=eval_schema,
            )
            staged_evals.extend(raw_eval_rows)
            tx.rename_table("_raw_evals", EVALUATIONS_TABLE, on_conflict=TableNameConflict.REPLACE)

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
                            status="verified", reason=None, score=5.0, passed=True, score_min=0.0, score_max=10.0
                        ),
                        messages_json=json.dumps(
                            [{"role": "user", "content": "Fix bug"}, {"role": "assistant", "content": "Applied patch"}]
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
                            status="error", reason="timed out", score=None, passed=False, score_min=0.0, score_max=1.0
                        ),
                        messages_json=None,
                    ).model_dump(),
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
    assert not ({EVALUATIONS_TABLE, EVALUATION_TRACES_TABLE} & tables)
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
        expected_answers.to_pylist(), key=lambda r: r["task_id"]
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
    expected_scored = score_curated_record(record)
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
    assert ATTEMPTS_TABLE in ReadView(str(src_results)).table_names()
    actual_scored = score_curated_record(swapped_record)
    assert (actual_scored.metrics, actual_scored.coverage) == (expected_scored.metrics, expected_scored.coverage)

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
