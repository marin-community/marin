# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for Harbor's native FineStore evaluation output."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    RolloutAttempt,
    RolloutConversation,
    read_rollout_attempts,
    read_rollout_conversations,
    rollout_message_to_chat,
)
from finestore.store import DataStore, Transaction, TransactionTable
from harbor.archive import ProcessTrialArchive, TrialArchive, open_archive
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.models.trial.result import (
    AgentInfo,
    ExceptionInfo,
    TrialCompletion,
    TrialResult,
)
from harbor.models.verifier.result import VerifierResult
from harbor.trial.hooks import TrialEvent, TrialHookEvent
from harbor_config.models.job.config import ArchiveConfig, JobConfig
from rigging.filesystem.conditional_object import LocalConditionalObject
from rltypes.grading import GraderSource, GradeVerdict, Outcome


def _end_event(
    tmp_path: Path,
    *,
    reward: float | None,
    task_name: str = "prob-1",
    trial_id: str = "t0",
    trajectory: bool = True,
    exception_type: str | None = None,
    attempt: int | None = None,
) -> TrialHookEvent:
    trial_dir = tmp_path / f"trial-{trial_id}"
    if attempt is not None:
        trial_dir = trial_dir / "attempts" / f"{attempt:03d}"
    if trajectory:
        agent_dir = trial_dir / "agent"
        agent_dir.mkdir(parents=True)
        (agent_dir / "trajectory.json").write_text(
            json.dumps(
                {
                    "agent": {"name": "a", "version": "1.0"},
                    "steps": [
                        {
                            "step_id": 1,
                            "source": "agent",
                            "model_name": "m",
                            "message": "the answer",
                            "metrics": {"prompt_tokens": 5, "completion_tokens": 3},
                        }
                    ],
                }
            )
        )
    else:
        trial_dir.mkdir(parents=True)
    config = TrialConfig(
        agent=AgentConfig(name="pi"),
        task=TaskConfig(path=Path("/test/task")),
        trial_name=trial_id,
        job_id=uuid4(),
    )
    result = TrialResult(
        task_name=task_name,
        trial_name=trial_id,
        trial_uri=trial_dir.as_uri(),
        trial_relpath=trial_dir.relative_to(tmp_path).as_posix(),
        task_id=config.task.get_task_id(),
        task_checksum="abc123",
        config=config,
        agent_info=AgentInfo(name="a", version="1.0"),
        finished_at=datetime.now(),
        completion=TrialCompletion(trajectory_present=trajectory),
        verifier_result=(
            VerifierResult(rewards={"reward": reward}) if reward is not None else None
        ),
        exception_info=(
            ExceptionInfo(
                exception_type=exception_type,
                exception_message="trial failed",
                exception_traceback="",
                occurred_at=datetime.now(),
            )
            if exception_type
            else None
        ),
    )
    (trial_dir / "result.json").write_text(result.model_dump_json(indent=4))
    return TrialHookEvent(
        event=TrialEvent.END,
        trial_id=trial_id,
        task_name=task_name,
        config=config,
        result=result,
    )


def _open_archive(root: str, *, trials_dir: Path | None = None) -> ProcessTrialArchive:
    archive = open_archive(
        ArchiveConfig(root=root, dataset="mybench"), trials_dir=trials_dir
    )
    assert archive is not None
    return archive


def _attempts(root: str) -> list[RolloutAttempt]:
    view = ReadView(root)
    if ROLLOUT_ATTEMPTS_TABLE not in view.table_names():
        return []
    return list(read_rollout_attempts(view))


def _conversations(
    root: str, *, attempt_id: str = "mybench", rollout_id: str | None = None
) -> list[RolloutConversation]:
    view = ReadView(root)
    if ROLLOUT_CONVERSATIONS_TABLE not in view.table_names():
        return []
    return list(
        read_rollout_conversations(view, attempt_id=attempt_id, rollout_id=rollout_id)
    )


def _metrics_dict(attempt: RolloutAttempt) -> dict[str, float]:
    return {metric.name: metric.value for metric in attempt.metrics}


def test_finalize_archives_rollout_attempt_conversation_and_native_blobs(
    tmp_path: Path,
):
    root = str(tmp_path / "archive")
    archive = _open_archive(root)
    event = _end_event(tmp_path, reward=1.0)
    assert event.result is not None
    trial_dir = event.result.resolve_trial_path(None)
    (trial_dir / "result.json").write_text(
        json.dumps({"trial_name": "stale-resume-result"})
    )
    asyncio.run(archive.on_trial_end(event))
    asyncio.run(archive.finalize([event.result]))
    archive.seal()
    archive.close()

    (attempt,) = _attempts(root)
    assert attempt.phase == "eval"
    assert attempt.evaluation == "mybench"
    assert attempt.evaluation_step == -1
    assert attempt.attempt_id == "mybench"
    assert attempt.rollout_id == "t0"
    assert attempt.group_id == "mybench:prob-1"
    assert attempt.repetition_index == 0
    assert attempt.retry_index == 0
    assert attempt.task_id == "prob-1"
    assert attempt.native_uid == "t0"
    assert attempt.harness == "a"
    assert attempt.passed is True
    assert attempt.outcome.status is Outcome.GRADED
    assert attempt.outcome.reward == 1.0
    assert _metrics_dict(attempt) == {"reward": 1.0}
    assert attempt.usage is not None
    assert attempt.usage.prompt_tokens == 5
    assert attempt.usage.completion_tokens == 3
    (grade,) = attempt.grades
    assert grade.source is GraderSource.TASK_GRADING
    assert grade.status is Outcome.GRADED
    assert grade.score == 1.0
    assert grade.verdict is GradeVerdict.PASS
    assert grade.method == "harbor:verifier"
    assert grade.metric == "reward"

    (conversation,) = _conversations(root, rollout_id="t0")
    assert conversation.conversation_index == 0
    assert len(conversation.messages) == 1
    entry = conversation.messages[0]
    chat = rollout_message_to_chat(entry)
    assert chat.role == "assistant"
    assert chat.content == "the answer"
    assert entry.generation is not None
    assert entry.generation.model == "m"
    assert entry.generation.usage is not None
    assert entry.generation.usage.prompt_tokens == 5
    assert entry.generation.usage.completion_tokens == 3

    view = ReadView(root)
    native_result = view.read_blob("sources/harbor/t0/result.json")
    assert native_result is not None
    assert json.loads(native_result)["trial_name"] == "t0"


def test_finalize_archives_tool_observations_token_evidence_and_trial_artifacts(
    tmp_path: Path,
):
    root = str(tmp_path / "archive")
    archive = _open_archive(root, trials_dir=tmp_path)
    event = _end_event(tmp_path, reward=1.0)
    assert event.result is not None
    trial_dir = event.result.resolve_trial_path(tmp_path)
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "agent": {"name": "a", "version": "1.0"},
                "steps": [
                    {"step_id": 1, "source": "user", "message": "solve it"},
                    {
                        "step_id": 2,
                        "source": "agent",
                        "model_name": "m",
                        "message": "running shell",
                        "reasoning_content": "plan step",
                        "tool_calls": [
                            {
                                "tool_call_id": "call-1",
                                "function_name": "bash",
                                "arguments": {"cmd": "echo hi"},
                            }
                        ],
                        "observation": {
                            "results": [
                                {"source_call_id": "call-1", "content": "hi\n"}
                            ]
                        },
                        "metrics": {
                            "prompt_tokens": 12,
                            "completion_tokens": 4,
                            "cost_usd": 0.002,
                            "prompt_token_ids": [1, 2, 3],
                            "completion_token_ids": [4, 5],
                            "logprobs": [-0.1, -0.2],
                        },
                    },
                ],
            }
        )
    )
    verifier_dir = trial_dir / "verifier"
    verifier_dir.mkdir()
    (verifier_dir / "test-stdout.txt").write_text("all tests passed\n")
    (verifier_dir / "test-stderr.txt").write_text("minor warning\n")
    sotopia_summary = {"evaluated_agent_index": 0, "scores": [], "transcript": []}
    (trial_dir / "agent" / "sotopia-summary.json").write_text(
        json.dumps(sotopia_summary)
    )

    asyncio.run(archive.on_trial_end(event))
    asyncio.run(archive.finalize([event.result]))
    archive.seal()
    archive.close()

    view = ReadView(root)
    (attempt,) = _attempts(root)
    artifacts = {artifact.path: artifact for artifact in attempt.artifacts}
    assert set(artifacts) == {
        "verifier/test-stdout.txt",
        "verifier/test-stderr.txt",
        "agent/sotopia-summary.json",
    }
    assert (
        view.resolve(artifacts["verifier/test-stdout.txt"].uri)
        == b"all tests passed\n"
    )
    assert (
        view.resolve(artifacts["verifier/test-stderr.txt"].uri)
        == b"minor warning\n"
    )
    assert (
        json.loads(view.resolve(artifacts["agent/sotopia-summary.json"].uri))
        == sotopia_summary
    )
    assert artifacts["verifier/test-stdout.txt"].size_bytes == len(
        b"all tests passed\n"
    )

    (conversation,) = _conversations(root, rollout_id="t0")
    assert len(conversation.messages) == 3
    user_msg = rollout_message_to_chat(conversation.messages[0])
    assert (user_msg.role, user_msg.content) == ("user", "solve it")
    assert conversation.messages[0].generation is None

    assistant_entry = conversation.messages[1]
    assistant_msg = rollout_message_to_chat(assistant_entry)
    assert assistant_msg.role == "assistant"
    assert assistant_msg.content == "running shell"
    assert assistant_msg.reasoning_content == "plan step"
    assert assistant_msg.tool_calls is not None
    assert len(assistant_msg.tool_calls) == 1
    assert assistant_msg.tool_calls[0].id == "call-1"
    assert assistant_msg.tool_calls[0].name == "bash"
    assert assistant_msg.tool_calls[0].arguments == {"cmd": "echo hi"}
    assert assistant_entry.generation is not None
    assert assistant_entry.generation.prompt_token_ids == [1, 2, 3]
    assert assistant_entry.generation.response_token_ids == [4, 5]
    assert assistant_entry.generation.logprobs == [-0.1, -0.2]
    assert assistant_entry.generation.model == "m"
    assert assistant_entry.generation.cost_usd == pytest.approx(0.002)
    assert assistant_entry.generation.usage is not None
    assert assistant_entry.generation.usage.prompt_tokens == 12
    assert assistant_entry.generation.usage.completion_tokens == 4

    tool_msg = rollout_message_to_chat(conversation.messages[2])
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == "call-1"
    assert tool_msg.content == "hi\n"
    assert conversation.messages[2].generation is None


def test_failed_trial_below_threshold_is_incorrect_without_trajectory(tmp_path: Path):
    root = str(tmp_path / "archive")
    archive = _open_archive(root)
    event = _end_event(tmp_path, reward=0.0, trajectory=False)
    asyncio.run(archive.on_trial_end(event))
    asyncio.run(archive.finalize([event.result]))
    archive.seal()
    archive.close()

    (attempt,) = _attempts(root)
    assert attempt.passed is False
    assert attempt.outcome.status is Outcome.GRADED
    assert attempt.outcome.reward == 0.0
    assert _metrics_dict(attempt) == {"reward": 0.0}
    assert _conversations(root, rollout_id="t0") == []


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_archive_preserves_surrogate_trace_and_verifier_reward(tmp_path: Path, reward):
    root = str(tmp_path / "archive")
    archive = _open_archive(root)
    event = _end_event(
        tmp_path, reward=reward, exception_type="MalformedModelResponseError"
    )
    path = event.result.resolve_trial_path(None) / "agent" / "trajectory.json"
    trajectory = json.loads(path.read_bytes())
    trajectory["steps"][0]["message"] = "Analysis: \ud83c café 🦖"
    trajectory["steps"][0]["reasoning_content"] = "\ud842"
    raw = json.dumps(trajectory).encode()
    path.write_bytes(raw)

    asyncio.run(archive.on_trial_end(event))
    asyncio.run(archive.finalize([event.result]))
    archive.seal()
    archive.close()

    view = ReadView(root)
    assert view.is_sealed()
    (attempt,) = _attempts(root)
    assert attempt.passed is (reward == 1.0)
    assert _metrics_dict(attempt)["reward"] == reward
    assert view.read_blob("t0/trajectory.json") == raw
    (conversation,) = _conversations(root, rollout_id="t0")
    chat = rollout_message_to_chat(conversation.messages[0])
    assert chat.content == "Analysis: \ufffd café 🦖"
    assert chat.reasoning_content == "\ufffd"


def test_archive_resolves_trajectory_from_relocated_trial_root(tmp_path: Path):
    root = str(tmp_path / "archive")
    archive = _open_archive(root, trials_dir=tmp_path)
    event = _end_event(tmp_path, reward=1.0)
    assert event.result is not None
    event.result = event.result.model_copy(
        update={
            "trial_uri": (tmp_path / "missing-original" / "trial-t0").as_uri(),
            "trial_relpath": "trial-t0",
        }
    )

    asyncio.run(archive.on_trial_end(event))
    asyncio.run(archive.finalize([event.result]))
    archive.seal()
    archive.close()

    assert len(_conversations(root, rollout_id="t0")) == 1


def test_finalize_archives_only_the_surviving_ungraded_attempt(tmp_path: Path):
    root = str(tmp_path / "archive")
    archive = _open_archive(root)
    abandoned = _end_event(
        tmp_path,
        reward=None,
        trial_id="abandoned",
        trajectory=False,
        exception_type="TrialTimeoutError",
    )
    survivor = _end_event(
        tmp_path,
        reward=None,
        trial_id="survivor",
        trajectory=False,
        exception_type="VerificationNotCompletedError",
    )

    asyncio.run(archive.on_trial_end(abandoned))
    assert survivor.result is not None
    asyncio.run(archive.finalize([survivor.result]))
    archive.seal()
    archive.close()

    (attempt,) = _attempts(root)
    assert attempt.rollout_id == "survivor"
    assert attempt.outcome.status is Outcome.INFRA_ERROR
    assert attempt.grades[0].score is None
    assert attempt.grades[0].verdict is GradeVerdict.NOT_REPORTED
    assert attempt.passed is None
    assert attempt.failure is not None
    assert attempt.failure.exception_type == "VerificationNotCompletedError"
    view = ReadView(root)
    assert view.read_blob("sources/harbor/abandoned/result.json") is None
    assert (
        view.read_blob(
            f"sources/harbor/abandoned/attempts/{abandoned.result.id}/result.json"
        )
        is not None
    )
    assert view.read_blob("sources/harbor/survivor/result.json") is not None


@pytest.mark.parametrize(
    "final_reward,final_error", [(1.0, None), (None, "TrialTimeoutError")]
)
def test_retry_preserves_native_attempts_and_normalizes_only_selected_result(
    tmp_path: Path, final_reward: float | None, final_error: str | None
):
    root = str(tmp_path / "archive")
    archive = _open_archive(root, trials_dir=tmp_path)
    abandoned = _end_event(
        tmp_path,
        reward=0.0,
        exception_type="NonZeroAgentExitCodeError",
        attempt=0,
    )
    selected = _end_event(
        tmp_path, reward=final_reward, exception_type=final_error, attempt=1
    )
    expected_sources = {}
    for event, count in ((abandoned, 35), (selected, 3)):
        result = event.result
        assert result is not None
        result.agent_result = AgentContext(metadata={"native_attempt": str(result.id)})
        result.secondary_exception_info = [
            ExceptionInfo(
                exception_type="CleanupError",
                exception_message="native cleanup evidence",
                exception_traceback="cleanup traceback",
                occurred_at=datetime.now(),
            )
        ]
        if result.verifier_result is not None:
            result.verifier_result.stdout = "native verifier output"
        path = result.resolve_trial_path(tmp_path) / "agent" / "trajectory.json"
        trajectory = json.loads(path.read_bytes())
        trajectory["steps"] = [
            {
                "step_id": step_id,
                "source": "agent",
                "model_name": "m",
                "message": f"{result.id}: step {step_id}",
            }
            for step_id in range(1, count + 1)
        ]
        raw = json.dumps(trajectory).encode()
        path.write_bytes(raw)
        expected_sources[result.id] = (result.model_dump_json(indent=4).encode(), raw)
        asyncio.run(archive.on_trial_end(event))

    assert selected.result is not None
    # Late filesystem writes and the queue's slimmed return value must not replace
    # the full native snapshot captured by END.
    path = selected.result.resolve_trial_path(tmp_path) / "agent" / "trajectory.json"
    path.write_text("{}")
    asyncio.run(archive.finalize([selected.result.slimmed()]))
    archive.seal()
    archive.close()

    view = ReadView(root)
    assert view.is_sealed()
    (attempt,) = _attempts(root)
    assert (attempt.task_id, attempt.rollout_id) == ("prob-1", "t0")
    assert attempt.grades[0].score == final_reward
    assert attempt.passed is (True if final_reward is not None else None)
    assert _metrics_dict(attempt) == (
        {"reward": final_reward} if final_reward is not None else {}
    )
    if final_error is not None:
        assert attempt.grades[0].detail_json is not None
        assert (
            json.loads(attempt.grades[0].detail_json)["error"]["message"]
            == "trial failed"
        )
    (conversation,) = _conversations(root, rollout_id="t0")
    assert [
        (conversation.rollout_id, index + 1, rollout_message_to_chat(entry).content)
        for index, entry in enumerate(conversation.messages)
    ] == [
        ("t0", step_id, f"{selected.result.id}: step {step_id}")
        for step_id in range(1, 4)
    ]
    for attempt_id, (native, raw) in expected_sources.items():
        prefix = f"sources/harbor/t0/attempts/{attempt_id}"
        assert view.read_blob(f"{prefix}/result.json") == native
        assert view.read_blob(f"{prefix}/trajectory.json") == raw
    final_native, final_trajectory = expected_sources[selected.result.id]
    assert view.read_blob("sources/harbor/t0/result.json") == final_native
    assert view.read_blob("t0/trajectory.json") == final_trajectory


@pytest.mark.parametrize("reopened", [False, True])
def test_finalize_restores_full_native_resumed_result_before_normalizing(
    tmp_path: Path, reopened: bool
):
    root = str(tmp_path / "archive")
    event = _end_event(
        tmp_path, reward=0.0, exception_type="NonZeroAgentExitCodeError", attempt=1
    )
    result = event.result
    assert result is not None
    result.agent_result = AgentContext(metadata={"native_payload": "resumed"})
    native = result.model_dump_json(indent=4).encode()
    raw = (
        result.resolve_trial_path(tmp_path) / "agent" / "trajectory.json"
    ).read_bytes()
    (result.resolve_trial_path(tmp_path) / "result.json").write_bytes(native)
    if reopened:
        archive = _open_archive(root, trials_dir=tmp_path)
        asyncio.run(archive.on_trial_end(event))
        asyncio.run(archive.finalize([result]))
        archive.seal()
        archive.close()
        (result.resolve_trial_path(tmp_path) / "result.json").unlink()
        (result.resolve_trial_path(tmp_path) / "agent" / "trajectory.json").unlink()
    archive = _open_archive(root, trials_dir=tmp_path)

    asyncio.run(archive.finalize([result.slimmed()]))
    archive.seal()
    archive.close()

    view = ReadView(root)
    assert view.read_blob("sources/harbor/t0/result.json") == native
    assert (
        view.read_blob(f"sources/harbor/t0/attempts/{result.id}/result.json") == native
    )
    assert (
        view.read_blob(f"sources/harbor/t0/attempts/{result.id}/trajectory.json") == raw
    )
    assert view.read_blob("t0/trajectory.json") == raw
    (conversation,) = _conversations(root, rollout_id="t0")
    assert len(conversation.messages) == 1
    (attempt,) = _attempts(root)
    assert attempt.grades[0].detail_json is not None
    assert (
        json.loads(attempt.grades[0].detail_json)["error"]["message"] == "trial failed"
    )


@pytest.mark.parametrize("replacement_trial", ["t0", "replacement"])
def test_reopened_archive_rebuilds_selected_rows_and_preserves_native_attempts(
    tmp_path: Path, replacement_trial: str
):
    root = str(tmp_path / "archive")
    original = _end_event(tmp_path, reward=0.0, attempt=0)
    removed = _end_event(
        tmp_path, reward=0.0, task_name="old-doc", trial_id="removed", attempt=0
    )
    assert original.result is not None
    assert removed.result is not None
    path = original.result.resolve_trial_path(None) / "agent" / "trajectory.json"
    trajectory = json.loads(path.read_bytes())
    trajectory["steps"] = [
        {"step_id": index, "source": "agent", "message": f"old step {index}"}
        for index in range(1, 36)
    ]
    original_trace = json.dumps(trajectory).encode()
    path.write_bytes(original_trace)
    original_native = original.result.model_dump_json(indent=4).encode()
    archive = _open_archive(root, trials_dir=tmp_path)
    for event in (original, removed):
        asyncio.run(archive.on_trial_end(event))
    asyncio.run(archive.finalize([original.result, removed.result]))
    archive.seal()
    archive.close()
    # Seed legacy derived tables to verify reopening drops them too.
    with DataStore.open(root, writer_id="legacy-tables") as store:
        for table_name in ("samples", "steps", "rollouts_v1"):
            store.table(table_name, primary_key=("k",)).append({"k": "stale"})
        store.seal()

    replacement = _end_event(
        tmp_path, reward=1.0, trial_id=replacement_trial, attempt=1
    )
    assert replacement.result is not None
    archive = _open_archive(root, trials_dir=tmp_path)
    reopened = ReadView(root)
    assert not reopened.is_sealed()
    assert _attempts(root) == []
    assert _conversations(root) == []
    for table_name in ("samples", "steps", "rollouts_v1"):
        assert reopened.scan(table_name) is None
    asyncio.run(archive.on_trial_end(replacement))
    asyncio.run(archive.finalize([replacement.result.slimmed()]))
    archive.seal()
    archive.close()

    view = ReadView(root)
    assert view.is_sealed()
    (attempt,) = _attempts(root)
    assert (attempt.task_id, attempt.rollout_id) == ("prob-1", replacement_trial)
    assert _metrics_dict(attempt) == {"reward": 1.0}
    (conversation,) = _conversations(root)
    assert [
        (conversation.rollout_id, index + 1, rollout_message_to_chat(entry).content)
        for index, entry in enumerate(conversation.messages)
    ] == [(replacement_trial, 1, "the answer")]
    for table_name in ("samples", "steps", "rollouts_v1"):
        assert view.scan(table_name) is None
    prefix = f"sources/harbor/t0/attempts/{original.result.id}"
    assert view.read_blob(f"{prefix}/result.json") == original_native
    assert view.read_blob(f"{prefix}/trajectory.json") == original_trace
    assert (
        view.read_blob(
            f"sources/harbor/removed/attempts/{removed.result.id}/result.json"
        )
        == removed.result.model_dump_json(indent=4).encode()
    )


@pytest.mark.parametrize("changed", [False, True])
def test_repeated_end_preserves_immutable_attempt_and_reports_changed_content(
    tmp_path: Path, changed: bool
):
    root = str(tmp_path / "archive")
    archive = _open_archive(root)
    event = _end_event(tmp_path, reward=1.0)
    result = event.result
    assert result is not None
    native = result.model_dump_json(indent=4).encode()
    asyncio.run(archive.on_trial_end(event))
    if changed:
        result.verifier_result = VerifierResult(rewards={"reward": 0.0})
    asyncio.run(archive.on_trial_end(event))

    if changed:
        with pytest.raises(ExceptionGroup) as exc_info:
            asyncio.run(archive.finalize([result]))
        assert any(
            "immutable attempt" in str(error) for error in exc_info.value.exceptions
        )
    else:
        asyncio.run(archive.finalize([result]))
        archive.seal()
    archive.close()

    view = ReadView(root)
    assert view.is_sealed() is not changed
    assert (
        view.read_blob(f"sources/harbor/t0/attempts/{result.id}/result.json") == native
    )
    (attempt,) = _attempts(root)
    assert _metrics_dict(attempt) == {"reward": 1.0}


@pytest.mark.parametrize("failure", ["missing", "different_id"])
def test_finalize_rejects_missing_or_mismatched_resumed_attempt(
    tmp_path: Path, failure: str
):
    root = str(tmp_path / "archive")
    event = _end_event(tmp_path, reward=1.0)
    result = event.result
    assert result is not None
    path = result.resolve_trial_path(None) / "result.json"
    if failure == "missing":
        path.unlink()
    else:
        path.write_text(result.model_copy(update={"id": uuid4()}).model_dump_json())
    archive = _open_archive(root)

    with pytest.raises(ValueError, match="attempt"):
        asyncio.run(archive.finalize([result.slimmed()]))
    archive.close()

    assert _attempts(root) == []
    assert not ReadView(root).is_sealed()


def test_finalize_preserves_harbor_job_files(tmp_path: Path):
    root = str(tmp_path / "archive")
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    for name in ("config.json", "lock.json", "result.json"):
        (job_dir / name).write_text(json.dumps({"source": name}))
    archive = _open_archive(root, trials_dir=job_dir)
    event = _end_event(job_dir, reward=1.0, trajectory=False)
    assert event.result is not None

    asyncio.run(archive.finalize([event.result]))
    archive.seal()
    archive.close()

    view = ReadView(root)
    for name in ("config.json", "lock.json", "result.json"):
        source = view.read_blob(f"sources/harbor/job/{name}")
        assert source is not None
        assert json.loads(source) == {"source": name}


def test_non_end_event_does_not_archive_attempt(tmp_path: Path):
    root = str(tmp_path / "archive")
    archive = _open_archive(root)
    event = _end_event(tmp_path, reward=1.0)
    event = event.model_copy(update={"event": TrialEvent.START})
    asyncio.run(archive.on_trial_end(event))
    archive.seal()
    archive.close()

    assert event.result is not None
    assert (
        ReadView(root).read_blob(
            f"sources/harbor/t0/attempts/{event.result.id}/result.json"
        )
        is None
    )


@pytest.mark.parametrize(
    "target,method",
    [
        (TransactionTable, "add"),
        (Transaction, "write_object"),
    ],
)
def test_archive_failure_is_reported_during_finalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: type,
    method: str,
):
    archive = TrialArchive(
        DataStore.open(str(tmp_path / "archive"), writer_id="failure-test"),
        "mybench",
        None,
        root=str(tmp_path / "archive"),
    )
    event = _end_event(tmp_path, reward=1.0, trajectory=False)
    assert event.result is not None

    def fail_archive_write(*_args, **_kwargs):
        raise OSError("archive unavailable")

    monkeypatch.setattr(target, method, fail_archive_write)
    asyncio.run(archive.on_trial_end(event))

    with pytest.raises(
        ExceptionGroup, match="FineStore evaluation archive writes failed"
    ) as exc_info:
        asyncio.run(archive.finalize([event.result]))
    assert any(isinstance(error, OSError) for error in exc_info.value.exceptions)

    archive.close()


def test_invalid_trajectory_is_reported_during_finalization(tmp_path: Path):
    archive = _open_archive(str(tmp_path / "archive"))
    event = _end_event(tmp_path, reward=1.0)
    assert event.result is not None
    trial_dir = event.result.resolve_trial_path(None)
    (trial_dir / "agent" / "trajectory.json").write_text("{}")

    asyncio.run(archive.on_trial_end(event))

    with pytest.raises(
        ExceptionGroup, match="FineStore evaluation archive writes failed"
    ):
        asyncio.run(archive.finalize([event.result]))

    archive.close()


def test_archive_config_survives_job_config_round_trip():
    config = JobConfig(
        agents=[AgentConfig(name="pi")],
        tasks=[],
        archive=ArchiveConfig(
            root="s3://eval-archives/run-1",
            dataset="mybench",
            writer_id="worker-1",
        ),
    )

    restored = JobConfig.model_validate_json(config.model_dump_json())

    assert restored.archive == config.archive


@pytest.mark.parametrize("metadata", [None, {"trajectory_present": True}])
def test_resume_repairs_interrupted_native_pair_from_final_trial_files(
    tmp_path, metadata
):
    root = str(tmp_path / "archive")
    event = _end_event(tmp_path, reward=1.0)
    result = event.result
    assert result is not None
    native = result.model_dump_json(indent=4).encode()
    trajectory = (
        result.resolve_trial_path(None) / "agent" / "trajectory.json"
    ).read_bytes()
    prefix = f"sources/harbor/{result.trial_name}/attempts/{result.id}"
    # Reproduce preemption after the old writer's first durable result write.
    with DataStore.open(root, writer_id="interrupted") as store:
        with store.unbounded_transaction() as transaction:
            transaction.write_object(
                f"{prefix}/result.json",
                native,
                metadata={**(metadata or {}), "content_type": "application/json"},
            )
    archive = _open_archive(root, trials_dir=tmp_path)
    asyncio.run(archive.finalize([result.slimmed()]))
    archive.seal()
    archive.close()
    reader = ReadView(root)
    assert reader.is_sealed()
    assert reader.read_blob(f"{prefix}/trajectory.json") == trajectory
    assert (
        reader.blob_metadata(f"{prefix}/result.json")["trajectory_present"] is True
    )
    (attempt,) = _attempts(root)
    assert attempt.grades[0].score == 1.0
    (conversation,) = _conversations(root, rollout_id="t0")
    assert rollout_message_to_chat(conversation.messages[0]).content == "the answer"


def test_failed_attempt_commit_is_retried_on_the_next_end_event(tmp_path, monkeypatch):
    root = str(tmp_path / "archive")
    event = _end_event(tmp_path, reward=1.0)
    assert event.result is not None
    # In-process retries must not confuse a failed commit with an archived END.
    archive = TrialArchive(
        DataStore.open(root, writer_id="interrupted"),
        "mybench",
        tmp_path,
        root=root,
    )

    def fail_commit(self, data, *, expected_version):
        raise OSError("interrupted HEAD publication")

    with monkeypatch.context() as failure:
        failure.setattr(LocalConditionalObject, "write", fail_commit)
        asyncio.run(archive.on_trial_end(event))
    prefix = f"sources/harbor/t0/attempts/{event.result.id}"
    assert (
        ReadView(root).read_blobs(
            [f"{prefix}/result.json", f"{prefix}/trajectory.json"]
        )
        == {}
    )
    asyncio.run(archive.on_trial_end(event))
    reader = ReadView(root)
    assert (
        reader.read_blob(f"{prefix}/result.json")
        == event.result.model_dump_json(indent=4).encode()
    )
    assert reader.read_blob(f"{prefix}/trajectory.json") is not None
    archive.close()
    assert not ReadView(root).is_sealed()


@pytest.mark.parametrize(
    "missing", ["trajectory", "completion", "finished_at", "generation_settings"]
)
def test_resume_incomplete_attempt_without_required_native_evidence_stays_unsealed(
    tmp_path, missing
):
    root = str(tmp_path / "archive")
    event = _end_event(tmp_path, reward=1.0)
    result = event.result
    assert result is not None
    native = result
    trial_dir = result.resolve_trial_path(None)
    if missing == "trajectory":
        (trial_dir / "agent" / "trajectory.json").unlink()
    elif missing == "generation_settings":
        native = result.model_copy(deep=True)
        native.config.agent.kwargs["temperature"] = 0.8
    else:
        native = result.model_copy(update={missing: None})
    (trial_dir / "result.json").write_text(native.model_dump_json())
    with DataStore.open(root, writer_id="interrupted") as store:
        with store.unbounded_transaction() as transaction:
            transaction.write_object(
                f"sources/harbor/t0/attempts/{result.id}/result.json",
                result.model_dump_json().encode(),
                metadata={"content_type": "application/json"},
            )
    archive = _open_archive(root, trials_dir=tmp_path)
    with pytest.raises((ValueError, ExceptionGroup)):
        asyncio.run(archive.finalize([result.slimmed()]))
    archive.close()
    reader = ReadView(root)
    assert not reader.is_sealed()
    assert _attempts(root) == []
    assert _conversations(root) == []


@pytest.mark.parametrize(
    "exception_type,trajectory",
    [
        ("RuntimeError", True),
        ("TrialTimeoutError", False),
        ("AgentTimeoutError", True),
        ("SandboxBuildFailedError", False),
    ],
)
def test_incomplete_attempt_evidence_does_not_prevent_successful_retry_sealing(
    tmp_path, exception_type, trajectory
):
    root = str(tmp_path / "archive")
    abandoned = _end_event(
        tmp_path,
        reward=0.0,
        exception_type=exception_type,
        trajectory=trajectory,
        attempt=0,
    )
    assert abandoned.result is not None
    abandoned.result.completion = None
    if trajectory:
        (
            abandoned.result.resolve_trial_path(tmp_path) / "agent" / "trajectory.json"
        ).write_bytes(b'{"partial":')
    native = abandoned.result.model_dump_json(indent=4).encode()
    (abandoned.result.resolve_trial_path(tmp_path) / "result.json").write_bytes(native)
    selected = _end_event(tmp_path, reward=1.0, attempt=1)
    assert selected.result is not None
    archive = _open_archive(root, trials_dir=tmp_path)
    asyncio.run(archive.on_trial_end(abandoned))
    asyncio.run(archive.on_trial_end(selected))
    asyncio.run(archive.finalize([selected.result.slimmed()]))
    archive.seal()
    archive.close()

    reader = ReadView(root)
    assert reader.is_sealed()
    prefix = f"sources/harbor/t0/attempts/{abandoned.result.id}"
    assert reader.read_blob(f"{prefix}/result.json") == native
    assert reader.blob_metadata(f"{prefix}/result.json")["trajectory_present"] is None
    raw = reader.read_blob(f"{prefix}/trajectory.json")
    assert raw == (b'{"partial":' if trajectory else None)
    (attempt,) = _attempts(root)
    assert attempt.grades[0].score == 1.0
    assert (
        reader.read_blob("sources/harbor/t0/result.json")
        == selected.result.model_dump_json(indent=4).encode()
    )


def test_missing_declared_terminal_trajectory_still_prevents_retry_archive_sealing(
    tmp_path,
):
    root = str(tmp_path / "archive")
    corrupt = _end_event(tmp_path, reward=0.0, attempt=0)
    assert corrupt.result is not None
    (corrupt.result.resolve_trial_path(tmp_path) / "agent" / "trajectory.json").unlink()
    selected = _end_event(tmp_path, reward=1.0, attempt=1)
    assert selected.result is not None
    archive = _open_archive(root, trials_dir=tmp_path)
    asyncio.run(archive.on_trial_end(corrupt))
    asyncio.run(archive.on_trial_end(selected))
    with pytest.raises(ExceptionGroup, match="archive writes failed"):
        asyncio.run(archive.finalize([selected.result]))
    archive.close()

    assert not ReadView(root).is_sealed()


def test_incomplete_scored_end_result_remains_evidence_without_normalized_attempt(
    tmp_path,
):
    root = str(tmp_path / "archive")
    event = _end_event(tmp_path, reward=1.0)
    assert event.result is not None
    event.result.completion = None
    archive = _open_archive(root, trials_dir=tmp_path)
    asyncio.run(archive.on_trial_end(event))
    with pytest.raises(ExceptionGroup, match="archive writes failed"):
        asyncio.run(archive.finalize([event.result.slimmed()]))
    archive.close()

    reader = ReadView(root)
    assert not reader.is_sealed()
    assert _attempts(root) == []
    prefix = f"sources/harbor/t0/attempts/{event.result.id}"
    native = reader.read_blob(f"{prefix}/result.json")
    assert native is not None
    assert TrialResult.model_validate_json(native).completion is None
    assert reader.blob_metadata(f"{prefix}/result.json")["trajectory_present"] is None
