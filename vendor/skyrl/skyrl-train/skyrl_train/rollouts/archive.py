"""Project native rollout evidence into the FineStore exchange format."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic_core import to_json

from finestore.layout import BlobTables, build_uri
from finestore.rl.rollouts import (
    CapturedStream,
    GradeFailure,
    GradeStatus,
    GradeVerdict,
    GraderProcess,
    RolloutArtifact,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutGroupGrader,
    RolloutLog,
    RolloutMessage,
    RolloutRecord,
    RolloutTaskSource,
    RolloutTurn,
)
from rigging.redaction import redact_string, redact_value
from rigging.task_errors import ErrorIdentity
from rolloutengine.models import ConversationRecord
from skyrl_gym.task_records import StepReward
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult
from taskcompendium.runtime.grading import DIAGNOSTIC_OUTPUT_BYTES

from skyrl_train.json_serialization import to_jsonable
from skyrl_train.rollouts.training_record import TrainingRollout
from skyrl_train.task_inputs import TaskInput
from skyrl_train.trajectory_runners.types import BatchMetadata, TrajectoryID

_STREAM_FIELDS = frozenset(("stdout", "stderr", "stdout_truncated", "stderr_truncated"))
_PROCESS_FIELDS = _STREAM_FIELDS | {"exit_code", "exit_reason"}
_GRADE_FIELDS = _PROCESS_FIELDS | {GRADING_DURATION_SECONDS, GRADING_FAILURE}
_VERDICTS = {True: GradeVerdict.PASS, False: GradeVerdict.FAIL, None: GradeVerdict.NOT_REPORTED}


@dataclass(frozen=True)
class CompletedRollout:
    rollout: TrainingRollout
    task: TaskInput
    trajectory_id: TrajectoryID
    retry_index: int
    finished_at_ms: int
    group_grade: GradeResult | None = None


@dataclass
class RolloutArchive:
    export_path: str
    attempt_id: str
    run_id: str | None
    log: RolloutLog = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.log = RolloutLog(self.export_path)

    def close(self) -> None:
        self.log.close()

    def write_group(
        self,
        completed: tuple[CompletedRollout, ...],
        metadata: BatchMetadata,
        sampling: Mapping[str, object],
        group_id: str | None,
    ) -> None:
        records = []
        blobs = {}
        for finished in completed:
            rollout = finished.rollout
            assert rollout.rollout_id is not None
            artifacts = []
            for path, content in rollout.outputs.items():
                name = f"rollout-artifacts/{self.attempt_id}/{rollout.rollout_id}/{path.lstrip('/')}"
                blobs[name] = content
                artifacts.append(
                    RolloutArtifact(path=path, uri=build_uri(BlobTables.DESCRIPTORS, name), size_bytes=len(content))
                )
            task = finished.task
            source = task.spec.task.source
            evaluation = task.metadata.evaluation_identity
            group_grader = task.group_grader
            records.append(
                RolloutRecord(
                    attempt_id=self.attempt_id,
                    rollout_id=rollout.rollout_id,
                    run_id=self.run_id,
                    phase=metadata.training_phase,
                    evaluation=metadata.evaluation,
                    policy_step=metadata.global_step,
                    group_id=group_id or finished.trajectory_id.instance_id,
                    repetition_index=finished.trajectory_id.repetition_id,
                    retry_index=finished.retry_index,
                    finished_at_ms=finished.finished_at_ms,
                    task_id=rollout.task_id,
                    native_uid=task.metadata.uid,
                    harness=task.spec.harness,
                    data_source=task.metadata.data_source,
                    task_digest=None if evaluation is None else evaluation.task_digest,
                    task_source=RolloutTaskSource(
                        dataset=source.dataset,
                        revision=source.revision,
                        row=source.row,
                        importer_revision=source.importer_revision,
                    ),
                    task_config_json=_json(task.spec.model_dump(mode="json")),
                    sampling_json=_json(sampling),
                    stop_reason=rollout.stop_reason,
                    conversations=[_conversation(item) for item in rollout.conversations],
                    task_grade=_grade(rollout.task_grade),
                    harness_grade=_grade(rollout.grade if rollout.grade is not rollout.task_grade else None),
                    group_grader=None
                    if group_grader is None
                    else RolloutGroupGrader(
                        name=group_grader.name, parameters_json=_json(json.loads(group_grader.parameters_json))
                    ),
                    group_grade=_grade(finished.group_grade),
                    failure=_failure(rollout.failure),
                    artifacts=artifacts,
                    metrics={
                        key: value
                        for key, value in rollout.metrics.items()
                        if isinstance(value, (float, int)) and math.isfinite(value)
                    },
                )
            )
        self.log.write(records, blobs)


def _json(value: object) -> str:
    return to_json(redact_value(to_jsonable(value)), inf_nan_mode="null").decode()


def _stream(value: object, truncated: object) -> CapturedStream | None:
    if not isinstance(value, str):
        return None
    data = redact_string(value).encode("utf-8", errors="replace")
    return CapturedStream(
        text=data[:DIAGNOSTIC_OUTPUT_BYTES].decode("utf-8", errors="ignore"),
        truncated=bool(truncated) or len(data) > DIAGNOSTIC_OUTPUT_BYTES,
    )


def _process(diagnostics: Mapping[str, object]) -> GraderProcess | None:
    if not _PROCESS_FIELDS.intersection(diagnostics):
        return None
    reason = diagnostics.get("exit_reason")
    code = diagnostics.get("exit_code")
    return GraderProcess(
        exit_reason=reason if reason in ("exited", "timed_out") else None,
        exit_code=code if isinstance(code, int) else None,
        stdout=_stream(diagnostics.get("stdout"), diagnostics.get("stdout_truncated")),
        stderr=_stream(diagnostics.get("stderr"), diagnostics.get("stderr_truncated")),
    )


def _grade(grade: GradeResult | None) -> RolloutGrade | None:
    if grade is None:
        return None
    diagnostics = grade.diagnostics
    failure = grade.failure or diagnostics.get(GRADING_FAILURE)
    extra = {key: value for key, value in diagnostics.items() if key not in _GRADE_FIELDS}
    return RolloutGrade(
        status=GradeStatus(grade.status.value),
        scores=[] if grade.reward is None else [grade.reward],
        verdict=_VERDICTS[grade.passed],
        failure=GradeFailure(failure) if isinstance(failure, str) and failure in GradeFailure else None,
        message=None if grade.error is None else redact_string(grade.error),
        detail_json=None if grade.detail is None else _json(grade.detail),
        diagnostics_json=_json(extra) if extra else None,
        duration_seconds=diagnostics.get(GRADING_DURATION_SECONDS),
        process=_process(diagnostics),
    )


def _failure(failure: ErrorIdentity | None) -> RolloutFailure | None:
    if failure is None:
        return None
    return RolloutFailure(
        exception_type=failure.exception_type,
        category=failure.category,
        cause_type=failure.cause_type,
        operation=failure.operation,
        provider_status_code=failure.provider_status_code,
        retry_disposition=failure.retry_disposition,
        diagnostics_json=_json(failure.diagnostics) if failure.diagnostics else None,
    )


def _message(message: Mapping[str, object]) -> RolloutMessage:
    role = message["role"]
    assert isinstance(role, str)
    payload = {key: value for key, value in message.items() if key != "role"}
    content = payload.get("content")
    text = None
    if isinstance(content, str):
        text = redact_string(content)
        del payload["content"]
    return RolloutMessage(role=role, text=text, payload_json=_json(payload) if payload else None)


def _conversation(item: ConversationRecord) -> RolloutConversation:
    initial_messages = item.steps[0].messages[:-1] if item.steps else item.messages
    tokens: list[int] = []
    turns = []
    prompt_start = 0
    for step in item.steps:
        turn = step.turn
        previous = tokens[prompt_start:]
        prompt = turn.prompt_token_ids
        if list(prompt[: len(previous)]) != previous:
            prompt_start = len(tokens)
            previous = []
        tokens.extend(prompt[len(previous) :])
        response_start = len(tokens)
        tokens.extend(turn.response_token_ids)
        response = _message(turn.message)
        reward = step.transition.data
        turns.append(
            RolloutTurn(
                prompt_start=prompt_start,
                response_start=response_start,
                response_end=len(tokens),
                request_options_json=None if step.request_options == item.initial_options else _json(step.request_options),
                response=response,
                raw_text=None if turn.text == turn.message.get("content") else redact_string(turn.text),
                logprobs=None if turn.logprobs is None else list(turn.logprobs),
                stop_reason=turn.stop_reason,
                observations=[_message(message) for message in step.transition.observations],
                grade=_grade(reward.grade) if isinstance(reward, StepReward) else None,
                task_grade=_grade(reward.task_grade) if isinstance(reward, StepReward) else None,
            )
        )
    return RolloutConversation(
        initial_messages=[_message(message) for message in initial_messages],
        initial_request_options_json=_json(item.initial_options),
        token_ids=tokens,
        turns=turns,
        unanswered_prompt_token_ids=None
        if item.unanswered_prompt_token_ids is None
        else list(item.unanswered_prompt_token_ids),
    )
