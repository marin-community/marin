"""TaskCompendium execution and projection into SkyRL training batches."""

import asyncio
import math
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any
from uuid import uuid4

from jinja2 import TemplateError
from finestore.rl.task_health import AttemptReceipt
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from rigging.redaction import redact_string
from rigging.secrets import require_secret
from rigging.timing import ExponentialBackoff
from rigging.task_errors import (
    AGENT_SETUP_TIMEOUT_ERROR,
    AGENT_TIMEOUT_ERROR,
    CONTEXT_LENGTH_EXCEEDED_ERROR,
    ENVIRONMENT_START_TIMEOUT_ERROR,
    TRIAL_TIMEOUT_ERROR,
    VERIFIER_RUNTIME_ERROR,
    VERIFIER_TIMEOUT_ERROR,
    ErrorCategory,
    ErrorIdentity,
    RetryDisposition,
    RetrySettings,
    error_category,
    exception_identity,
    retry_disposition_from_record,
    retry_delay,
)
from shellbox.context import ShellboxContext
from shellbox.machine import CommandOutputLost, MachineCancelled, MachineOperationFailed, MachineTerminated, MachineUnavailable
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome
from taskcompendium.models import NoGrader, ReasoningMarkupPolicy
from verifyit.modes.grade_judge import JudgeConnection
from rolloutengine.agents.model_relay import PromptTokenizationError
from rolloutengine.harness.core import Harness
from rolloutengine.machines import MachineSetupError
from rolloutengine.models import (
    GenerationLimitReached,
    ContextRejected,
    ContextWindowExceeded,
    GradedRollout,
    GradedRolloutInterrupted,
    ModelRequest,
    ModelTurn,
    RolloutContractError,
    CLEANUP_ERRORS_DIAGNOSTIC,
    RolloutOperation,
    TaskRolloutSpec,
)
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.assistant_prefix import ASSISTANT_PREFIX_HARNESS, AssistantPrefixHarness
from skyrl_gym.rollout_specs import is_shell_harness, shell_harness
from marinskyrl.agent_harnesses import AgentHarnessSettings, TaskAgentHarnesses
from marinskyrl.runtime_options import RemoteJudgeSettings, shellbox_configs
from skyrl_train.config.utils import DATASET_ROLLOUT_OVERRIDES, generation_context_limit
from skyrl_gym.task_factories import EpisodeFactory, episode_factories, episode_harnesses
from skyrl_gym.task_records import fold_grades, skipped_grade

from skyrl_train.config.rollout_validation import Refill
from skyrl_train.inference_engines.base import ChatContinuation, InferenceEngineInterface, InferenceEngineInput
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.rollouts.activity import ResponseActivity
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutTask, RolloutWriter, write_trajectory_batch
from skyrl_train.rollouts.group_grading import GROUP_GRADERS, GroupGrader, grade_groups
from skyrl_train.rollouts.workers import WorkerShard, detached_config
from skyrl_train.rollouts.loop_judge import LoopJudgeCallback, LoopJudgeConfig
from skyrl_train.rollouts.finalization import finalize_trajectory_batch, judge_trajectory_batch, propagate_data_sources
from skyrl_train.rollouts.task_health import attempt_receipt, write_attempt_receipts
from skyrl_train.rollout_observability import rollout_phase, rollout_wait
from skyrl_train.trajectory_runners.model_clients import (
    ContextLengthExceededError,
    REASONING_VIOLATION_TOKENS_KEY,
    REASONING_VIOLATIONS_KEY,
    DirectModelClient,
    GenerationBudgetExceededError,
    ModelClient,
    ModelServerError,
)
from skyrl_train.rollouts.task_projections import (
    StepTaskProjection,
    WholeTaskProjection,
    logprobs_requested,
    projected_attempt_indices,
    with_timeout_failure,
    projected_row_failures,
)
from skyrl_train.rollouts.training_record import (
    REASONING_VIOLATION_TOKEN_METADATA_KEY,
    TrainingRollout,
    reject_malformed_reasoning,
    rollout_with_verifier_failure,
    mask_rollout_error,
    training_rollout,
    with_masked_row_failure,
)
from skyrl_train.error_treatment import ErrorTreatment
from skyrl_train.task_error_handling import ErrorHandlingConfig, classify_failure, maskable_row_error
from skyrl_train.task_errors import (
    ERROR_CATEGORIES,
    TASK_MACHINE_ERROR,
    TEMPLATE_ERROR,
    TIMED_OUT_DIAGNOSTIC,
)
from skyrl_train.trajectory_runners.types import (
    BatchMetadata,
    RESPONSE_POLICY_STEPS_KEY,
    ROUTED_EXPERTS_KEY,
    TokenProvenance,
    TrajectoryBatch,
    TrajectoryID,
    TaskRequestBatch,
)


async def _tokenize(
    inference: InferenceEngineClient, template_kwargs: Mapping[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    """Tokenize agent prompts on the same serving actors that sample replies."""
    # Pi includes its provider's model ID when asking the relay to count tokens.
    body = dict(payload)
    body.pop("model", None)
    if "messages" in body and template_kwargs:
        body["chat_template_kwargs"] = {**template_kwargs, **body.get("chat_template_kwargs", {})}
    result = await inference.tokenize({"json": body, "headers": {}})
    if "error" in result:
        code = result["error"].get("code")
        raise PromptTokenizationError(code if isinstance(code, int) else None)
    return result


async def _model_turn(
    client: ModelClient,
    request: ModelRequest,
    *,
    sampling_params: dict[str, Any],
    max_context_length: int,
    max_prompt_length: int | None,
    chat_template_kwargs: dict[str, Any],
    session_id: str,
) -> ModelTurn:
    """Convert an inference response to the common exact-token record."""
    options = dict(request.options)
    template_kwargs = {**chat_template_kwargs, **options.get("chat_template_kwargs", {})}
    if template_kwargs and request.prompt_token_ids is None:
        options["chat_template_kwargs"] = template_kwargs
    continuation = None
    if request.continuation is not None:
        continuation = ChatContinuation(
            served_prefix_token_ids=list(request.continuation.served_token_ids),
            assistant_message_index=request.continuation.assistant_message_index,
        )
    try:
        with rollout_wait("model_client_await"):
            if request.prompt_token_ids is not None:
                prompt_ids = list(request.prompt_token_ids)
                remaining = max_context_length - len(prompt_ids)
                if remaining <= 0 or (max_prompt_length is not None and len(prompt_ids) > max_prompt_length):
                    raise GenerationLimitReached(tuple(prompt_ids))
                raw_sampling = {**sampling_params, **options}
                raw_sampling["max_tokens"] = min(int(raw_sampling.get("max_tokens", remaining)), remaining)
                model_input = InferenceEngineInput(
                    prompt_token_ids=[prompt_ids],
                    session_ids=[session_id],
                    sampling_params=raw_sampling,
                )
            else:
                model_input = InferenceEngineInput(
                    prompts=[list(request.messages)],
                    chat_completion_params=[options],
                    chat_continuations=[continuation],
                    session_ids=[session_id],
                    sampling_params=sampling_params,
                    max_context_length=max_context_length,
                    max_prompt_length=max_prompt_length,
                )
            output = await client.generate(model_input)
    except GenerationBudgetExceededError as error:
        raise GenerationLimitReached(error.prompt_token_ids) from error
    if output["token_provenance"] != TokenProvenance.ENGINE:
        raise RolloutContractError("The canonical rollout engine requires exact model tokens")
    logprobs = output.get("response_logprobs")
    if logprobs is not None and any(not math.isfinite(value) for value in logprobs[0]):
        raise RolloutContractError("Behavior logprobs must be finite")
    message = (
        {"role": "assistant", "content": output["responses"][0]}
        if request.prompt_token_ids is not None
        else output["assistant_messages"][0]
    )
    return ModelTurn(
        message=message,
        prompt_token_ids=request.prompt_token_ids
        if request.prompt_token_ids is not None
        else tuple(output["prompt_ids"][0]),
        response_token_ids=tuple(output["response_ids"][0]),
        logprobs=None if logprobs is None else tuple(logprobs[0]),
        stop_reason=output["stop_reasons"][0],
        text=output.get("responses", [message.get("content") or ""])[0],
        metadata={
            **{
                name: output[name][0]
                for name in (
                    "student_topk_indices",
                    "behavior_topk_logprobs",
                    ROUTED_EXPERTS_KEY,
                    RESPONSE_POLICY_STEPS_KEY,
                )
                if output.get(name) is not None
            },
            "generation_token_budget": (output.get("generation_token_budgets") or [None])[0],
            REASONING_VIOLATION_TOKEN_METADATA_KEY: (output.get(REASONING_VIOLATION_TOKENS_KEY) or [None])[0],
        },
        reasoning_violation=(output.get(REASONING_VIOLATIONS_KEY) or [None])[0],
    )


_ERROR_STOP_REASON = "error"
_ARCHIVE_OPERATION = "archive"


def _failure_diagnostics(error: Exception, interruption: GradedRolloutInterrupted) -> tuple[str, dict[str, object]]:
    """Map the interruption to a stable exception type and structured diagnostics."""
    exception_type = type(error).__name__
    diagnostics: dict[str, object] = {TIMED_OUT_DIAGNOSTIC: isinstance(error, TimeoutError)}
    if isinstance(error, MachineSetupError):
        diagnostics.update(
            setup_exit_code=error.exit_code,
            setup_reason=error.reason.value,
            setup_stdout=error.stdout,
            setup_stderr=error.stderr,
        )
    if isinstance(error, PromptTokenizationError):
        diagnostics["status_code"] = error.status_code
    if isinstance(error, MachineOperationFailed) and error.failure is not None:
        diagnostics.update(error.failure.diagnostics)
    if isinstance(error, TimeoutError):
        exception_type = {
            RolloutOperation.ATTEMPT: TRIAL_TIMEOUT_ERROR,
            RolloutOperation.START: ENVIRONMENT_START_TIMEOUT_ERROR,
            RolloutOperation.PREPARE: AGENT_SETUP_TIMEOUT_ERROR,
            RolloutOperation.GRADE: VERIFIER_TIMEOUT_ERROR,
        }.get(interruption.operation, AGENT_TIMEOUT_ERROR)
    elif isinstance(error, TemplateError):
        exception_type = TEMPLATE_ERROR
    elif isinstance(
        error, (MachineOperationFailed, MachineTerminated, MachineUnavailable, MachineCancelled, CommandOutputLost)
    ):
        exception_type = TASK_MACHINE_ERROR
    elif isinstance(error, ContextWindowExceeded):
        exception_type = CONTEXT_LENGTH_EXCEEDED_ERROR
        diagnostics["error_category"] = "context_overflow"
    elif interruption.operation in {RolloutOperation.START, RolloutOperation.PREPARE} and not isinstance(
        error, PromptTokenizationError
    ):
        exception_type = VERIFIER_RUNTIME_ERROR
    elif isinstance(error, ModelServerError):
        if error.category == "context_overflow":
            exception_type = CONTEXT_LENGTH_EXCEEDED_ERROR
        diagnostics.update(error_category=error.category, request_id=error.request_id, status_code=error.status_code)
    if interruption.grade.failure in (GradingFailure.TIMEOUT, GradingFailure.VERIFIER_DEADLINE):
        # The engine may attempt verification after a model failure. The verifier
        # timeout determines whether pass-through can retain a scored rollout.
        exception_type = VERIFIER_TIMEOUT_ERROR
    return exception_type, diagnostics


def _interruption_identity(interruption: GradedRolloutInterrupted) -> ErrorIdentity:
    error = interruption.__cause__
    assert isinstance(error, Exception)
    operation = interruption.operation.value
    provider_failure = error.failure if isinstance(error, MachineOperationFailed) else None
    failure = (
        exception_identity(error, operation=operation, categories=ERROR_CATEGORIES)
        if provider_failure is None
        else provider_failure.model_copy(update={"operation": operation})
    )
    exception_type, diagnostics = _failure_diagnostics(error, interruption)
    disposition = failure.retry_disposition
    if disposition is not RetryDisposition.PERMANENT and isinstance(error, TimeoutError):
        disposition = retry_disposition_from_record(exception_type, None, failure.provider_status_code)
    return failure.model_copy(
        update={
            "exception_type": exception_type,
            "category": error_category(exception_type, categories=ERROR_CATEGORIES),
            "diagnostics": diagnostics,
            "cause_type": failure.cause_type
            or (failure.exception_type if exception_type != failure.exception_type else None),
            "retry_disposition": disposition,
        }
    )


def _failed_rollout(
    interruption: GradedRolloutInterrupted,
    lowered: TaskRolloutSpec,
    rollout: TrainingRollout,
) -> TrainingRollout:
    """Retain verified turns and safe diagnostics for the training policy."""
    task = lowered.task
    error = interruption.__cause__
    assert isinstance(error, Exception)
    if maskable_row_error(error, interruption.operation):
        return mask_rollout_error(rollout, error, operation=interruption.operation.value)
    failure = _interruption_identity(interruption)
    exception_type = failure.exception_type
    if (
        interruption.operation == RolloutOperation.ADVANCE
        and not is_shell_harness(lowered.harness)
        and rollout.steps
        and rollout.steps[-1].transition.metrics.get("advance_incomplete")
    ):
        # A native grader failure cannot supply credit for its incomplete turn.
        steps = rollout.steps[:-1]
        end = steps[-1].response_end + 1 if steps else 0
        rollout = replace(
            rollout,
            response_token_ids=rollout.response_token_ids[:end],
            loss_mask=rollout.loss_mask[:end],
            logprobs=None if rollout.logprobs is None else rollout.logprobs[:end],
            messages=rollout.messages[: steps[-1].message_index + 1] if steps else (),
            steps=steps,
        )
    grade = rollout.grade
    if grade.status == Outcome.UNAVAILABLE and interruption.operation != RolloutOperation.GRADE and rollout.steps:
        grade = fold_grades([step.transition.grade for step in rollout.steps if step.transition.grade is not None])
    grade = replace(grade, diagnostics={**interruption.grade.diagnostics, **grade.diagnostics})
    detail = exception_type
    if isinstance(error, MachineOperationFailed) and error.__cause__ is not None:
        cause = error.__cause__
        detail = f"{exception_type} ({type(cause).__name__}: {redact_string(str(cause))})"
    logger.warning("Task {} interrupted during {}: {}", task.id, interruption.operation, detail)
    return replace(
        rollout,
        grade=grade,
        failure=failure,
    )


def _finish_task_attempt(result: TrainingRollout, spec: TaskRolloutSpec) -> TrainingRollout:
    task = spec.task
    if task.reasoning_markup == ReasoningMarkupPolicy.REJECT:
        # Before group grading, so a malformed rollout never enters a GenRM comparison.
        result = reject_malformed_reasoning(result)
    if (
        isinstance(task.grader, NoGrader)
        and result.grade.status == Outcome.UNAVAILABLE
        and result.failure is None
        and result.steps
        and not any(step.transition.grade is not None for step in result.steps)
    ):
        return replace(result, grade=skipped_grade(task.grader.reason, diagnostics=result.grade.diagnostics))
    return result


def _reject_unconfirmed_cleanup(result: TrainingRollout) -> TrainingRollout:
    if not result.grade.diagnostics.get(CLEANUP_ERRORS_DIAGNOSTIC):
        return result
    grade = replace(
        result.grade,
        status=Outcome.INFRA_ERROR,
        reward=None,
        passed=None,
        error="Could not confirm agent task cleanup",
        failure=GradingFailure.EXECUTION,
    )
    failure = result.failure or ErrorIdentity(
        exception_type=TASK_MACHINE_ERROR,
        category=ErrorCategory.INFRASTRUCTURE,
        operation="close",
        retry_disposition=RetryDisposition.PERMANENT,
    )
    return replace(result, grade=grade, failure=failure)


def _failed_attempt(task_id: str, rollout_id: str, error: Exception) -> TrainingRollout:
    failure = exception_identity(error, categories=ERROR_CATEGORIES)
    return TrainingRollout(
        task_id=task_id,
        messages=(),
        prompt_token_ids=(),
        response_token_ids=(),
        loss_mask=(),
        logprobs=None,
        grade=GradeResult(Outcome.UNAVAILABLE, None),
        stop_reason=_ERROR_STOP_REASON,
        failure=failure,
        rollout_id=rollout_id,
    )


async def _write_with_backoff(write: Callable, *args: object) -> None:
    backoff = ExponentialBackoff(initial=1, maximum=2, factor=2, jitter=0)
    for attempt in range(3):
        try:
            await asyncio.to_thread(write, *args)
            return
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(backoff.next_interval())


@dataclass
class _CompletedGroup:
    metadata: BatchMetadata
    sampling: dict[str, Any]
    group_id: str | None
    rollouts: dict[int, CompletedRollout] = field(default_factory=dict)
    archive_failure: Exception | None = None

    def finished(self) -> tuple[CompletedRollout, ...]:
        return tuple(self.rollouts[index] for index in sorted(self.rollouts))

    def mask_archive_failure(self, outputs: list[TrainingRollout]) -> None:
        if self.archive_failure is not None:
            for index in self.rollouts:
                outputs[index] = mask_rollout_error(outputs[index], self.archive_failure, operation=_ARCHIVE_OPERATION)

    def rollout_ids(self, batch: TrajectoryBatch) -> list[str | None]:
        """Return the archive IDs in the batch's row order."""
        if self.archive_failure is not None:
            return [None] * len(batch["response_ids"])
        ids = {index: item.rollout.rollout_id for index, item in self.rollouts.items()}
        return [ids.get(index) for index in projected_attempt_indices(batch)]


def _unkeyed_trajectory_ids(task_ids: Sequence[str]) -> tuple[TrajectoryID, ...]:
    instances = {task_id: uuid4().hex for task_id in dict.fromkeys(task_ids)}
    repetitions: Counter[str] = Counter()
    result = []
    for task_id in task_ids:
        result.append(TrajectoryID(instances[task_id], repetitions[task_id]))
        repetitions[task_id] += 1
    return tuple(result)


async def _collect_responses(
    specs: Sequence[TaskRolloutSpec],
    activity: ResponseActivity,
    run: Callable[[int, TaskRolloutSpec], Awaitable[TrainingRollout]],
    finish_response: Callable[[int], Awaitable[None]] | None,
) -> list[TrainingRollout]:
    """Release slots in completion order and return results in request order."""
    async def response(index: int, spec: TaskRolloutSpec) -> TrainingRollout:
        with activity.response(spec.task.source.dataset):
            result = await run(index, spec)
        if finish_response is not None:
            await finish_response(index)
        return result

    async with asyncio.TaskGroup() as tasks:
        pending = [tasks.create_task(response(index, spec)) for index, spec in enumerate(specs)]
    return [task.result() for task in pending]


class TaskRolloutWorker:
    """Run canonical task rollouts and submit complete groups to the buffer."""

    def __init__(
        self,
        trajectory_runner_cfg: DictConfig,
        projection: WholeTaskProjection | StepTaskProjection,
        model_client: ModelClient,
        machines: ShellboxContext,
        retry: RetrySettings,
        max_verifier_workers: int = 0,
        concurrent_tasks: int | None = None,
        retry_wait: Callable[[float], Awaitable[None]] = asyncio.sleep,
        group_graders: Mapping[str, GroupGrader] = GROUP_GRADERS,
        sessions: Mapping[str, EpisodeFactory] | None = None,
        *,
        shutdown_timeout: float,
        evaluation_machines: ShellboxContext | None = None,
        concurrent_training_machine_tasks: int | None = None,
        agents: TaskAgentHarnesses | None = None,
        judge_connection: JudgeConnection | None = None,
        task_health_export: str | None = None,
        archive: RolloutArchive | None = None,
        dataset_overrides: Mapping[str, Mapping[str, int | float]] | None = None,
    ):
        self.trajectory_runner_cfg = trajectory_runner_cfg
        self.model_client = model_client
        self.judge_connection = judge_connection
        self.training_machines = machines
        self.evaluation_machines = machines if evaluation_machines is None else evaluation_machines
        self.activity = ResponseActivity(machine_limit=concurrent_training_machine_tasks, task_limit=concurrent_tasks)
        self.active_requests: set[asyncio.Task] = set()
        self.closing = False
        self.shutdown_timeout = shutdown_timeout
        self.chat_template_kwargs = dict(trajectory_runner_cfg.get("chat_template_kwargs", {}))
        self.agents = agents
        self.task_health_export = task_health_export
        self.archive = archive
        self.dataset_overrides = dataset_overrides or {}
        self.retry_wait = retry_wait
        self.retry = retry
        self.group_graders = group_graders
        self.error_handling = ErrorHandlingConfig.from_mapping(trajectory_runner_cfg.get("error_handling", {}))
        self.projection = replace(projection, error_handling=self.error_handling)
        loop_judge_config = LoopJudgeConfig.from_mapping(trajectory_runner_cfg.get("loop_judge", {}))
        self.loop_judge = (
            LoopJudgeCallback(loop_judge_config, projection.tokenizer, judge_connection=judge_connection)
            if loop_judge_config.enabled
            else None
        )
        self.verifier_executor = (
            ThreadPoolExecutor(max_workers=max_verifier_workers, thread_name_prefix="task-verifier")
            if max_verifier_workers > 0
            else None
        )
        self.sessions = episode_factories(executor=self.verifier_executor)
        if sessions is not None:
            self.sessions.update(sessions)

    @contextmanager
    def _active_request(self):
        if self.closing:
            raise RuntimeError("The rollout worker is closed")
        task = asyncio.current_task()
        assert task is not None
        if task in self.active_requests:
            yield
            return
        self.active_requests.add(task)
        try:
            yield
        finally:
            self.active_requests.discard(task)

    def _harnesses(self, lowered: TaskRolloutSpec, agents: Mapping[str, Harness]) -> dict[str, Harness]:
        if lowered.harness in agents:
            return {lowered.harness: agents[lowered.harness]}
        harnesses = episode_harnesses(lowered, self.sessions)
        if (
            lowered.harness == ASSISTANT_PREFIX_HARNESS
            and lowered.task.reasoning_markup == ReasoningMarkupPolicy.REJECT
        ):
            # The assistant-prefix transport records no reasoning violation, so rejection would never fire.
            raise ValueError("Assistant-prefix tasks cannot reject malformed reasoning spans")
        if lowered.harness == ASSISTANT_PREFIX_HARNESS:
            harnesses[lowered.harness] = AssistantPrefixHarness()
        elif is_shell_harness(lowered.harness):
            harnesses[lowered.harness] = shell_harness(lowered.harness)
        return harnesses

    async def _generate(
        self,
        request: TaskRequestBatch,
        group: _CompletedGroup,
        finish_response: Callable[[int], Awaitable[None]] | None = None,
    ) -> list[TrainingRollout]:
        lowered_tasks = [
            row.spec.model_copy(update={"judge_connection": self.judge_connection}) for row in request.rows
        ]
        group_graders = [row.group_grader for row in request.rows]
        phase = group.metadata.training_phase
        sampling = group.sampling
        completed = group.rollouts
        trajectory_ids = request.trajectory_ids or _unkeyed_trajectory_ids([spec.task.id for spec in lowered_tasks])
        group_ids = {
            instance: group.group_id or uuid4().hex for instance in dict.fromkeys(row.instance_id for row in trajectory_ids)
        }
        require_logprobs = logprobs_requested(request, self.trajectory_runner_cfg)
        max_input_length = int(self.trajectory_runner_cfg.max_input_length)
        max_context_length = generation_context_limit(self.trajectory_runner_cfg)
        agents = {} if self.agents is None else self.agents.bind(max_context_length, int(sampling["max_tokens"]))
        machines = self.training_machines if phase == "train" else self.evaluation_machines
        tasks = [item.task for item in lowered_tasks]
        evidence: list[tuple[int, AttemptReceipt]] = []

        async def run(index, lowered):
            task = lowered.task
            trajectory = trajectory_ids[index]
            session_id = trajectory.to_string()
            attempt_id = session_id
            external_agent = lowered.harness in agents
            identity = request.rows[index].metadata.evaluation_identity

            async def model(request):
                try:
                    return await _model_turn(
                        self.model_client,
                        request,
                        sampling_params=sampling,
                        max_context_length=max_context_length,
                        max_prompt_length=None if external_agent else max_input_length,
                        chat_template_kwargs=self.chat_template_kwargs,
                        session_id=attempt_id,
                    )
                except (GenerationLimitReached, ContextLengthExceededError) as error:
                    raise ContextRejected(
                        error,
                        f"This request exceeds the maximum context length of {max_context_length} tokens. "
                        "Compact the conversation and retry.",
                    ) from error

            retries = 0
            needs_machine = phase == "train" and lowered.task_machine is not None

            async def run_attempt(retry_index: int) -> TrainingRollout:
                rollout_id = uuid4().hex
                result = None
                machine_wait = task_wait = None
                try:
                    async with (
                        self.activity.machines.hold(required=needs_machine) as machine_wait,
                        self.activity.tasks.hold() as task_wait,
                    ):
                        try:
                            engine = RolloutEngine(machines, self._harnesses(lowered, agents))
                            graded = await engine.run_task(lowered, model, rollout_id=rollout_id)
                        except GradedRolloutInterrupted as interruption:
                            graded = GradedRollout(
                                interruption.rollout, interruption.grade, interruption.grade_source
                            )
                            # Preserve the partial attempt if failure classification raises.
                            result = replace(training_rollout(graded, lowered), stop_reason=_ERROR_STOP_REASON)
                            result = _failed_rollout(interruption, lowered, result)
                        except Exception as error:
                            if not maskable_row_error(error, RolloutOperation.PREPARE):
                                raise
                            partial = error.partial_rollout if isinstance(error, RolloutContractError) else None
                            if partial is None:
                                result = _failed_attempt(task.id, rollout_id, error)
                                operation = RolloutOperation.PREPARE
                            else:
                                result = training_rollout(partial, lowered)
                                operation = result.failure.operation if result.failure else RolloutOperation.MODEL
                            result = mask_rollout_error(result, error, operation=operation)
                        else:
                            result = training_rollout(graded, lowered)
                    result = _finish_task_attempt(result, lowered)
                    if external_agent:
                        result = _reject_unconfirmed_cleanup(result)
                    result = rollout_with_verifier_failure(result)
                except Exception as error:
                    if self.archive is not None and result is None:
                        result = _failed_attempt(task.id, rollout_id, error)
                    raise
                finally:
                    if self.archive is not None and result is not None:
                        completed[index] = CompletedRollout(
                            result,
                            request.rows[index],
                            trajectory,
                            group_ids[trajectory.instance_id],
                            retry_index,
                            time.time_ns() // 1_000_000,
                            machine_wait=machine_wait,
                            task_wait=task_wait,
                        )
                return result

            while True:
                result = await run_attempt(retries)
                if self.task_health_export is not None and phase == "train":
                    if receipt := attempt_receipt(
                        attempt_id, lowered, result, task_digest=None if identity is None else identity.task_digest
                    ):
                        evidence.append((index, receipt))
                replayable = not result.steps
                cleanup_confirmed = not result.grade.diagnostics.get(CLEANUP_ERRORS_DIAGNOSTIC)
                delay = retry_delay(result.failure, self.retry, retries) if replayable and cleanup_confirmed else None
                if (
                    delay is not None
                    and classify_failure(result.failure, self.error_handling) is ErrorTreatment.PASSTHROUGH
                ):
                    delay = None
                if delay is None:
                    return replace(result, metrics={**result.metrics, "rollout_retries": float(retries)})
                if self.archive is not None:
                    # The write can complete after cancellation, so transfer ownership before awaiting it.
                    finished = completed.pop(index)
                    try:
                        await _write_with_backoff(self.archive.write_group, (finished,), group.metadata, sampling)
                    except Exception as error:
                        return mask_rollout_error(result, error, operation=_ARCHIVE_OPERATION)
                logger.info("Retrying task {} after an infrastructure failure", task.id)
                with rollout_wait("retry_backoff"):
                    await self.retry_wait(delay)
                retries += 1
                attempt_id = f"{session_id}:retry-{retries}"

        with rollout_phase("collect"):
            results = await _collect_responses(lowered_tasks, self.activity, run, finish_response)
            if evidence:
                assert self.task_health_export is not None
                try:
                    await _write_with_backoff(
                        write_attempt_receipts, self.task_health_export, [receipt for _, receipt in evidence]
                    )
                except Exception as error:
                    for index in {index for index, _ in evidence}:
                        results[index] = mask_rollout_error(results[index], error, operation="task_health")
            rollouts = await grade_groups(
                tasks,
                group_graders,
                # Attach the timeout identity before grading so group graders see
                # the same loss eligibility the training decision will make.
                [with_timeout_failure(result, self.error_handling) for result in results],
                [item.instance_id for item in trajectory_ids],
                self.group_graders,
                phase,
                self.error_handling,
                logprobs_required=require_logprobs,
            )
        for index, result in enumerate(rollouts):
            if index in completed:
                original = completed[index]
                completed[index] = replace(
                    original,
                    rollout=result,
                )
        return rollouts

    async def run(self, input_batch: TaskRequestBatch) -> TrajectoryBatch:
        with self._active_request():
            return await self._run_request(input_batch)

    async def generate(self, request: TaskRequestBatch) -> list[TrainingRollout]:
        with self._active_request():
            async with self._record_group(request, None) as (group, request):
                rollouts = await self._generate(request, group)
            group.mask_archive_failure(rollouts)
            return rollouts

    @asynccontextmanager
    async def _record_group(
        self, request: TaskRequestBatch, group_id: str | None
    ) -> AsyncIterator[tuple[_CompletedGroup, TaskRequestBatch]]:
        metadata = request.batch_metadata or BatchMetadata(None, "train")
        sampling = get_sampling_params_for_backend(
            self.trajectory_runner_cfg.backend, self.trajectory_runner_cfg.sampling_params
        )
        sampling.update(request.sampling_params or {})
        if self.dataset_overrides and request.rows:
            limits_by_row = [dict(self.dataset_overrides.get(row.spec.task.source.dataset, {})) for row in request.rows]
            caps = {limits.pop("max_tokens", sampling["max_tokens"]) for limits in limits_by_row}
            if metadata.training_phase == "train":
                if len(caps) > 1:
                    raise ValueError("A training request must use one reply token limit")
                sampling["max_tokens"] = caps.pop()
            rows = tuple(
                replace(row, spec=row.spec.model_copy(update={"limits": row.spec.limits.model_copy(update=limits)}))
                if limits
                else row
                for row, limits in zip(request.rows, limits_by_row, strict=True)
            )
            request = replace(request, rows=rows, sampling_params=sampling)
        group = _CompletedGroup(metadata, sampling, group_id or metadata.rollout_group_id)
        execution_error = None
        try:
            yield group, request
        except BaseException as error:
            execution_error = error
            raise
        finally:
            try:
                await self._write_group(group)
            except Exception as error:
                group.archive_failure = error
                if execution_error is not None:
                    logger.exception("Could not archive completed rollouts during failure handling")
                    execution_error.add_note(f"Archiving completed rollouts failed: {type(error).__name__}")

    async def _write_group(self, group: _CompletedGroup) -> None:
        if self.archive is not None and group.rollouts:
            await _write_with_backoff(
                self.archive.write_group,
                group.finished(),
                group.metadata,
                group.sampling,
            )

    async def _run_request(
        self,
        request: TaskRequestBatch,
        *,
        group_id: str | None = None,
        finish_response: Callable[[int], Awaitable[None]] | None = None,
    ) -> TrajectoryBatch:
        async with self._record_group(request, group_id) as (group, request):
            outputs = await self._generate(request, group, finish_response)
            with rollout_phase("assemble"):
                batch = self.projection.project(outputs, request)
            for index, failure in projected_row_failures(batch).items():
                outputs[index] = with_masked_row_failure(outputs[index], failure)
                if failure.operation == "projection" and "is_last_step" not in batch:
                    outputs[index] = outputs[index].without_training_response()
                if item := group.rollouts.get(index):
                    group.rollouts[index] = replace(item, rollout=outputs[index])
        if group.archive_failure is not None:
            group.mask_archive_failure(outputs)
            batch = self.projection.project(outputs, request)
        batch = await self._finalize_training_batch(request, batch)
        if self.archive is not None:
            batch["rollout_ids"] = group.rollout_ids(batch)
        return batch

    async def training_batch(self, request: TaskRequestBatch, outputs: Sequence[TrainingRollout]) -> TrajectoryBatch:
        with rollout_phase("assemble"):
            batch = self.projection.project(outputs, request)
        return await self._finalize_training_batch(request, batch)

    async def _finalize_training_batch(self, request: TaskRequestBatch, batch: TrajectoryBatch) -> TrajectoryBatch:
        with rollout_phase("assemble"):
            propagate_data_sources(request, batch)
        batch = finalize_trajectory_batch(request, batch, self.trajectory_runner_cfg)
        if self.loop_judge is not None:
            with rollout_phase("judge"):
                await judge_trajectory_batch(request, batch, self.loop_judge)
        return batch

    async def startup(self) -> None:
        pass

    async def shutdown(self) -> None:
        """Cancel rollouts and release their machines before actor termination."""
        self.closing = True
        deadline = asyncio.get_running_loop().time() + self.shutdown_timeout
        pending = tuple(self.active_requests)
        for task in pending:
            task.cancel()
        failures = []
        try:
            if pending:
                _, remaining = await asyncio.wait(pending, timeout=self.shutdown_timeout / 2)
                if remaining:
                    logger.error("Task worker shutdown deadline expired with {} active rollouts", len(remaining))
                    failures.append(TimeoutError("Task rollouts did not stop before the shutdown deadline"))
            contexts = {self.training_machines, self.evaluation_machines}
            timeout = max(0, deadline - asyncio.get_running_loop().time())
            results = await asyncio.gather(*(context.close(timeout=timeout) for context in contexts), return_exceptions=True)
            failures.extend(result for result in results if isinstance(result, Exception))
        finally:
            if self.verifier_executor is not None:
                self.verifier_executor.shutdown(wait=False, cancel_futures=True)
            if self.archive is not None:
                try:
                    await asyncio.to_thread(self.archive.close)
                except Exception as error:
                    failures.append(error)
        if failures:
            raise ExceptionGroup("Task worker shutdown failed", failures)

    async def start_eval_session(self, *, run_name: str, eval_step: int, val_set_name: str | None) -> None:
        pass

    async def stop_eval_session(self) -> None:
        pass

    async def run_task(self, task: RolloutTask, writer: RolloutWriter) -> int:
        with self._active_request():

            async def finish_response(index: int) -> None:
                await writer.finish_response(task.lease.lease_id, index)

            batch = await self._run_request(
                task.request,
                group_id=task.lease.lease_id,
                finish_response=finish_response if task.lease.refill is Refill.COMPLETION else None,
            )
            return await write_trajectory_batch(task, writer, batch)


def machine_contexts(task_sessions: Mapping[str, Any]) -> tuple[ShellboxContext, ShellboxContext]:
    """Build the training and evaluation machine contexts from deployment settings."""
    training, evaluation = shellbox_configs(task_sessions)
    machines = training.context()
    return machines, machines if training == evaluation else evaluation.context()


@dataclass(frozen=True)
class TaskRolloutWorkerSpec:
    config: DictConfig
    engines: list[InferenceEngineInterface]
    sessions: dict[str, EpisodeFactory] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls,
        config,
        engines,
        *,
        sessions: Mapping[str, EpisodeFactory] | None = None,
    ):
        if not (config.get("runtime") or {}).get("attempt_id"):
            raise ValueError("The driver must set runtime.attempt_id before starting rollout workers")
        return cls(
            detached_config(config),
            list(engines),
            {} if sessions is None else dict(sessions),
        )

    def build(self, tokenizer, shard: WorkerShard) -> TaskRolloutWorker:
        task_sessions = self.config.environment.task_sessions
        judge_config = task_sessions.get("remote_judge")
        judge = None
        if judge_config is not None:
            settings = RemoteJudgeSettings(**dict(judge_config))
            judge = JudgeConnection(settings.base_url, require_secret(settings.api_key_env))
        runner_config = self.config.generator
        if bool(runner_config.get("loop_judge", {}).get("enabled", False)) and judge is None:
            raise ValueError(
                "generator.loop_judge.enabled=true requires environment.task_sessions.remote_judge "
                "with base_url and api_key_env; the judge endpoint must not be discovered only at "
                "the first judged failure"
            )
        client_config = OmegaConf.merge(self.config, {"generator": {"enable_http_endpoint": False}})
        inference = InferenceEngineClient(self.engines, tokenizer, client_config)
        client = DirectModelClient(inference)
        agents = None
        if configured_agents := task_sessions.get("agent_harnesses"):
            agents = TaskAgentHarnesses(
                AgentHarnessSettings.model_validate(OmegaConf.to_container(configured_agents, resolve=True)),
                partial(_tokenize, inference, dict(runner_config.get("chat_template_kwargs", {}))),
            )
        machines, evaluation_machines = machine_contexts(task_sessions)
        machine_task_limit = self.config.trajectory_runner.get("max_concurrent_training_machine_tasks")
        runtime = self.config.runtime
        export_path = str(self.config.trainer.export_path)
        return TaskRolloutWorker(
            runner_config,
            (
                StepTaskProjection(runner_config, tokenizer)
                if self.config.trainer.step_wise_training
                else WholeTaskProjection(runner_config, tokenizer)
            ),
            client,
            machines,
            evaluation_machines=evaluation_machines,
            retry=RetrySettings.model_validate(OmegaConf.to_container(task_sessions.retry, resolve=True)),
            max_verifier_workers=int(task_sessions.max_verifier_workers),
            concurrent_tasks=int(self.config.trajectory_runner.max_concurrent_tasks),
            sessions=self.sessions,
            shutdown_timeout=float(self.config.trajectory_runner.shutdown_timeout),
            concurrent_training_machine_tasks=None
            if machine_task_limit is None
            else max(1, machine_task_limit // shard.count),
            agents=agents,
            judge_connection=judge,
            task_health_export=export_path if agents is not None else None,
            archive=RolloutArchive(export_path, str(runtime.attempt_id), runtime.get("run_id")),
            dataset_overrides=OmegaConf.select(self.config, DATASET_ROLLOUT_OVERRIDES, default={}),
        )
