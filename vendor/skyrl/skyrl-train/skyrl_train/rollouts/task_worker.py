"""TaskCompendium execution and projection into SkyRL training batches."""

import asyncio

from verifyit.closure_compiler import CLOSURE_VIOLATIONS_KEY
import math
import os
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any
from uuid import uuid4

from jinja2 import TemplateError
from daytona import DaytonaError
from finestore.rl.task_health import AttemptReceipt
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from rigging.redaction import redact_string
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
from shellbox.backends.daytona.errors import daytona_error_identity, daytona_error_diagnostics
from shellbox.machine import MachineFactory
from shellbox.process_session import finish_owned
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
from rolloutengine.context_storage import SharedTokens, SharedPrefix
from rolloutengine.harness.assistant_prefix import ASSISTANT_PREFIX_HARNESS, AssistantPrefixHarness
from marinskyrl.image_preflight import preflight_from_config_async, registry_images
from skyrl_gym.rollout_specs import is_shell_harness, shell_harness
from marinskyrl.agent_harnesses import AgentHarnessSettings, TaskAgentHarnesses
from marinskyrl.daytona_admission import RayDaytonaAdmission, job_daytona_admission
from marinskyrl.task_machine_factories import task_machine_factories
from skyrl_train.config.utils import generation_context_limit
from skyrl_gym.task_factories import EpisodeFactory, episode_factories, episode_harnesses
from skyrl_gym.task_records import fold_grades, skipped_grade

from skyrl_train.inference_engines.base import ChatContinuation, InferenceEngineInterface, InferenceEngineInput
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.rollouts.archive import CompletedRollout, RolloutArchive
from skyrl_train.rollouts.buffer import RolloutTask, RolloutWriter, write_trajectory_batch
from skyrl_train.rollouts.group_grading import GROUP_GRADERS, GroupGrader, grade_groups
from skyrl_train.rollouts.machines import OwnedMachineFactory, TaskMachineError
from skyrl_train.rollouts.workers import WorkerShard, detached_config
from skyrl_train.rollouts.loop_judge import LoopJudgeCallback, LoopJudgeConfig
from skyrl_train.rollouts.finalization import finalize_trajectory_batch, propagate_data_sources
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
from skyrl_train.config.closure_compiler import ClosureCompilerConfig
from skyrl_train.rollouts.task_projections import (
    StepTaskProjection,
    WholeTaskProjection,
    logprobs_requested,
)
from skyrl_train.rollouts.training_record import (
    REASONING_VIOLATION_TOKEN_METADATA_KEY,
    TrainingRollout,
    reject_malformed_reasoning,
    rollout_with_verifier_failure,
    training_rollout,
    without_archived_evidence,
)
from skyrl_train.rollouts.trace_memory import TraceMemoryBudget
from skyrl_train.error_treatment import ErrorTreatment
from skyrl_train.task_error_handling import ErrorHandlingConfig, classify_failure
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
    body = {**payload, "model": inference.model_name}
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
                    submission_schemas=[request.submission_schema],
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
        prompt_token_ids=(
            request.prompt_token_ids if request.prompt_token_ids is not None else tuple(output["prompt_ids"][0])
        ),
        response_token_ids=tuple(output["response_ids"][0]),
        logprobs=None if logprobs is None else tuple(logprobs[0]),
        stop_reason=output["stop_reasons"][0],
        text=output.get("responses", [message.get("content") or ""])[0],
        metadata={
            **({"submission_schema": request.submission_schema} if request.submission_schema is not None else {}),
            **{
                name: output[name][0]
                for name in (
                    "student_topk_indices",
                    "behavior_topk_logprobs",
                    ROUTED_EXPERTS_KEY,
                    RESPONSE_POLICY_STEPS_KEY,
                    CLOSURE_VIOLATIONS_KEY,
                )
                if output.get(name) is not None
            },
            "generation_token_budget": (output.get("generation_token_budgets") or [None])[0],
            REASONING_VIOLATION_TOKEN_METADATA_KEY: (output.get(REASONING_VIOLATION_TOKENS_KEY) or [None])[0],
        },
        reasoning_violation=(output.get(REASONING_VIOLATIONS_KEY) or [None])[0],
    )


_ERROR_STOP_REASON = "error"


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
    if isinstance(error, TaskMachineError) and error.__cause__ is not None:
        diagnostics["machine_operation"] = error.operation.value
        if isinstance(error.__cause__, DaytonaError):
            diagnostics.update(daytona_error_diagnostics(error.__cause__))
    if isinstance(error, TimeoutError):
        exception_type = {
            RolloutOperation.ATTEMPT: TRIAL_TIMEOUT_ERROR,
            RolloutOperation.START: ENVIRONMENT_START_TIMEOUT_ERROR,
            RolloutOperation.PREPARE: AGENT_SETUP_TIMEOUT_ERROR,
            RolloutOperation.GRADE: VERIFIER_TIMEOUT_ERROR,
        }.get(interruption.operation, AGENT_TIMEOUT_ERROR)
    elif isinstance(error, TemplateError):
        exception_type = TEMPLATE_ERROR
    elif isinstance(error, TaskMachineError):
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
    if isinstance(error, (TypeError, AttributeError, AssertionError, ImportError)):
        raise error
    if interruption.operation == RolloutOperation.MODEL and not isinstance(
        error, (ModelServerError, TimeoutError, ConnectionError, TemplateError)
    ):
        raise error
    failure = exception_identity(error, operation=interruption.operation.value, categories=ERROR_CATEGORIES)
    provider_disposition = None
    provider_status = None
    if isinstance(error, TaskMachineError) and isinstance(error.__cause__, DaytonaError):
        provider = daytona_error_identity(error.__cause__, operation=error.operation.value)
        provider_disposition = provider.retry_disposition
        provider_status = provider.provider_status_code
    exception_type, diagnostics = _failure_diagnostics(error, interruption)
    disposition = provider_disposition if provider_disposition is not None else failure.retry_disposition
    if disposition is not RetryDisposition.PERMANENT and isinstance(error, TimeoutError):
        disposition = retry_disposition_from_record(
            exception_type, None, provider_status or failure.provider_status_code
        )
    status = provider_status if provider_status is not None else failure.provider_status_code
    return failure.model_copy(
        update={
            "exception_type": exception_type,
            "category": error_category(exception_type, categories=ERROR_CATEGORIES),
            "diagnostics": diagnostics,
            "cause_type": failure.cause_type
            or (failure.exception_type if exception_type != failure.exception_type else None),
            "provider_status_code": status,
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
            messages=steps[-1].messages if steps else (),
            steps=steps,
        )
    grade = rollout.grade
    if grade.status == Outcome.UNAVAILABLE and interruption.operation != RolloutOperation.GRADE and rollout.steps:
        grade = fold_grades([step.transition.grade for step in rollout.steps if step.transition.grade is not None])
    grade = replace(grade, diagnostics={**interruption.grade.diagnostics, **grade.diagnostics})
    detail = exception_type
    if isinstance(error, TaskMachineError) and error.__cause__ is not None:
        # Diagnostics carry only allowlisted fields. The cause's text can contain credentials, so log it redacted.
        detail = f"{exception_type} ({type(error.__cause__).__name__}: {redact_string(str(error.__cause__))})"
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


@dataclass(frozen=True)
class RemoteJudgeSettings:
    base_url: str
    api_key_env: str

    def connection(self) -> JudgeConnection:
        """Resolve the judge credential on the rollout worker, outside task data."""
        return JudgeConnection(self.base_url, os.environ[self.api_key_env])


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


@dataclass
class _CompletedGroup:
    metadata: BatchMetadata
    sampling: dict[str, Any]
    group_id: str | None
    rollouts: dict[int, CompletedRollout] = field(default_factory=dict)
    trace_bytes: dict[int, int] = field(default_factory=dict)

    def finished(self) -> tuple[CompletedRollout, ...]:
        return tuple(self.rollouts[index] for index in sorted(self.rollouts))

    def rollout_ids(self, batch: TrajectoryBatch) -> list[str | None]:
        """Return the archive IDs in the batch's row order."""
        completed = self.finished()
        row_ids = batch.get("trajectory_ids")
        if row_ids is None:
            return [item.rollout.rollout_id for item in completed]
        by_trajectory = {item.trajectory_id.to_string(): item.rollout.rollout_id for item in completed}
        return [by_trajectory[item.to_string()] for item in row_ids]


def _unkeyed_trajectory_ids(task_ids: Sequence[str]) -> tuple[TrajectoryID, ...]:
    instances = {task_id: uuid4().hex for task_id in dict.fromkeys(task_ids)}
    repetitions: Counter[str] = Counter()
    result = []
    for task_id in task_ids:
        result.append(TrajectoryID(instances[task_id], repetitions[task_id]))
        repetitions[task_id] += 1
    return tuple(result)


class TaskRolloutWorker:
    """Run canonical task rollouts and submit complete groups to the buffer."""

    def __init__(
        self,
        trajectory_runner_cfg: DictConfig,
        projection: WholeTaskProjection | StepTaskProjection,
        model_client: ModelClient,
        factories: Mapping[str, MachineFactory],
        retry: RetrySettings,
        max_verifier_workers: int = 0,
        concurrent_tasks: int | None = None,
        retry_wait: Callable[[float], Awaitable[None]] = asyncio.sleep,
        group_graders: Mapping[str, GroupGrader] = GROUP_GRADERS,
        sessions: Mapping[str, EpisodeFactory] | None = None,
        *,
        shutdown_timeout: float,
        max_retained_trace_bytes: int,
        concurrent_training_machine_tasks: int | None = None,
        agents: TaskAgentHarnesses | None = None,
        judge_connection: JudgeConnection | None = None,
        task_health_export: str | None = None,
        archive: RolloutArchive | None = None,
        preflight: Awaitable | None = None,
        daytona_admission: RayDaytonaAdmission | None = None,
    ):
        self.trajectory_runner_cfg = trajectory_runner_cfg
        self.model_client = model_client
        self.judge_connection = judge_connection
        self.factories = {name: OwnedMachineFactory(factory, name) for name, factory in factories.items()}
        self.active_requests: set[asyncio.Task] = set()
        self.closing = False
        self.shutdown_timeout = shutdown_timeout
        self.chat_template_kwargs = dict(trajectory_runner_cfg.get("chat_template_kwargs", {}))
        self.agents = agents
        self.task_health_export = task_health_export
        self.preflight = preflight
        self.daytona_admission = daytona_admission
        self.archive = archive
        self.archive_lock = asyncio.Lock()
        self.trace_memory = TraceMemoryBudget(max_retained_trace_bytes)
        self.retry_wait = retry_wait
        self.retry = retry
        self.group_graders = group_graders
        self.task_slots = asyncio.Semaphore(concurrent_tasks) if concurrent_tasks is not None else nullcontext()
        self.training_machine_slots = (
            asyncio.Semaphore(concurrent_training_machine_tasks)
            if concurrent_training_machine_tasks is not None
            else nullcontext()
        )
        self.error_handling = ErrorHandlingConfig.from_mapping(trajectory_runner_cfg.get("error_handling", {}))
        self.projection = replace(projection, error_handling=self.error_handling)
        loop_judge_config = LoopJudgeConfig.from_mapping(trajectory_runner_cfg.get("loop_judge", {}))
        self.loop_judge = (
            LoopJudgeCallback(loop_judge_config, projection.tokenizer) if loop_judge_config.enabled else None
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

    async def _generate(self, request: TaskRequestBatch, group: _CompletedGroup) -> list[TrainingRollout]:
        lowered_tasks = [
            row.spec.model_copy(update={"judge_connection": self.judge_connection}) for row in request.rows
        ]
        group_graders = [row.group_grader for row in request.rows]
        phase = group.metadata.training_phase
        sampling = group.sampling
        completed = group.rollouts
        trajectory_ids = request.trajectory_ids or _unkeyed_trajectory_ids([spec.task.id for spec in lowered_tasks])
        group_ids = {
            instance: group.group_id or uuid4().hex
            for instance in dict.fromkeys(row.instance_id for row in trajectory_ids)
        }
        require_logprobs = logprobs_requested(request, self.trajectory_runner_cfg)
        max_input_length = int(self.trajectory_runner_cfg.max_input_length)
        max_context_length = generation_context_limit(self.trajectory_runner_cfg)
        agents = {} if self.agents is None else self.agents.bind(max_context_length, int(sampling["max_tokens"]))
        engines = [RolloutEngine(self.factories, self._harnesses(spec, agents)) for spec in lowered_tasks]
        for engine, lowered in zip(engines, lowered_tasks, strict=True):
            engine.check(lowered)
        tasks = [item.task for item in lowered_tasks]
        evidence: list[AttemptReceipt] = []

        async def run(index, lowered):
            task = lowered.task
            trajectory = trajectory_ids[index]
            session_id = trajectory.to_string()
            attempt_id = session_id
            external_agent = lowered.harness in agents
            identity = request.rows[index].metadata.evaluation_identity
            retained_trace_bytes = 0
            retained_turns: list[ModelTurn] = []
            retained_requests: list[ModelRequest] = []
            token_context = SharedTokens()
            message_context: SharedPrefix[dict[str, Any]] = SharedPrefix(list)

            async def model(request):
                nonlocal retained_trace_bytes
                try:
                    continuation = request.continuation
                    if continuation is not None:
                        continuation = replace(
                            continuation, served_token_ids=token_context.retain(continuation.served_token_ids)
                        )
                    request = replace(
                        request,
                        messages=message_context.retain(request.messages),
                        continuation=continuation,
                        prompt_token_ids=None
                        if request.prompt_token_ids is None
                        else token_context.retain(request.prompt_token_ids),
                    )
                    retained_requests.append(request)
                    retained_trace_bytes = self.trace_memory.replace(
                        retained_trace_bytes,
                        (retained_turns, retained_requests),
                        context=f"dataset={task.source.dataset} task={task.id} turns={len(retained_turns)}",
                    )
                    turn = await _model_turn(
                        self.model_client,
                        request,
                        sampling_params=sampling,
                        max_context_length=max_context_length,
                        max_prompt_length=None if external_agent else max_input_length,
                        chat_template_kwargs=self.chat_template_kwargs,
                        session_id=attempt_id,
                    )
                    prompt_ids, response_ids = token_context.append(turn.prompt_token_ids, turn.response_token_ids)
                    turn = replace(turn, prompt_token_ids=prompt_ids, response_token_ids=response_ids)
                    retained_turns.append(turn)
                    retained_trace_bytes = self.trace_memory.replace(
                        retained_trace_bytes,
                        (retained_turns, retained_requests),
                        context=f"dataset={task.source.dataset} task={task.id} turns={len(retained_turns)}",
                    )
                    return turn
                except (GenerationLimitReached, ContextLengthExceededError) as error:
                    raise ContextRejected(
                        error,
                        f"This request exceeds the maximum context length of {max_context_length} tokens. "
                        "Compact the conversation and retry.",
                    ) from error

            engine = engines[index]
            retries = 0
            machine_slots = (
                self.training_machine_slots if phase == "train" and lowered.task_machine is not None else nullcontext()
            )

            async def run_attempt(retry_index: int) -> TrainingRollout:
                nonlocal retained_trace_bytes, token_context, message_context
                retained_turns.clear()
                retained_requests.clear()
                token_context = SharedTokens()
                message_context = SharedPrefix(list)
                rollout_id = uuid4().hex
                result = None
                try:
                    capacity = (
                        self.daytona_admission.reserve_attempt(lowered)
                        if self.daytona_admission is not None
                        else nullcontext()
                    )
                    async with machine_slots, self.task_slots, capacity:
                        try:
                            graded = await engine.run_task(lowered, model, rollout_id=rollout_id)
                        except RolloutContractError as error:
                            if error.partial_rollout is not None:
                                result = replace(
                                    training_rollout(error.partial_rollout, lowered), stop_reason=_ERROR_STOP_REASON
                                )
                            raise
                        except GradedRolloutInterrupted as interruption:
                            graded = GradedRollout(interruption.rollout, interruption.grade, interruption.grade_source)
                            # Preserve the partial attempt if failure classification raises.
                            result = replace(training_rollout(graded, lowered), stop_reason=_ERROR_STOP_REASON)
                            result = _failed_rollout(interruption, lowered, result)
                        else:
                            result = training_rollout(graded, lowered)
                        # The training record now owns the evidence; do not retain the engine result as well.
                        graded = None
                    result = _finish_task_attempt(result, lowered)
                    if external_agent:
                        result = _reject_unconfirmed_cleanup(result)
                    result = rollout_with_verifier_failure(result)
                except Exception as error:
                    if self.archive is not None and result is None:
                        result = _failed_attempt(task.id, rollout_id, error)
                    raise
                finally:
                    try:
                        if result is not None:
                            finished = CompletedRollout(
                                result,
                                request.rows[index],
                                trajectory,
                                group_ids[trajectory.instance_id],
                                retry_index,
                                time.time_ns() // 1_000_000,
                            )
                            result = await self._archive_attempt(group, index, finished)
                            self.trace_memory.release(retained_trace_bytes)
                            retained_trace_bytes = 0
                            group.trace_bytes[index] = self.trace_memory.reserve(result)
                    finally:
                        self.trace_memory.release(retained_trace_bytes)
                        retained_trace_bytes = 0
                        retained_turns.clear()
                        retained_requests.clear()
                    # The engine may classify model errors as task failures. A worker memory limit is fatal.
                    if self.trace_memory.failure is not None:
                        raise self.trace_memory.failure
                assert result is not None
                return result

            while True:
                result = await run_attempt(retries)
                if self.task_health_export is not None and phase == "train":
                    if receipt := attempt_receipt(
                        attempt_id, lowered, result, task_digest=None if identity is None else identity.task_digest
                    ):
                        evidence.append(receipt)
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
                    # Every attempt was already archived before releasing its trace payload.
                    completed.pop(index)
                self.trace_memory.release(group.trace_bytes.pop(index))
                logger.info("Retrying task {} after an infrastructure failure", task.id)
                with rollout_wait("retry_backoff"):
                    await self.retry_wait(delay)
                retries += 1
                attempt_id = f"{session_id}:retry-{retries}"

        with rollout_phase("collect"):
            async with asyncio.TaskGroup() as tasks_in_flight:
                pending = [tasks_in_flight.create_task(run(index, item)) for index, item in enumerate(lowered_tasks)]
            if evidence:
                assert self.task_health_export is not None
                await asyncio.to_thread(write_attempt_receipts, self.task_health_export, evidence)
            rollouts = await grade_groups(
                tasks,
                group_graders,
                [task.result() for task in pending],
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
            async with self._record_group(request, None) as group:
                return await self._generate(request, group)

    async def _archive_attempt(self, group: _CompletedGroup, index: int, finished: CompletedRollout) -> TrainingRollout:
        if self.archive is None:
            return finished.rollout
        # Keep serialization copies bounded to one trajectory per worker.
        async with self.archive_lock:
            writing = asyncio.create_task(
                asyncio.to_thread(self.archive.write_trajectory, finished, group.metadata, group.sampling)
            )
            try:
                artifacts = await asyncio.shield(writing)
            except BaseException:
                await finish_owned(writing)
                raise
        rollout = without_archived_evidence(finished.rollout, step_wise=isinstance(self.projection, StepTaskProjection))
        group.rollouts[index] = replace(finished, rollout=rollout, artifacts=artifacts)
        return rollout

    @asynccontextmanager
    async def _record_group(self, request: TaskRequestBatch, group_id: str | None) -> AsyncIterator[_CompletedGroup]:
        metadata = request.batch_metadata or BatchMetadata(None, "train")
        sampling = get_sampling_params_for_backend(
            self.trajectory_runner_cfg.backend, self.trajectory_runner_cfg.sampling_params
        )
        sampling.update(request.sampling_params or {})
        group = _CompletedGroup(metadata, sampling, group_id or metadata.rollout_group_id)
        try:
            try:
                yield group
            except BaseException as error:
                try:
                    await self._write_group(group)
                except Exception as archive_error:
                    logger.exception("Could not archive completed rollouts during failure handling")
                    error.add_note(f"Archiving completed rollouts failed: {type(archive_error).__name__}")
                raise
            else:
                await self._write_group(group)

        finally:
            self.trace_memory.release(sum(group.trace_bytes.values()))

    async def _write_group(self, group: _CompletedGroup) -> None:
        if self.archive is not None:
            await asyncio.to_thread(
                self.archive.write_attempts,
                group.finished(),
                group.metadata,
                group.sampling,
            )

    async def _run_request(self, request: TaskRequestBatch, *, group_id: str | None = None) -> TrajectoryBatch:
        async with self._record_group(request, group_id) as group:
            outputs = await self._generate(request, group)
            batch = await self.training_batch(request, outputs)
        if self.archive is not None:
            batch["rollout_ids"] = group.rollout_ids(batch)
        return batch

    async def training_batch(self, request: TaskRequestBatch, outputs: Sequence[TrainingRollout]) -> TrajectoryBatch:
        with rollout_phase("assemble"):
            batch = self.projection.project(outputs, request)
            propagate_data_sources(request, batch)
        return await finalize_trajectory_batch(request, batch, self.trajectory_runner_cfg, self.loop_judge)

    async def startup(self) -> None:
        if self.preflight is not None:
            await self.preflight

    async def shutdown(self) -> None:
        """Cancel rollouts and release their machines before actor termination."""
        self.closing = True
        deadline = asyncio.get_running_loop().time() + self.shutdown_timeout
        for factory in self.factories.values():
            factory.stop_creating()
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
            results = await asyncio.gather(
                *(factory.close(deadline) for factory in self.factories.values()), return_exceptions=True
            )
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
            batch = await self._run_request(task.request, group_id=task.lease.lease_id)
            return await write_trajectory_batch(task, writer, batch)


@dataclass(frozen=True)
class TaskRolloutWorkerSpec:
    config: DictConfig
    engines: list[InferenceEngineInterface]
    sessions: dict[str, EpisodeFactory] = field(default_factory=dict)
    daytona_admission: RayDaytonaAdmission | None = None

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
            job_daytona_admission(config),
        )

    def build(self, tokenizer, shard: WorkerShard) -> TaskRolloutWorker:
        task_sessions = self.config.environment.task_sessions
        judge_config = task_sessions.get("remote_judge")
        judge = None if judge_config is None else RemoteJudgeSettings(**dict(judge_config)).connection()
        runner_config = self.config.generator
        client_config = OmegaConf.merge(self.config, {"generator": {"enable_http_endpoint": False}})
        inference = InferenceEngineClient(self.engines, tokenizer, client_config)
        shaping = runner_config.get("trajectory_reward_shaping") or {}
        client = DirectModelClient(
            inference,
            (
                ClosureCompilerConfig.from_section(shaping.get("closure_compiler") or {})
                if shaping.get("enabled")
                else ClosureCompilerConfig()
            ),
        )
        agents = None
        if configured_agents := task_sessions.get("agent_harnesses"):
            agents = TaskAgentHarnesses(
                AgentHarnessSettings.model_validate(OmegaConf.to_container(configured_agents, resolve=True)),
                inference.model_name,
                partial(_tokenize, inference, dict(runner_config.get("chat_template_kwargs", {}))),
            )
        factories = task_machine_factories(task_sessions, daytona_admission=self.daytona_admission)
        preflight = preflight_from_config_async(task_sessions, registry_images(self.config))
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
            factories,
            retry=RetrySettings.model_validate(OmegaConf.to_container(task_sessions.retry, resolve=True)),
            max_verifier_workers=int(task_sessions.max_verifier_workers),
            concurrent_tasks=int(self.config.trajectory_runner.max_concurrent_tasks),
            sessions=self.sessions,
            shutdown_timeout=float(self.config.trajectory_runner.shutdown_timeout),
            max_retained_trace_bytes=int(self.config.trajectory_runner.rollout_workers.max_retained_trace_bytes),
            concurrent_training_machine_tasks=None
            if machine_task_limit is None
            else max(1, machine_task_limit // shard.count),
            agents=agents,
            judge_connection=judge,
            task_health_export=export_path if agents is not None else None,
            archive=RolloutArchive(export_path, str(runtime.attempt_id), runtime.get("run_id")),
            preflight=preflight,
            daytona_admission=self.daytona_admission,
        )
