# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute published TaskSpec evaluation corpora and save raw, resumable FineStore results."""

import asyncio
import dataclasses
import json
import logging
import threading
from collections.abc import Awaitable, Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, nullcontext
from functools import partial
from types import MappingProxyType
from typing import Any

from evalrecords.records import (
    DEFAULT_EVALUATION_CONCURRENCY,
    JudgeIdentity,
    TaskEvidence,
    TaskEvidenceSetting,
    scoring_settings,
)
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT, Attempt, AttemptPhase, attempt_from_row
from evalrecords.rollout_results import partial_scores_acceptable
from finestore.eval import (
    ARCHIVE_ROLLOUTS_TABLE,
    ARCHIVE_SAMPLES_TABLE,
    Choice,
    EvalSample,
    EvaluationStore,
    Grading,
    Message,
    SampleKind,
    sample_to_archive_row,
)
from finestore.eval_rollouts import rollout_records_from_sample
from finestore.reader import ReadView
from finestore.schema import arrow_schema
from finestore.store import DataStore, Transaction
from openai import APIError, APIStatusError
from pydantic import BaseModel, ConfigDict, Field
from rigging.secrets import get_secret
from rigging.task_errors import ErrorIdentity, RetryDisposition, exception_identity
from rolloutengine.agents.mini_swe.agent import MiniSweModelFormat
from rolloutengine.agents.pi.agent import AgentKilledBySignalError, ModelAuthenticationError, PiThinkingFormat
from rolloutengine.agents.terminus.tmux_session import TmuxBatchProtocolError, TmuxCommandError, TmuxSessionEndedError
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.core import Harness, UnsupportedTask
from rolloutengine.harness.exact_chat import EXACT_CHAT_HARNESS, ExactChatHarness
from rolloutengine.likelihood import (
    InvalidLikelihoodRequest,
    LikelihoodScore,
    LikelihoodScorer,
    LikelihoodTransportError,
    encode_pair,
)
from rolloutengine.models import (
    GradedRolloutInterrupted,
    Model,
    ModelRequest,
    ModelResponseError,
    ModelTurn,
    OverlappingModelRequest,
    Rollout,
    RolloutLimits,
    RolloutOperation,
    TaskRolloutSpec,
    TokenUsage,
    TraceMode,
)
from rolloutengine.validation import task_machine_reason
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import (
    Backend,
    CommandOutputLost,
    MachineDiskFull,
    MachineOperationFailed,
    MachineTerminated,
    NetworkPolicy,
)
from shellbox.network_observation import capture_network_observations
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.evaluation.corpus import EvaluationCase, EvaluationCorpus, evaluation_protocol, text_prompt
from taskcompendium.evaluation.metrics import likelihood_metrics
from taskcompendium.evaluation.response import completion_text
from taskcompendium.evaluation.selection import (
    SELECTIONS_TABLE,
    EvaluationTokenizer,
    Selection,
    select_cases,
    single_token_flags,
    user_turn_context,
    wire_messages,
)
from taskcompendium.evaluation.spec import (
    CHAT_OPERATIONS,
    AgentEpisode,
    ChatGeneration,
    ChoiceLikelihood,
    ContinuationLikelihood,
    EpisodeAgent,
    EpisodeInputs,
    EvaluationProtocol,
    LikelihoodContext,
    LikelihoodRequest,
    MetricKind,
    MiniSweAgent,
    OpencodeAgent,
    OperationKind,
    PiAgent,
    TextGeneration,
    UnscorableChoice,
)
from taskcompendium.grading_result import GradeResult, GradingFailure, Outcome, judge_provider_unavailable
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    EnvironmentRequirements,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    grader_environment,
    grades_with_judge,
    judge_spec,
)
from taskcompendium.runtime.environment import host_variables
from taskcompendium.submission import conversation_messages
from verifyit.modes.grade_judge import JudgeConnection, judge_grading_time

from marin.inference.structured_output import sanitize_tools

logger = logging.getLogger(__name__)

# Raw evidence and turn metadata key naming the root, run identity and evidence blob of a reused model response.
REUSED_FROM_RUN = "reused_response_from_run"
# Run descriptor key listing, for each run whose responses this root reused, its root and run identity.
RESPONSE_SOURCES = "response_sources"
# Bump when execution semantics change so resume cannot mix terminal grades from different implementations.
EVALUATION_EXECUTION_REVISION = "2026.12.14"


# Time for a judge-graded attempt's grading beyond the time its grader declares.
JUDGE_GRADING_MARGIN = 30.0


def grading_limits(limits: RolloutLimits, task: TaskSpec) -> RolloutLimits:
    """Extend the run's grading deadline, and the attempt deadline with it, to the time a judged grader declares.

    A script grader declares its own timeout; a verifyit judge may make every call its rubric allows.
    """
    judge = judge_spec(task.grader)
    if judge is None or limits.verifier_timeout is None:
        return limits
    grading_time = task.grader.timeout if isinstance(task.grader, ScriptGrader) else judge_grading_time(judge)
    needed = grading_time + JUDGE_GRADING_MARGIN
    extension = needed - limits.verifier_timeout
    if extension <= 0:
        return limits
    attempt = None if limits.attempt_timeout is None else limits.attempt_timeout + extension
    return limits.model_copy(update={"verifier_timeout": needed, "attempt_timeout": attempt})


@dataclasses.dataclass(frozen=True)
class EpisodeBudget:
    """The token budgets of one agent attempt: the agent's context limit, each reply's limit and the served window."""

    max_input_tokens: int
    max_output_tokens: int
    context_window: int


HarnessFactory = Callable[[EpisodeAgent, EpisodeBudget], Harness]
"""Builds the harness an ``AgentEpisode`` declares for one attempt's model budgets."""
NO_HARNESSES: Mapping[str, HarnessFactory] = MappingProxyType({})
# Errors after the harness starts that are known infrastructure failures. Any other error is unexpected: it also fails
# only its attempt, but a pass whose first attempts all fail with it stops the run. Pi's signal kills, terminal failures
# the model did not cause and model authentication failures are infrastructure, as Harbor classifies them. A model
# request that a harness sent while its previous one still ran, as Pi does after its HTTP client gives up on a slow turn,
# is infrastructure too.
RETRYABLE_ERRORS = (
    APIError,
    ModelResponseError,
    OverlappingModelRequest,
    ConnectionError,
    TimeoutError,
    MachineTerminated,
    AgentKilledBySignalError,
    TmuxBatchProtocolError,
    TmuxCommandError,
    TmuxSessionEndedError,
    ModelAuthenticationError,
)


# A pass stops the run when its first this many attempts, or all of a smaller pass's attempts, fail with one unexpected
# error: the same exception type in the same operation.
REPEATED_ERROR_ATTEMPTS = 8


class EvaluationInfrastructureError(RuntimeError):
    """All corpora were processed, but ``failures`` of the pass's ``attempts`` remain eligible for resume.

    ``transient_failures`` counts the failures whose provider classifies them as transient, such as a lost connection,
    and the grades that failed on a judge provider outage (a lost connection, a 429 or a 5xx response).
    """

    def __init__(self, attempts: int, failures: int, transient_failures: int):
        super().__init__(attempts, failures, transient_failures)
        self.attempts = attempts
        self.failures = failures
        self.transient_failures = transient_failures

    def __str__(self) -> str:
        return (
            f"{self.failures} of {self.attempts} evaluation attempts failed, {self.transient_failures} of them "
            "transiently; their raw evidence is saved for resume"
        )


class RepeatedAttemptError(RuntimeError):
    """The first attempts of a pass all failed with the same unexpected error, so later passes would repeat it."""


@dataclasses.dataclass(frozen=True)
class _Scored:
    """An attempt's outcome. For an infrastructure failure: whether it is transient (its provider says so, or its grade
    failed on a judge provider outage), and an unexpected error with the operation it interrupted."""

    outcome: Outcome
    transient: bool = False
    unexpected: tuple[RolloutOperation, Exception] | None = None


@dataclasses.dataclass
class _PassTally:
    """The attempts of one pass, and tracked unexpected errors for the repeated-error stop guard."""

    attempts: int = 0
    failures: int = 0
    transient_failures: int = 0
    first_errors: list[tuple[RolloutOperation, Exception] | None] = dataclasses.field(default_factory=list)

    def add(self, scored: _Scored, *, track_repeated: bool = True) -> None:
        self.attempts += 1
        if scored.outcome is Outcome.INFRA_ERROR:
            self.failures += 1
            self.transient_failures += scored.transient
        if track_repeated and len(self.first_errors) < REPEATED_ERROR_ATTEMPTS:
            self.first_errors.append(scored.unexpected)

    def check_repeated(self) -> None:
        """Raise ``RepeatedAttemptError`` if at least two first attempts all failed with one unexpected error."""
        errors = [error for error in self.first_errors if error is not None]
        if len(errors) < 2 or len(errors) < len(self.first_errors):
            return
        if len({(operation, type(error)) for operation, error in errors}) != 1:
            return
        operation, error = errors[-1]
        raise RepeatedAttemptError(
            f"The first {len(errors)} attempts of this pass all failed with {type(error).__name__} during "
            f"{operation}, so the run stops; their raw evidence is saved. The last: {error}"
        ) from error


# Statuses with which a provider rejects a request's content, as the model relay classifies them.
REJECTED_REQUEST_STATUSES = frozenset({400, 413, 422})


def _permanent_api_error(error: BaseException | None) -> bool:
    return isinstance(error, APIStatusError) and error.status_code < 500 and error.status_code not in (408, 409, 429)


def _rejected_request(error: BaseException | None) -> bool:
    return isinstance(error, APIStatusError) and error.status_code in REJECTED_REQUEST_STATUSES


def _provider_serialization_failed(error: BaseException | None) -> bool:
    """Recognize the vLLM preprocessor exception reported as HTTP 400."""
    return (
        isinstance(error, APIStatusError)
        and error.status_code == 400
        and isinstance(error.body, dict)
        and error.body.get("message") == "cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator' object"
    )


def _verifier_timed_out(grade: GradeResult) -> bool:
    """Whether the verifier outlasted its command timeout or the engine's verifier deadline, which also covers grader
    setup. A grading step's own timeout, such as unpacking the grading archive, is not the agent's failure."""
    return grade.failure in (GradingFailure.GRADER_TIMEOUT, GradingFailure.VERIFIER_DEADLINE)


class RunModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ModelIdentity(RunModel):
    name: str
    revision: str
    tokenizer: str
    tokenizer_revision: str
    trust_remote_code: bool = Field(default=False, exclude_if=lambda value: not value)
    """Whether the tokenizer's repository ships custom code, which loading it must run (Kimi's does)."""
    context_window: int = Field(gt=0)
    serving: dict[str, str]
    chat_template: str | None = Field(default=None, exclude_if=lambda value: value is None)
    """The serving-side chat template override, which user-turn likelihood contexts render with."""


class EvaluationRunConfig(RunModel):
    model: ModelIdentity
    max_tokens: int = Field(gt=0)
    agent_timeout: float | None = Field(default=None, gt=0, exclude_if=lambda value: value is None)
    generation_extra_body: dict[str, Any] = Field(default_factory=dict)
    chat_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)
    thinking_off_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)
    concurrency: int = Field(default=DEFAULT_EVALUATION_CONCURRENCY, gt=0)
    limits: RolloutLimits
    source_limit: int | None = Field(default=None, gt=0)
    source_rows: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    seed: int | None = None
    deployment: ShellboxConfig = ShellboxConfig(order=(Backend.LOCAL,))
    task_machine: MachineRuntimeSpec | None = None
    """Default resources for task machines."""
    verifier_machine: MachineRuntimeSpec | None = None
    judge: JudgeIdentity | None = None
    agent_extra_body: dict[str, Any] = Field(default_factory=dict)
    """The model's request body keys for agents, which replace the protocol's in shell and Terminus requests."""
    pi_thinking_format: PiThinkingFormat | None = None
    """How Pi switches the served model's thinking; Pi episodes require it."""
    mini_swe_model_format: MiniSweModelFormat = Field(
        default=MiniSweModelFormat.OPENAI, exclude_if=lambda value: value is MiniSweModelFormat.OPENAI
    )
    """How mini-swe-agent formats the served model's history."""
    terminus_interleaved_thinking: bool = Field(default=False, exclude_if=lambda value: not value)
    """Whether Terminus keeps each reply's reasoning in the history it resends."""
    task_secrets: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    """Worker variables that task machines may read through ``${NAME}`` templates; the run supplies their values."""
    task_evidence: TaskEvidenceSetting = TaskEvidence.EMBEDDED


def saved_task_fields(task: TaskSpec, mode: TaskEvidence) -> dict[str, Any]:
    """The task fields saved with an attempt; the item always names the task in its corpus."""
    return {"task": task.model_dump(mode="json")} if mode is TaskEvidence.EMBEDDED else {}


def run_identity(run: Mapping[str, Any]) -> str:
    """Identify a stored run descriptor, leaving out what a resume may change.

    Request concurrency and the sources of reused model responses are not part of the identity.
    """
    described = {key: value for key, value in run.items() if key != RESPONSE_SOURCES}
    return canonical_sha256({**described, "config": scoring_settings(run["config"])})


def generation_options(protocol: EvaluationProtocol, config: EvaluationRunConfig, trial: int) -> dict[str, Any]:
    """Resolve benchmark settings and explicit run budgets into transport options."""
    sampling = protocol.sampling
    assert sampling is not None
    extra: dict[str, Any] = {}
    if protocol.operation in CHAT_OPERATIONS and sampling.chat_template_kwargs:
        extra["chat_template_kwargs"] = sampling.chat_template_kwargs
    if sampling.top_k is not None:
        extra["top_k"] = sampling.top_k
    extra.update(config.generation_extra_body)
    options: dict[str, Any] = {
        "max_tokens": min(config.max_tokens, sampling.max_tokens or config.max_tokens),
        "extra_body": extra,
    }
    if sampling.temperature is not None:
        options["temperature"] = sampling.temperature
    if sampling.top_p is not None:
        options["top_p"] = sampling.top_p
    if sampling.stop:
        options["stop"] = list(sampling.stop)
    seed = protocol.trials.seed_for(trial) if config.seed is None else config.seed + trial
    if seed is not None:
        options["seed"] = seed
    return options


def served_chat_template_kwargs(
    protocol_kwargs: Mapping[str, bool | str],
    model_kwargs: Mapping[str, bool | str],
    thinking_off_kwargs: Mapping[str, bool | str],
) -> dict[str, bool | str]:
    """The chat template arguments a request sends: the model's, then the protocol's, with the model's own
    thinking-off arguments in place of a protocol's ``enable_thinking: False``."""
    kwargs = {**model_kwargs, **protocol_kwargs}
    if protocol_kwargs.get("enable_thinking") is False and thinking_off_kwargs:
        kwargs.pop("enable_thinking", None)
        kwargs.update(thinking_off_kwargs)
    return kwargs


def effective_protocol(protocol: EvaluationProtocol, config: EvaluationRunConfig) -> EvaluationProtocol:
    """Use the same resolved chat policy for context admission and generation."""
    sampling = protocol.sampling
    if sampling is None or protocol.operation not in CHAT_OPERATIONS:
        return protocol
    kwargs = served_chat_template_kwargs(
        sampling.chat_template_kwargs, config.chat_template_kwargs, config.thinking_off_template_kwargs
    )
    return protocol.model_copy(update={"sampling": sampling.model_copy(update={"chat_template_kwargs": kwargs})})


def _sample(
    case: EvaluationCase, protocol: EvaluationProtocol, task: TaskSpec, rollout: Rollout, grade: GradeResult
) -> EvalSample:
    output = ""
    if rollout.conversations and rollout.conversations[-1].steps:
        turn = rollout.conversations[-1].steps[-1].turn
        output = completion_text(turn.metadata.get("evaluation_raw_message", turn.message), turn.stop_reason, "combine")
    detail = grade.detail or {}
    extracted = detail.get("extracted")
    metrics = detail.get("metrics", {})
    if not metrics and grade.reward is not None and grade.status in (Outcome.GRADED, Outcome.SUBMISSION_FAILURE):
        if len(protocol.metrics) == 1:
            metrics = {protocol.primary_metric: grade.reward}
        elif grade.status is Outcome.GRADED:
            raise ValueError(f"Multi-metric grader must return its named metrics: {protocol.benchmark}")
        # Submission extraction can fail before source component metrics exist.
        # Keep its terminal grade and evidence without inventing those scores.
    prompt_messages = None
    if not isinstance(case.item.operation, TextGeneration):
        prompt_messages = []
        for message in conversation_messages(task.context.events):
            content = message["content"]
            if isinstance(content, list):
                content = "".join(block.get("text", "[Image attached]") for block in content)
            prompt_messages.append(Message(**{**message, "content": content}))
    return EvalSample(
        task=protocol.benchmark,
        doc_id=task.id,
        kind=SampleKind.GENERATION,
        prompt_text=text_prompt(task) if isinstance(case.item.operation, TextGeneration) else None,
        prompt_messages=prompt_messages,
        output=output,
        extracted=(
            extracted if isinstance(extracted, str) or extracted is None else json.dumps(extracted, allow_nan=False)
        ),
        grading=Grading(
            method="taskcompendium:" + task.grader.kind,
            metric=protocol.primary_metric,
            score=grade.reward,
            passed=grade.passed,
            detail=json.dumps(dataclasses.asdict(grade), allow_nan=False),
        ),
        metrics=metrics,
        correct=(
            grade.reward == 1
            if grade.reward is not None
            and next(metric.kind for metric in protocol.metrics if metric.name == protocol.primary_metric)
            == MetricKind.BINARY
            else None
        ),
        doc=json.dumps({"source": case.item.source_row, "groups": case.item.groups}),
    )


def _attempt_key(dataset: str, source_row: str, trial: int) -> tuple[str, str, int]:
    return dataset, source_row, trial


def _completed_turn(raw: Mapping[str, Any]) -> ModelTurn | None:
    """The model turn of a single-turn generation attempt that failed, if at all, only while grading."""
    failure = None if raw["failure"] is None else ErrorIdentity.model_validate(raw["failure"])
    if failure is not None and failure.operation != RolloutOperation.GRADE:
        return None
    conversations = raw["conversations"]
    if len(conversations) != 1 or len(conversations[0]["steps"]) != 1:
        return None
    turn = conversations[0]["steps"][0]["turn"]
    usage = turn["usage"]
    return ModelTurn(
        message=turn["message"],
        prompt_token_ids=tuple(turn["prompt_token_ids"]),
        response_token_ids=tuple(turn["response_token_ids"]),
        logprobs=tuple(turn["logprobs"]) if turn["logprobs"] is not None else None,
        stop_reason=turn["stop_reason"],
        text=turn["text"],
        metadata=turn["metadata"],
        usage=TokenUsage(**usage) if usage is not None else None,
    )


def _grading_retry_turn(reader: ReadView, old: Attempt | None) -> ModelTurn | None:
    """Reuse one completed generation when its verifier, rather than the model, failed."""
    if old is None or old.phase is not AttemptPhase.FINISHED or old.outcome is not Outcome.INFRA_ERROR:
        return None
    assert old.result_blob is not None
    saved = reader.read_blob(old.result_blob)
    assert saved is not None
    raw = json.loads(saved)
    if raw["failure"] is None and raw["grade"]["status"] not in (Outcome.INFRA_ERROR, Outcome.UNAVAILABLE):
        return None
    return _completed_turn(raw)


@dataclasses.dataclass(frozen=True)
class ResponseSource:
    """A run whose stored model responses another run reused."""

    root: str
    run: str
    """The run identity of the source."""


class _StoredResponses:
    """Completed model responses that another run of the same model stored, by benchmark, source row and trial."""

    def __init__(self, root: str, benchmarks: Collection[str], model: ModelIdentity):
        self._reader = ReadView(root)
        saved = self._reader.read_blob(RUN_OBJECT)
        if saved is None:
            raise ValueError(f"No evaluation run is stored in {root}")
        run = json.loads(saved)
        if run["config"]["model"] != model.model_dump(mode="json"):
            raise ValueError(f"Reused model responses require the same model identity as {root}")
        if run["driver_revision"] != EVALUATION_EXECUTION_REVISION:
            raise ValueError(
                f"Reused model responses require execution revision {EVALUATION_EXECUTION_REVISION}; "
                f"{root} stored {run['driver_revision']}"
            )
        self.source = ResponseSource(root, run_identity(run))
        datasets: dict[str, str] = {}
        for entry in run["datasets"]:
            benchmark = entry["protocol"]["benchmark"]
            if benchmark in benchmarks:
                if benchmark in datasets.values():
                    raise ValueError(f"{root} holds more than one {benchmark} corpus")
                datasets[entry["dataset"]] = benchmark
        for benchmark in sorted(set(benchmarks) - set(datasets.values())):
            logger.warning("%s stored no %s responses to reuse", root, benchmark)
        self._attempts: dict[tuple[str, str, int], list[Attempt]] = {}
        for row in self._reader.iter_rows(ATTEMPTS_TABLE):
            attempt = attempt_from_row(row)
            if attempt.phase is AttemptPhase.FINISHED and attempt.dataset in datasets:
                key = (datasets[attempt.dataset], attempt.source_row, attempt.trial)
                self._attempts.setdefault(key, []).append(attempt)

    def response(self, benchmark: str, source_row: str, trial: int) -> tuple[dict[str, str], ModelTurn] | None:
        """The latest completed model response of that attempt, with the run and evidence blob it came from."""
        for attempt in sorted(self._attempts.get((benchmark, source_row, trial), ()), key=lambda old: -old.retry):
            assert attempt.result_blob is not None
            saved = self._reader.read_blob(attempt.result_blob)
            assert saved is not None
            raw = json.loads(saved)
            turn = _completed_turn(raw) if "conversations" in raw else None
            if turn is not None:
                provenance = {"root": self.source.root, "run": self.source.run, "result_blob": attempt.result_blob}
                return provenance, turn
        return None


def _response_sources(
    previous_run: Mapping[str, Any] | None, responses: _StoredResponses | None
) -> list[dict[str, str]]:
    """The sources a result root has reused: those its run descriptor lists, then this invocation's."""
    sources = list(previous_run.get(RESPONSE_SOURCES, ())) if previous_run is not None else []
    if responses is not None and (source := dataclasses.asdict(responses.source)) not in sources:
        sources.append(source)
    return sources


async def _saved_model_turn(_request: ModelRequest, turn: ModelTurn) -> ModelTurn:
    return turn


async def _stored_or_model_turn(
    request: ModelRequest, *, stored: ModelTurn, source: dict[str, str], model: Model
) -> ModelTurn:
    """Return the stored model response if this attempt sends the request that produced it, else ask the model."""
    metadata = dict(stored.metadata)
    raw_message = metadata.pop("evaluation_raw_message", None)
    recorded = metadata.pop("evaluation_request", None)
    if raw_message is None or recorded is None:
        return await model(request)
    if canonical_sha256(recorded) != canonical_sha256(dataclasses.asdict(request)):
        return await model(request)
    if metadata.get("reasoning"):
        # Restore the transport's message: generation_turn copied metadata["reasoning"] into the raw message.
        raw_message = {key: value for key, value in raw_message.items() if key != "reasoning"}
    return dataclasses.replace(stored, message=raw_message, metadata={**metadata, REUSED_FROM_RUN: source})


async def generation_turn(
    request: ModelRequest, *, model: Model, operation: ChatGeneration | TextGeneration
) -> ModelTurn:
    """Keep raw channels and wire messages while selecting the source's grading text."""
    if isinstance(operation, ChatGeneration):
        options = dict(request.options)
        if operation.response_selection == "provider_response":
            extra = dict(options.get("extra_body", {}))
            if any(part.get("tools") or part.get("functions") for part in (options, extra)):
                raise ValueError("Provider-response evaluation does not permit tools")
            # Explicit null is accepted by vLLM, which rejects an empty tools array.
            options["tools"] = None
            options["tool_choice"] = "none"
            options["extra_body"] = {**extra, "tools": None, "tool_choice": "none"}
        request = dataclasses.replace(
            request, messages=tuple(wire_messages(request.messages, operation)), options=options
        )
    turn = await model(request)
    raw_message = dict(turn.message)
    if reasoning := turn.metadata.get("reasoning"):
        raw_message["reasoning"] = reasoning
    selection = operation.response_selection if isinstance(operation, ChatGeneration) else "combine"
    if refusal := turn.metadata.get("refusal"):
        raw_message["refusal"] = refusal
    graded_message = raw_message
    if selection != "provider_response" and isinstance(operation, ChatGeneration):
        # Reasoning parsers leave the template's think/answer separator (`</think>\n\n`) at the start of the content.
        graded_message = {**raw_message, "content": (raw_message.get("content") or "").lstrip("\n")}
    content = completion_text(graded_message, turn.stop_reason, selection)
    return dataclasses.replace(
        turn,
        message=(
            {"role": "assistant", "content": content}
            if selection == "provider_response"
            else {**turn.message, "content": content}
        ),
        text=content,
        metadata={
            **turn.metadata,
            "evaluation_raw_message": raw_message,
            "evaluation_request": dataclasses.asdict(request),
        },
    )


async def episode_turn(request: ModelRequest, *, model: Model, options: Mapping[str, Any]) -> ModelTurn:
    """Apply the protocol's sampling to a harness request, keeping the harness's tools and extra body keys.

    The protocol's ``max_tokens`` caps the output limit the harness asks for, such as a summary's reserved budget.
    """
    extra_body = {**request.options.get("extra_body", {}), **options["extra_body"]}
    merged = {**request.options, **options, "extra_body": extra_body}
    if (requested := request.options.get("max_tokens")) is not None:
        merged["max_tokens"] = min(requested, options["max_tokens"])
    if isinstance(merged.get("tools"), list):
        # A task's own tool schema may carry a ``format`` the grammar backend cannot compile, which fails
        # the whole request with HTTP 400 before any attempt runs.
        merged["tools"] = sanitize_tools(merged["tools"])
    return await model(dataclasses.replace(request, options=merged))


async def agent_extra_body_turn(request: ModelRequest, *, model: Model, extra_body: Mapping[str, Any]) -> ModelTurn:
    """Merge default sampling and ``extra_body`` keys into an agent request without overriding explicit settings."""
    options = dict(request.options)
    remaining_extra: dict[str, Any] = {}
    for key, value in extra_body.items():
        if key in ("temperature", "top_p"):
            if options.get(key) is None or (key == "temperature" and options.get(key) == 0):
                options[key] = value
        else:
            remaining_extra[key] = value
    if remaining_extra:
        merged_extra = {**remaining_extra, **options.get("extra_body", {})}
        merged_extra = {key: value for key, value in merged_extra.items() if key not in options}
        if merged_extra:
            options["extra_body"] = merged_extra
    return await model(dataclasses.replace(request, options=options))


def episode_runtime(
    runtime: MachineRuntimeSpec, inputs: EpisodeInputs, requirements: EnvironmentRequirements
) -> MachineRuntimeSpec:
    """Apply episode network and resource defaults to the task runtime."""
    return runtime.model_copy(
        update={
            "network": requirements.network or inputs.network or runtime.network,
            "cpus": runtime.cpus if inputs.cpus is None else inputs.cpus,
            "memory_mb": runtime.memory_mb if inputs.memory_mb is None else inputs.memory_mb,
            "storage_mb": runtime.storage_mb if inputs.storage_mb is None else inputs.storage_mb,
            "gpus": inputs.gpus,
        }
    )


def grader_runtime(
    runtime: MachineRuntimeSpec | None, environment: EnvironmentRequirements, task_machine: MachineRuntimeSpec | None
) -> MachineRuntimeSpec | None:
    """Set verifier runtime defaults, which the verifier's declared resource requirements can override."""
    if runtime is None:
        return None
    network = environment.network
    if network is None and "network" in environment.capabilities:
        network = NetworkPolicy.ALLOW
    update: dict[str, object] = {} if network is None else {"network": network}
    if task_machine is not None:
        update |= task_machine.model_dump(include={"cpus", "memory_mb", "storage_mb"}, exclude_none=True)
    return runtime.model_copy(update=update)


def episode_limits(config: EvaluationRunConfig, operation: AgentEpisode, inputs: EpisodeInputs) -> RolloutLimits:
    """Apply the run's model-turn allowance and agent clock cap to the task's limits."""
    limits = operation.limits_for(inputs)
    overrides = limits.model_dump()
    run_timeout = config.limits.model_turn_timeout
    if limits.model_turn_timeout is not None and run_timeout is not None:
        overrides["model_turn_timeout"] = max(limits.model_turn_timeout, run_timeout)
    if config.agent_timeout is not None:
        overrides["total_turn_timeout"] = min(limits.total_turn_timeout or config.agent_timeout, config.agent_timeout)
    return config.limits.model_copy(update=overrides)


@dataclasses.dataclass(frozen=True)
class _QueuedWrite:
    write: Callable[[Transaction], object]
    durable: asyncio.Future[None]


@dataclasses.dataclass(frozen=True)
class _EvaluationWriter:
    """Commit durable writes on one thread while model calls and sandbox commands keep running.

    Each caller returns once its own write is durable, and every queued write commits before the executor shuts down.
    """

    store: DataStore
    executor: ThreadPoolExecutor
    queued: list[_QueuedWrite] = dataclasses.field(default_factory=list, init=False)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock, init=False)

    async def commit(self, write: Callable[[Transaction], object]) -> None:
        loop = asyncio.get_running_loop()
        queued = _QueuedWrite(write, loop.create_future())
        with self.lock:
            self.queued.append(queued)
        # Each write submits a drain, so the executor's shutdown commits every queued write.
        self.executor.submit(self._drain, loop)
        await _await_durable(queued.durable)

    def _drain(self, loop: asyncio.AbstractEventLoop) -> None:
        # Writes queued while the thread was busy share one transaction and its object-store round trips.
        with self.lock:
            batch = self.queued[:]
            self.queued.clear()
        if batch:
            self._commit_batch(batch, loop)

    def _commit_batch(self, batch: list[_QueuedWrite], loop: asyncio.AbstractEventLoop) -> None:
        try:
            # A single write may hold an agent episode's evidence, which can exceed a batch's byte limit.
            with self.store.transaction() if len(batch) > 1 else self.store.unbounded_transaction() as transaction:
                for queued in batch:
                    queued.write(transaction)
        except Exception as error:
            if len(batch) > 1:
                # A failed transaction publishes nothing; halving isolates the failing write from the rest.
                middle = len(batch) // 2
                self._commit_batch(batch[:middle], loop)
                self._commit_batch(batch[middle:], loop)
            else:
                loop.call_soon_threadsafe(_resolve, batch[0].durable, error)
            return
        for queued in batch:
            loop.call_soon_threadsafe(_resolve, queued.durable, None)

    async def append_rows(self, table: str, rows: list[dict]) -> None:
        await self.commit(lambda transaction: transaction.table(table).extend(rows))

    async def seal(self) -> None:
        await _await_durable(asyncio.get_running_loop().run_in_executor(self.executor, self.store.seal))


def _resolve(durable: asyncio.Future[None], error: Exception | None) -> None:
    if durable.done():
        return
    if error is None:
        durable.set_result(None)
    else:
        durable.set_exception(error)


async def _await_durable(pending: asyncio.Future[object]) -> None:
    try:
        await asyncio.shield(pending)
    except asyncio.CancelledError:
        # A queued write can carry terminal evidence from a completed attempt.
        await asyncio.shield(pending)
        raise


async def _save_attempt(
    writer: _EvaluationWriter,
    attempt: Attempt,
    sample: EvalSample,
    raw: dict,
    outcome: Outcome,
    error: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    stop_reason: str | None,
) -> None:
    trial_id = f"{attempt.dataset}/{attempt.trial}/{attempt.retry}"
    blob = f"evaluation/attempts/{canonical_sha256(attempt.model_dump(mode='json'))}.json"
    terminal = attempt.model_copy(
        update={
            "phase": AttemptPhase.FINISHED,
            "outcome": outcome,
            "error": error,
            "result_blob": blob,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "stop_reason": stop_reason,
        }
    )

    def write(transaction: Transaction) -> None:
        transaction.table(ATTEMPTS_TABLE).add(terminal.model_dump(mode="json"))
        transaction.table(ARCHIVE_SAMPLES_TABLE).add(sample_to_archive_row(sample, trial_id=trial_id))
        for record in rollout_records_from_sample(sample, trial_id=trial_id):
            transaction.table(ARCHIVE_ROLLOUTS_TABLE).add(record.model_dump(mode="json"))
        transaction.write_object(blob, json.dumps(raw, allow_nan=False).encode())

    await writer.commit(write)


async def _score_likelihood(
    case: EvaluationCase,
    protocol: EvaluationProtocol,
    scorer: LikelihoodScorer,
    writer: _EvaluationWriter,
    attempt: Attempt,
    timeout: float | None,
    evidence: TaskEvidence,
    tokenizer: EvaluationTokenizer | None,
    chat_template_kwargs: Mapping[str, bool | str],
    chat_template: str | None,
) -> _Scored:
    operation = case.item.operation
    assert isinstance(operation, ChoiceLikelihood | ContinuationLikelihood)
    requests = operation.requests if isinstance(operation, ChoiceLikelihood) else (operation.request,)
    user_turn = isinstance(operation, ChoiceLikelihood) and operation.context_format is LikelihoodContext.USER_TURN
    contexts = _likelihood_contexts(requests, user_turn, tokenizer, chat_template_kwargs, chat_template)
    single_token = single_token_flags(operation, tokenizer) if isinstance(operation, ChoiceLikelihood) else None
    results = []
    failure_evidence = None
    permanent_error = None
    outcome = Outcome.GRADED
    error = None
    transient = False
    try:
        if isinstance(operation, ChoiceLikelihood):
            # Reject an unscorable pooled group before sending any request.
            operation.scored_terms(single_token)
            _check_pooled_tokens(operation, contexts, tokenizer, single_token)
        async with asyncio.timeout(timeout):
            for context, request in zip(contexts, requests, strict=True):
                results.append(await scorer(context, request.continuation, seed=attempt.seed))
    except (InvalidLikelihoodRequest, UnscorableChoice) as failure:
        outcome = Outcome.INVALID_TASK
        error = str(failure)
    except (APIError, LikelihoodTransportError, TimeoutError) as failure:
        # Preserve partial endpoint evidence and retry the same logical attempt on resume.
        outcome = Outcome.INFRA_ERROR
        error = f"{type(failure).__name__}: {failure}"
        transient = exception_identity(failure).retry_disposition is RetryDisposition.TRANSIENT
        if isinstance(failure, LikelihoodTransportError):
            failure_evidence = failure.evidence
        elif isinstance(failure, APIError):
            failure_evidence = {"provider_error": failure.body}
        if _permanent_api_error(failure):
            permanent_error = failure
    metrics = (
        likelihood_metrics(
            operation,
            tuple(result.loglikelihood for result in results),
            protocol,
            is_greedy=tuple(result.is_greedy for result in results),
            single_token=single_token,
        )
        if outcome is Outcome.GRADED
        else {}
    )
    primary = metrics.get(protocol.primary_metric)
    complete = outcome is Outcome.GRADED and len(results) == len(requests)
    choice_scores = (
        operation.choice_scores(tuple(result.loglikelihood for result in results), single_token)
        if isinstance(operation, ChoiceLikelihood) and complete
        else None
    )
    raw = {
        **saved_task_fields(case.task, evidence),
        "item": case.item.model_dump(mode="json"),
        "scores": [dataclasses.asdict(result) for result in results],
        "choice_scores": choice_scores,
        "rendered_contexts": list(contexts) if user_turn else None,
        "outcome": outcome,
        "error": error,
        "failure_evidence": failure_evidence,
    }
    sample = EvalSample(
        task=protocol.benchmark,
        doc_id=case.task.id,
        kind=SampleKind.MULTIPLE_CHOICE if isinstance(operation, ChoiceLikelihood) else SampleKind.GENERATION,
        prompt_text=contexts[0],
        choices=(
            [
                Choice(
                    label=str(index),
                    text=choice,
                    loglikelihood=_choice_loglikelihood(operation, results, choice_scores, index),
                    is_greedy=(results[index].is_greedy if not operation.terms and index < len(results) else None),
                )
                for index, choice in enumerate(operation.choices)
            ]
            if isinstance(operation, ChoiceLikelihood)
            else None
        ),
        model_choice=(
            max(range(len(choice_scores)), key=choice_scores.__getitem__) if choice_scores is not None else None
        ),
        target_choice=operation.gold[0] if isinstance(operation, ChoiceLikelihood) else None,
        target_text=operation.request.continuation if isinstance(operation, ContinuationLikelihood) else None,
        grading=Grading(
            method="taskcompendium:likelihood",
            metric=protocol.primary_metric,
            score=primary,
            detail=json.dumps(raw["scores"], allow_nan=False),
        ),
        metrics=metrics,
        doc=json.dumps({"source": case.item.source_row, "groups": case.item.groups}),
    )
    usage = [result.usage for result in results]
    known_usage = outcome is Outcome.GRADED and all(value is not None for value in usage)
    await _save_attempt(
        writer,
        attempt,
        sample,
        raw,
        outcome,
        error,
        sum(value.prompt_tokens for value in usage if value is not None) if known_usage else None,
        sum(value.completion_tokens for value in usage if value is not None) if known_usage else None,
        stop_reason=None,
    )
    if permanent_error is not None:
        raise permanent_error
    return _Scored(outcome, transient)


def _likelihood_contexts(
    requests: tuple[LikelihoodRequest, ...],
    user_turn: bool,
    tokenizer: EvaluationTokenizer | None,
    chat_template_kwargs: Mapping[str, bool | str],
    chat_template: str | None,
) -> tuple[str, ...]:
    """The contexts sent to the scorer: verbatim, or each rendered as a user turn with the served chat template."""
    if not user_turn:
        return tuple(request.context for request in requests)
    if tokenizer is None:
        raise ValueError("User-turn likelihood contexts require the run's pinned tokenizer")
    return tuple(
        user_turn_context(tokenizer, request.context, chat_template_kwargs, chat_template) for request in requests
    )


def _check_pooled_tokens(
    operation: ChoiceLikelihood,
    contexts: tuple[str, ...],
    tokenizer: EvaluationTokenizer | None,
    single_token: tuple[bool, ...] | None,
) -> None:
    """Require each pooled single-token alternative to end its scored continuation with that same token.

    A tokenizer that normalizes standalone text, such as SentencePiece's dummy prefix, can encode a spelling
    alone as one token and differently after the context, so the scorer would compare another token.
    """
    if single_token is None:
        return
    assert tokenizer is not None
    for index in operation.pooled_requests():
        if not single_token[index]:
            continue
        request = operation.requests[index]
        (alone,) = tokenizer.encode(request.continuation, add_special_tokens=False)
        # The prefix token only fills an empty context, which a pooled request never scores without.
        _, scored = encode_pair(tokenizer, contexts[index], request.continuation, prefix_token_id=0, bos_token_id=None)
        if not scored or scored[-1] != alone:
            raise UnscorableChoice(
                f"Pooled continuation {request.continuation!r} tokenizes differently after its context"
            )


def _choice_loglikelihood(
    operation: ChoiceLikelihood,
    results: list[LikelihoodScore],
    choice_scores: tuple[float, ...] | None,
    index: int,
) -> float | None:
    """A choice's folded score, or its own request's score while an untermed attempt is partial."""
    if choice_scores is not None:
        return choice_scores[index]
    if operation.terms or index >= len(results):
        return None
    return results[index].loglikelihood


async def _score_rollout(
    case: EvaluationCase,
    protocol: EvaluationProtocol,
    config: EvaluationRunConfig,
    model: Model,
    writer: _EvaluationWriter,
    attempt: Attempt,
    max_tokens: int,
    *,
    machines: ShellboxContext,
    harnesses: Mapping[str, HarnessFactory],
    task_secrets: Mapping[str, str],
    judge_connection: JudgeConnection | None,
    retry_turn: ModelTurn | None,
    stored: tuple[dict[str, str], ModelTurn] | None,
) -> _Scored:
    task = case.task
    options = generation_options(protocol, config, attempt.trial)
    options["max_tokens"] = max_tokens
    operation = case.item.operation
    if isinstance(operation, AgentEpisode):
        assert case.item.episode is not None and config.task_machine is not None
        harness = operation.harness.kind
        runner = _episode_harness(operation, harnesses, config.model.context_window, max_tokens)
        task_machine = episode_runtime(config.task_machine, case.item.episode, task.environment_requirements)
        limits = episode_limits(config, operation, case.item.episode)
        # Pi, OpenCode and mini-swe-agent send their own sampling and output limit, and Pi its thinking switch, as
        # they do under Harbor. OpenCode has no thinking-effort switch of its own, so model-required agent_extra_body
        # defaults (such as reasoning_effort) still apply. Other agents also send the protocol's sampling and body.
        agent_options = {**options, "extra_body": {**options["extra_body"], **config.agent_extra_body}}
        if isinstance(operation.harness, OpencodeAgent | PiAgent):
            policy_model = (
                partial(agent_extra_body_turn, model=model, extra_body=config.agent_extra_body)
                if config.agent_extra_body
                else model
            )
        elif isinstance(operation.harness, MiniSweAgent):
            policy_model = model
        else:
            policy_model = partial(episode_turn, model=model, options=agent_options)
    else:
        assert isinstance(operation, ChatGeneration | TextGeneration)
        harness = EXACT_CHAT_HARNESS
        runner = ExactChatHarness(options)
        # A mixed run's task machine serves only the generation tasks that need one.
        task_machine = config.task_machine if task_machine_reason(task) is not None else None
        limits = config.limits
        transport = (
            model if stored is None else partial(_stored_or_model_turn, stored=stored[1], source=stored[0], model=model)
        )
        policy_model = (
            partial(_saved_model_turn, turn=retry_turn)
            if retry_turn is not None
            else partial(generation_turn, model=transport, operation=operation)
        )
    engine = RolloutEngine(machines, {harness: runner}, host_environment=task_secrets)
    # A host judge grades without a machine; an agent-machine grader uses the task machine and its network.
    grader_build = (
        None
        if isinstance(task.grader, VerifyitGrader) and grades_with_judge(task.grader)
        else grader_environment(task.grader)
    )
    verifier = None if grader_build is None else grader_runtime(config.verifier_machine, grader_build, task_machine)
    spec = TaskRolloutSpec(
        task=task,
        harness=harness,
        task_machine=task_machine,
        verifier_machine=verifier,
        judge_connection=judge_connection,
        limits=grading_limits(limits, task),
        trace=TraceMode.MESSAGES,
    )

    failure_evidence = None
    permanent_error = None
    unexpected = None
    unsupported = False
    # Harbor scores a trial whose agent fills its machine's disk or removes what its commands need as a failed attempt,
    # and a trial whose verifier, which runs what the agent left, outlasts its timeout.
    failed_attempt = False
    # Harbor runs the verifier after a classified agent failure, such as a nonzero agent exit or a provider's context
    # rejection. The engine grades the turns before a failed model request, and when the provider rejected a later
    # request's content, that grade stands.
    graded_after_rejection = False
    verifier_ran = True
    attempt_id = f"{attempt.dataset}/{attempt.task_id}/{attempt.trial}/{attempt.retry}"
    try:
        with capture_network_observations(attempt_id) as network_observations:
            result = await engine.run_task(spec, policy_model)
        rollout, grade = result.rollout, result.grade
        if isinstance(task.grader, NoGrader):
            # A task that declares no grader has nothing to score: its rollout is complete when the harness ends.
            grade = dataclasses.replace(grade, status=Outcome.GRADED, reward=None, error=None)
    except UnsupportedTask as error:
        # The harness rejected the task before any machine started.
        rollout = Rollout("", (), "error")
        grade = GradeResult(Outcome.INVALID_TASK, None, f"The harness cannot run this task: {error}")
        unsupported = True
    except GradedRolloutInterrupted as error:
        rollout, grade = error.rollout, error.grade
        cause = error.__cause__
        if isinstance(cause, ModelResponseError):
            failure_evidence = {"response": cause.response, "response_json": cause.response_json}
        elif isinstance(cause, APIError):
            failure_evidence = {"provider_error": cause.body}
        provider_serialization_failed = _provider_serialization_failed(cause)
        graded_after_rejection = (
            isinstance(operation, AgentEpisode)
            and not provider_serialization_failed
            and _rejected_request(cause)
            and any(conversation.steps for conversation in rollout.conversations)
        )
        verifier_ran = graded_after_rejection or error.operation is RolloutOperation.GRADE
        if provider_serialization_failed:
            grade = GradeResult(Outcome.INFRA_ERROR, None, "The model endpoint could not serialize the request")
        elif isinstance(cause, MachineDiskFull | CommandOutputLost) and error.operation is not RolloutOperation.START:
            failed_attempt = True
            grade = GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, f"The task machine failed during the episode: {cause}")
        elif isinstance(cause, UnsupportedTask):
            grade = GradeResult(Outcome.INVALID_TASK, None, f"The harness cannot run this task: {cause}")
            unsupported = True
        # A rejection of an episode's first request is a configuration error that every attempt would meet, and
        # authentication and not-found errors are the provider's, so they stop the run. Machine creation, setup and
        # backend failures before the harness starts are retryable infrastructure; another unexpected error is
        # retried, and stops the run only when a pass's first attempts all repeat it.
        elif (
            not graded_after_rejection and isinstance(cause, Exception) and error.operation is not RolloutOperation.START
        ):
            if _permanent_api_error(cause):
                permanent_error = cause
            elif not isinstance(cause, RETRYABLE_ERRORS) and not (
                isinstance(cause, MachineOperationFailed)
                and cause.failure is not None
                and cause.failure.retry_disposition is RetryDisposition.TRANSIENT
            ):
                unexpected = (error.operation, cause)
    # A grading step's own timeout, or a machine lost during grading, stays infrastructure.
    if isinstance(operation, AgentEpisode) and verifier_ran and _verifier_timed_out(grade):
        failed_attempt = True
        grade = dataclasses.replace(grade, status=Outcome.SUBMISSION_FAILURE, reward=0.0)
    interrupted = rollout.failure is not None and not graded_after_rejection
    if failed_attempt:
        outcome = Outcome.SUBMISSION_FAILURE
    elif unsupported:
        outcome = Outcome.INVALID_TASK
    elif interrupted or grade.status in (Outcome.INFRA_ERROR, Outcome.UNAVAILABLE):
        outcome = Outcome.INFRA_ERROR
    else:
        outcome = grade.status
    sample = _sample(case, protocol, task, rollout, grade)
    turns = [step.turn for conversation in rollout.conversations for step in conversation.steps]
    reused_from_run = next((turn.metadata[REUSED_FROM_RUN] for turn in turns if REUSED_FROM_RUN in turn.metadata), None)
    raw = {
        **saved_task_fields(task, config.task_evidence),
        "item": case.item.model_dump(mode="json"),
        "grade": dataclasses.asdict(grade),
        "conversations": [dataclasses.asdict(conversation) for conversation in rollout.conversations],
        "rollout_metrics": rollout.metrics,
        "sandbox_network": [dataclasses.asdict(observation) for observation in network_observations],
        "stop_reason": rollout.stop_reason,
        "failure": rollout.failure.model_dump(mode="json") if rollout.failure else None,
        "failure_evidence": failure_evidence,
        "options": options,
        "limits": limits.model_dump(mode="json"),
        "reused_response_from_retry": attempt.retry - 1 if retry_turn is not None else None,
        REUSED_FROM_RUN: reused_from_run,
    }
    prompt_tokens = (
        sum(turn.usage.prompt_tokens if turn.usage else len(turn.prompt_token_ids) for turn in turns) if turns else None
    )
    completion_tokens = (
        sum(turn.usage.completion_tokens if turn.usage else len(turn.response_token_ids) for turn in turns)
        if turns
        else None
    )
    await _save_attempt(
        writer,
        attempt,
        sample,
        raw,
        outcome,
        grade.error,
        prompt_tokens,
        completion_tokens,
        stop_reason=rollout.stop_reason,
    )
    if permanent_error is not None:
        raise permanent_error
    if outcome is not Outcome.INFRA_ERROR:
        return _Scored(outcome)
    transient = (
        rollout.failure.retry_disposition is RetryDisposition.TRANSIENT
        if rollout.failure is not None
        else judge_provider_unavailable(grade.detail)
    )
    return _Scored(outcome, transient, unexpected)


def _latest_attempts(reader: ReadView) -> dict[tuple[str, str, int], Attempt]:
    latest: dict[tuple[str, str, int], Attempt] = {}
    for row in reader.iter_rows(ATTEMPTS_TABLE):
        attempt = attempt_from_row(row)
        key = _attempt_key(attempt.dataset, attempt.source_row, attempt.trial)
        old = latest.get(key)
        if old is None or (attempt.retry, attempt.phase == AttemptPhase.FINISHED) > (
            old.retry,
            old.phase == AttemptPhase.FINISHED,
        ):
            latest[key] = attempt
    return latest


def _episode_harness(
    operation: AgentEpisode, harnesses: Mapping[str, HarnessFactory], context_window: int, max_tokens: int
) -> Harness:
    budget = EpisodeBudget(min(operation.max_input_tokens or context_window, context_window), max_tokens, context_window)
    return harnesses[operation.harness.kind](operation.harness, budget)


def _validate_judge(task: TaskSpec, identity: JudgeIdentity | None) -> None:
    if not grades_with_judge(task.grader):
        return
    if identity is None:
        raise ValueError(f"Judged task requires an explicit judge identity and connection: {task.id}")
    judge = judge_spec(task.grader)
    assert judge is not None
    alias = judge.model.strip() or (identity.default_model or "").strip()
    if not alias or not identity.models.get(alias, "").strip():
        raise ValueError(f"Judge model has no recorded immutable revision: {alias!r} ({task.id})")


def _validate_task_secrets(task: TaskSpec, supplied: tuple[str, ...]) -> None:
    """Reject task templates that request an undeclared secret."""
    unsupplied = host_variables(task.environment_requirements.environment_variables) - set(supplied)
    if unsupplied:
        raise ValueError(f"Task machine reads host variables the run does not supply: {sorted(unsupplied)} ({task.id})")


TrialScope = Callable[[str], AbstractAsyncContextManager[None]]
TrialWork = tuple[EvaluationCase, EvaluationProtocol, Selection, int, int, ModelTurn | None]


async def run_evaluation(
    datasets: tuple[str, ...],
    output: str,
    config: EvaluationRunConfig,
    model: Model,
    *,
    machines: ShellboxContext,
    harnesses: Mapping[str, HarnessFactory] = NO_HARNESSES,
    tokenizer: EvaluationTokenizer | None = None,
    judge_connection: JudgeConnection | None = None,
    completion_model: Model | None = None,
    likelihood: LikelihoodScorer | None = None,
    reuse_from: str | None = None,
    final_pass: bool = False,
    max_infra_failure_fraction: float = 0.0,
    report_pending_trials: Callable[[int], Awaitable[None]] | None = None,
    trial_scope: TrialScope | None = None,
) -> None:
    """Stream selected source rows through RolloutEngine; resume without resampling completed trials.

    Every physical attempt has an append-only start and finish. Its sample, terminal state and raw
    evidence commit together. Infrastructure failures remain retryable on a later invocation with the
    same run identity and seed, unless ``final_pass`` is true and remaining failures stay within
    ``max_infra_failure_fraction``. Summaries belong to the consumer of these raw results.

    ``harnesses`` builds agent harnesses, keyed by the kind of ``AgentEpisode.harness``; their task machines use
    ``config.task_machine`` and the deployment's Shellbox context.

    For ``reuse_from``, see "Regrade stored model responses" in ``docs/references/evaluation-tasks.md``.
    ``report_pending_trials`` receives the number of queued and running trials once selection is closed.
    ``trial_scope`` holds a shared admission slot from attempt start through durable finish.
    """
    if not 0.0 <= max_infra_failure_fraction <= 1.0:
        raise ValueError(f"max_infra_failure_fraction must be in [0, 1], got {max_infra_failure_fraction}")
    if (config.judge is None) != (judge_connection is None):
        raise ValueError("A judge requires both an explicit connection and a recorded judge identity")
    if config.judge is not None:
        assert judge_connection is not None
        judge_connection = dataclasses.replace(
            judge_connection, default_model=config.judge.default_model or "", extra_body=config.judge.extra_body
        )
    task_secrets = {name: value for name in config.task_secrets if (value := get_secret(name)) is not None}
    corpora = [(root, *evaluation_protocol(root)) for root in datasets]
    if len({canonical_sha256(manifest.model_dump(mode="json", exclude_none=True)) for _, _, manifest in corpora}) != len(
        corpora
    ):
        raise ValueError("A run cannot include the same dataset snapshot twice")
    for _, protocol, _ in corpora:
        if protocol.requires_judge and config.judge is None:
            raise ValueError(f"An explicit judge is required by {protocol.benchmark}")
        if protocol.operation in ("choice_likelihood", "continuation_likelihood") and likelihood is None:
            raise ValueError(f"Likelihood scoring requires an explicit scorer: {protocol.benchmark}")
        if protocol.operation == "text_generation" and completion_model is None:
            raise ValueError(f"Text generation requires an explicit completion transport: {protocol.benchmark}")
        if protocol.operation == OperationKind.AGENT_EPISODE and config.task_machine is None:
            raise ValueError(f"Agent episodes require a task machine in the run config: {protocol.benchmark}")
    responses = (
        _StoredResponses(reuse_from, {protocol.benchmark for _, protocol, _ in corpora}, config.model)
        if reuse_from
        else None
    )
    run: dict[str, Any] = {
        "schema_version": 1,
        "driver_revision": EVALUATION_EXECUTION_REVISION,
        "config": config.model_dump(mode="json"),
        "datasets": [
            {
                "root": root,
                "dataset": canonical_sha256(manifest.model_dump(mode="json", exclude_none=True)),
                "protocol": protocol.model_dump(mode="json"),
                "manifest": manifest.model_dump(mode="json", exclude_none=True),
            }
            for root, protocol, manifest in corpora
        ],
    }
    identity = run_identity(run)
    previous = ReadView(output).read_blob(RUN_OBJECT)
    previous_run = json.loads(previous) if previous is not None else None
    if previous_run is not None and run_identity(previous_run) != identity:
        raise ValueError("Resume requires the identical model, corpora, protocol, selection and run settings")
    if sources := _response_sources(previous_run, responses):
        run[RESPONSE_SOURCES] = sources
    # Join the executor before closing the store, including after cancellation.
    with (
        DataStore.open(output) as store,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluation-writer") as executor,
    ):
        writer = _EvaluationWriter(store, executor)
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
        reader = store.read_view()
        latest = _latest_attempts(reader)
        await writer.commit(
            lambda transaction: transaction.write_object(RUN_OBJECT, json.dumps(run, allow_nan=False).encode())
        )

        queue: asyncio.Queue[TrialWork | None] = asyncio.Queue(maxsize=config.concurrency * 2)
        tally = _PassTally()
        pending_trials = 0
        selection_closed = False

        async def trial_finished() -> None:
            nonlocal pending_trials
            pending_trials -= 1
            if selection_closed and report_pending_trials is not None:
                await report_pending_trials(pending_trials)

        async def dispatch(
            protocol: EvaluationProtocol,
            dataset_id: str,
            records: list[dict],
            cases: list[tuple[EvaluationCase, Selection]],
        ) -> None:
            nonlocal pending_trials
            # Cohort decisions are durable before expanding trials, including on resumed runs.
            # One commit covers up to `concurrency` cases, so dispatch keeps pace with the consumers.
            await writer.append_rows(SELECTIONS_TABLE, records[:])
            records.clear()
            for case, selection in cases:
                for trial in range(protocol.trials.count):
                    old = latest.get(_attempt_key(dataset_id, case.item.source_row, trial))
                    if (
                        old is not None
                        and old.phase == AttemptPhase.FINISHED
                        and old.outcome in (Outcome.GRADED, Outcome.SUBMISSION_FAILURE, Outcome.INVALID_TASK)
                    ):
                        continue
                    pending_trials += 1
                    await queue.put(
                        (
                            case,
                            protocol,
                            selection,
                            trial,
                            0 if old is None else old.retry + 1,
                            (
                                _grading_retry_turn(reader, old)
                                if isinstance(case.item.operation, ChatGeneration | TextGeneration)
                                else None
                            ),
                        )
                    )
            cases.clear()

        async def produce() -> None:
            nonlocal selection_closed
            opened = [(EvaluationCorpus(root), protocol, manifest) for root, protocol, manifest in corpora]
            listed = frozenset(config.source_rows)
            # Every corpus is checked before the first is dispatched, so a listed row no corpus holds sends nothing.
            # Selection reuses the row index each corpus caches here.
            held = [corpus.select(listed) if listed else () for corpus, _, _ in opened]
            if missing := listed - {row.source_row for rows in held for row in rows}:
                raise KeyError(f"No corpus of this run has the source rows {sorted(missing)}")
            for (corpus, protocol, manifest), held_rows in zip(opened, held, strict=True):
                dataset_id = canonical_sha256(manifest.model_dump(mode="json", exclude_none=True))
                published_protocol = protocol
                protocol = effective_protocol(protocol, config)
                records: list[dict] = []
                cases: list[tuple[EvaluationCase, Selection]] = []
                selected = 0
                for decision in select_cases(
                    corpus,
                    published_protocol,
                    dataset_id=dataset_id,
                    context_window=config.model.context_window,
                    max_tokens=config.max_tokens,
                    limit=config.source_limit,
                    source_rows=listed,
                    tokenizer=tokenizer,
                    chat_template_kwargs=(
                        protocol.sampling.chat_template_kwargs if protocol.sampling is not None else None
                    ),
                    chat_template=config.model.chat_template,
                ):
                    records.append(decision.record.model_dump(mode="json"))
                    case = decision.case
                    if case is not None:
                        _validate_judge(case.task, config.judge)
                        _validate_task_secrets(case.task, config.task_secrets)
                        operation = case.item.operation
                        if isinstance(operation, AgentEpisode):
                            if operation.harness.kind not in harnesses:
                                raise ValueError(
                                    f"No harness is registered for {operation.harness.kind!r}: {protocol.benchmark}"
                                )
                            # Building the harness checks its options, which fail every attempt alike, before any
                            # attempt starts.
                            assert decision.record.max_tokens is not None
                            _episode_harness(
                                operation, harnesses, config.model.context_window, decision.record.max_tokens
                            )
                        selected += 1
                        cases.append((case, decision.record))
                    if len(records) >= 500 or len(cases) >= config.concurrency:
                        await dispatch(protocol, dataset_id, records, cases)
                if records:
                    await dispatch(protocol, dataset_id, records, cases)
                # A fixed subset may leave a partition with none of its rows.
                if not selected and (held_rows or not listed):
                    raise ValueError(f"No evaluation rows are eligible under this run: {protocol.benchmark}")
            selection_closed = True
            if report_pending_trials is not None:
                await report_pending_trials(pending_trials)
            for _ in range(config.concurrency):
                await queue.put(None)

        async def consume_one(work: TrialWork) -> None:
            case, protocol, selection, trial, retry, retry_turn = work
            task = case.task
            # Each lookup reads a source result blob; a worker thread lets the reads of concurrent attempts overlap.
            stored = (
                await asyncio.to_thread(responses.response, protocol.benchmark, case.item.source_row, trial)
                if responses is not None
                and retry_turn is None
                and isinstance(case.item.operation, ChatGeneration | TextGeneration)
                else None
            )
            seed = protocol.trials.seed_for(trial) if config.seed is None else config.seed + trial
            attempt = Attempt(
                dataset=selection.dataset,
                task_id=task.id,
                source_row=case.item.source_row,
                trial=trial,
                retry=retry,
                phase=AttemptPhase.STARTED,
                seed=seed,
                outcome=None,
                error=None,
                result_blob=None,
                prompt_tokens=None,
                completion_tokens=None,
            )
            await writer.append_rows(ATTEMPTS_TABLE, [attempt.model_dump(mode="json")])
            # When partial sealing is enabled, do not let a small retry tail trip the repeated-error stop.
            track_repeated = retry == 0 or max_infra_failure_fraction == 0.0
            if isinstance(case.item.operation, ChoiceLikelihood | ContinuationLikelihood):
                assert likelihood is not None
                tally.add(
                    await _score_likelihood(
                        case,
                        protocol,
                        likelihood,
                        writer,
                        attempt,
                        config.limits.attempt_timeout,
                        config.task_evidence,
                        tokenizer,
                        config.chat_template_kwargs,
                        config.model.chat_template,
                    ),
                    track_repeated=track_repeated,
                )
                return
            transport = completion_model if isinstance(case.item.operation, TextGeneration) else model
            assert transport is not None and selection.max_tokens is not None
            scored = await _score_rollout(
                case,
                protocol,
                config,
                transport,
                writer,
                attempt,
                selection.max_tokens,
                machines=machines,
                harnesses=harnesses,
                task_secrets=task_secrets,
                judge_connection=judge_connection,
                retry_turn=retry_turn,
                stored=stored,
            )
            tally.add(scored, track_repeated=track_repeated)
            if track_repeated and len(tally.first_errors) == REPEATED_ERROR_ATTEMPTS:
                tally.check_repeated()

        async def consume() -> None:
            while (work := await queue.get()) is not None:
                scope = trial_scope(work[0].task.id) if trial_scope is not None else nullcontext()
                async with scope:
                    await consume_one(work)
                await trial_finished()

        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            for _ in range(config.concurrency):
                group.create_task(consume())
        # A small pass stops on an error that all of its tracked attempts repeat.
        tally.check_repeated()
        if tally.failures:
            if final_pass and partial_scores_acceptable(store.read_view(), max_infra_failure_fraction):
                logger.warning(
                    "Sealing partial archive with %d of %d pass attempts in infra_error "
                    "(within max_infra_failure_fraction=%.4f)",
                    tally.failures,
                    tally.attempts,
                    max_infra_failure_fraction,
                )
            else:
                raise EvaluationInfrastructureError(tally.attempts, tally.failures, tally.transient_failures)
        await writer.seal()
