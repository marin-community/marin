# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute published TaskSpec evaluation corpora and save raw, resumable FineStore results."""

import asyncio
import dataclasses
import json
import logging
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
from evalrecords.rollout_results import terminal_rollout_attempts
from finestore.layout import BlobTables, build_uri
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_ATTEMPTS_TABLE,
    ROLLOUT_CONVERSATIONS_TABLE,
    RolloutArtifact,
    RolloutAttempt,
    RolloutConversation,
    RolloutFailure,
    RolloutGrade,
    RolloutMetric,
    RolloutOutcome,
    RolloutTokenUsage,
    ScoredChoice,
    TaskInputRow,
    conversation_from_evidence,
    model_turn_from_message,
    read_rollout_attempts,
    read_rollout_conversations,
    register_rollout_tables,
    rollout_conversation,
    rollout_json,
    rollout_message,
)
from finestore.rl.run_records import EVAL_ONLY_STEP
from finestore.schema import arrow_schema
from finestore.store import DataStore, Transaction
from openai import APIError, APIStatusError
from pydantic import BaseModel, ConfigDict, Field
from rltypes.execution import ExecutionLimits
from rltypes.grading import GradeResult, GraderSource, GradeVerdict, GradingFailure, Outcome
from rltypes.rollouts import (
    ChatMessage,
    ModelRequest,
    ModelTurn,
    Rollout,
    RolloutOperation,
    chat_messages_from_wire,
    chat_messages_to_wire,
)
from rltypes.task_errors import ErrorIdentity, RetryDisposition, exception_identity
from rolloutengine.agents.mini_swe.agent import MiniSweModelFormat
from rolloutengine.agents.pi.agent import AgentKilledBySignalError, ModelAuthenticationError, PiThinkingFormat
from rolloutengine.agents.terminus.tmux_session import TmuxBatchProtocolError, TmuxCommandError, TmuxSessionEndedError
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.core import Harness, UnsupportedTask
from rolloutengine.harness.exact_chat import EXACT_CHAT_HARNESS, ExactChatHarness
from rolloutengine.likelihood import InvalidLikelihoodRequest, LikelihoodScorer, LikelihoodTransportError
from rolloutengine.models import (
    GradedRolloutInterrupted,
    Model,
    ModelResponseError,
    TaskRolloutSpec,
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
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.evaluation.corpus import EvaluationCase, EvaluationCorpus, evaluation_protocol
from taskcompendium.evaluation.metrics import likelihood_metrics
from taskcompendium.evaluation.response import completion_text
from taskcompendium.evaluation.selection import (
    SELECTIONS_TABLE,
    EvaluationTokenizer,
    Selection,
    select_cases,
    wire_messages,
)
from taskcompendium.evaluation.spec import (
    CHAT_OPERATIONS,
    AgentEpisode,
    ChatGeneration,
    ChoiceLikelihood,
    ContinuationLikelihood,
    EpisodeAgent,
    EvaluationProtocol,
    MetricKind,
    MiniSweAgent,
    OperationKind,
    PiAgent,
    TextGeneration,
)
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import (
    EnvironmentRequirements,
    TaskSpec,
    VerifyitGrader,
    grader_environment,
    grades_with_judge,
    judge_spec,
)
from taskcompendium.runtime.environment import host_variables
from verifyit.modes.grade_judge import JudgeConnection

logger = logging.getLogger(__name__)

# Raw evidence and turn metadata key naming the root, run identity and evidence blob of a reused model response.
REUSED_FROM_RUN = "reused_response_from_run"
# Run descriptor key listing, for each run whose responses this root reused, its root and run identity.
RESPONSE_SOURCES = "response_sources"
# Bump when execution semantics change so resume cannot mix terminal grades from different implementations.
EVALUATION_EXECUTION_REVISION = "2026.12.02"
# Artifact path under which the serialized TaskSpec is stored when TaskEvidence.EMBEDDED is active.
TASK_EVIDENCE_ARTIFACT_PATH = "task.json"


# Time for a judge-graded attempt's grading beyond the judge's own transport budget.
JUDGE_GRADING_MARGIN = 30.0


def grading_limits(limits: ExecutionLimits, task: TaskSpec) -> ExecutionLimits:
    """Extend the run's grading deadline, and the attempt deadline with it, to cover the task judge's budget."""
    judge = judge_spec(task.grader)
    if judge is None or limits.verifier_timeout is None:
        return limits
    needed = max(judge.transport_budget, judge.request_timeout) + JUDGE_GRADING_MARGIN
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
# the model did not cause and model authentication failures are infrastructure, as Harbor classifies them.
RETRYABLE_ERRORS = (
    APIError,
    ModelResponseError,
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
    """The attempts of one pass, and the unexpected errors of its first ``REPEATED_ERROR_ATTEMPTS``."""

    attempts: int = 0
    failures: int = 0
    transient_failures: int = 0
    first_errors: list[tuple[RolloutOperation, Exception] | None] = dataclasses.field(default_factory=list)

    def add(self, scored: _Scored) -> None:
        self.attempts += 1
        if scored.outcome is Outcome.INFRA_ERROR:
            self.failures += 1
            self.transient_failures += scored.transient
        if len(self.first_errors) < REPEATED_ERROR_ATTEMPTS:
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
    context_window: int = Field(gt=0)
    serving: dict[str, str]


class EvaluationRunConfig(RunModel):
    model: ModelIdentity
    max_tokens: int = Field(gt=0)
    generation_extra_body: dict[str, Any] = Field(default_factory=dict)
    chat_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)
    thinking_off_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)
    concurrency: int = Field(default=DEFAULT_EVALUATION_CONCURRENCY, gt=0)
    limits: ExecutionLimits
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
    if protocol.operation in CHAT_OPERATIONS:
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


def _attempt_key(dataset: str, source_row: str, trial: int) -> tuple[str, str, int]:
    return dataset, source_row, trial


def _rollout_id(dataset: str, source_row: str, trial: int, retry: int) -> str:
    return f"{dataset}/{source_row}/{trial}/{retry}"


def _eval_metrics(protocol: EvaluationProtocol, grade: GradeResult) -> dict[str, float]:
    detail = grade.detail or {}
    metrics = detail.get("metrics", {})
    if not metrics and grade.reward is not None and grade.status in (Outcome.GRADED, Outcome.SUBMISSION_FAILURE):
        if len(protocol.metrics) == 1:
            metrics = {protocol.primary_metric: grade.reward}
        elif grade.status is Outcome.GRADED:
            raise ValueError(f"Multi-metric grader must return its named metrics: {protocol.benchmark}")
    return dict(metrics)


def primary_passed(protocol: EvaluationProtocol, score: float | None, grade_passed: bool | None = None) -> bool | None:
    """Use the binary primary score when present, otherwise use the grader's verdict."""
    primary_kind = next(metric.kind for metric in protocol.metrics if metric.name == protocol.primary_metric)
    if primary_kind is MetricKind.BINARY and score is not None:
        return score == 1
    return grade_passed


def _embed_task_artifact(
    task: TaskSpec,
    task_evidence: TaskEvidenceSetting,
    *,
    attempt_id: str,
    rollout_id: str,
    artifacts: list[RolloutArtifact],
    blobs: dict[str, bytes],
) -> None:
    """Attach the serialized TaskSpec as a FineStore blob artifact when EMBEDDED."""
    if task_evidence is not TaskEvidence.EMBEDDED:
        return
    raw = task.model_dump_json().encode()
    name = f"rollout-artifacts/{attempt_id}/{rollout_id}/{TASK_EVIDENCE_ARTIFACT_PATH}"
    blobs[name] = raw
    artifacts.append(
        RolloutArtifact(
            path=TASK_EVIDENCE_ARTIFACT_PATH,
            uri=build_uri(BlobTables.DESCRIPTORS, name),
            size_bytes=len(raw),
        )
    )


def _rollout_grade(
    task: TaskSpec,
    protocol: EvaluationProtocol,
    grade: GradeResult,
    *,
    reuse_diagnostics: Mapping[str, Any] | None = None,
) -> RolloutGrade:
    detail = grade.detail or {}
    extracted = detail.get("extracted")
    raw_weights = detail.get("metric_weights")
    metric_weights = (
        {str(key): float(value) for key, value in raw_weights.items()} if isinstance(raw_weights, Mapping) else None
    )
    verdict = (
        GradeVerdict.NOT_REPORTED if grade.passed is None else (GradeVerdict.PASS if grade.passed else GradeVerdict.FAIL)
    )
    diagnostics = dict(grade.diagnostics)
    if reuse_diagnostics:
        diagnostics.update(reuse_diagnostics)
    return RolloutGrade(
        source=GraderSource.TASK_GRADING,
        status=grade.status,
        score=grade.reward,
        verdict=verdict,
        score_min=None if grade.reward is None else grade.score_min,
        score_max=None if grade.reward is None else grade.score_max,
        failure=grade.failure,
        reason=grade.error,
        method="taskcompendium:" + task.grader.kind,
        metric=protocol.primary_metric,
        extracted=(
            extracted if isinstance(extracted, str) or extracted is None else json.dumps(extracted, allow_nan=False)
        ),
        metric_weights=metric_weights,
        detail_json=None if grade.detail is None else rollout_json(grade.detail),
        diagnostics_json=rollout_json(diagnostics) if diagnostics else None,
        duration_seconds=grade.duration_seconds,
        process=grade.process,
    )


def _rollout_failure(failure: ErrorIdentity | None, evidence: Mapping[str, Any] | None = None) -> RolloutFailure | None:
    if failure is None:
        return None
    diagnostics = dict(failure.diagnostics)
    if evidence:
        diagnostics.update(evidence)
    return RolloutFailure(
        exception_type=failure.exception_type,
        category=failure.category,
        cause_type=failure.cause_type,
        operation=failure.operation,
        provider_status_code=failure.provider_status_code,
        retry_disposition=failure.retry_disposition,
        diagnostics_json=rollout_json(diagnostics) if diagnostics else None,
    )


def _legacy_evaluation_metadata(conversation: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read evaluation_raw_message/evaluation_request from legacy steps-format evidence metadata."""
    steps = conversation.get("steps") or ()
    if len(steps) == 1:
        return (steps[0].get("turn") or {}).get("metadata") or {}
    return {}


def _completed_turn_from_rollout(reader: ReadView, attempt: RolloutAttempt) -> ModelTurn | None:
    """The model turn of a stored single-turn RolloutAttempt that failed, if at all, only while grading."""
    if attempt.failure is not None and attempt.failure.operation != RolloutOperation.GRADE:
        return None
    conversations = list(
        read_rollout_conversations(reader, attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id)
    )
    if len(conversations) != 1:
        return None
    generated = conversations[0].generated_messages()
    if len(generated) != 1:
        return None
    turn = model_turn_from_message(generated[0])
    diagnostics: Mapping[str, Any] = {}
    if attempt.grades and attempt.grades[0].diagnostics_json:
        diagnostics = json.loads(attempt.grades[0].diagnostics_json)
    metadata = dict(turn.metadata)
    for key in ("evaluation_raw_message", "evaluation_request_sha256"):
        if key in diagnostics:
            metadata[key] = diagnostics[key]
    if attempt.reused_from is not None:
        metadata[REUSED_FROM_RUN] = json.loads(attempt.reused_from)
    return dataclasses.replace(turn, metadata=metadata) if metadata != turn.metadata else turn


def _completed_turn_from_legacy_blob(raw: Mapping[str, Any]) -> ModelTurn | None:
    """Read a single-turn ModelTurn from a legacy result_blob JSON (used only for --reuse-from unmigrated runs)."""
    failure = None if raw["failure"] is None else ErrorIdentity.model_validate(raw["failure"])
    if failure is not None and failure.operation != RolloutOperation.GRADE:
        return None
    conversations = raw["conversations"]
    if len(conversations) != 1:
        return None
    generated = conversation_from_evidence(conversations[0]).generated_messages()
    if len(generated) != 1:
        return None
    turn = model_turn_from_message(generated[0])
    raw_message = raw.get("evaluation_raw_message")
    recorded_request = raw.get("evaluation_request")
    if raw_message is None or recorded_request is None:
        legacy = _legacy_evaluation_metadata(conversations[0])
        raw_message = raw_message if raw_message is not None else legacy.get("evaluation_raw_message")
        recorded_request = recorded_request if recorded_request is not None else legacy.get("evaluation_request")
    metadata = dict(turn.metadata)
    if raw_message is not None:
        metadata["evaluation_raw_message"] = raw_message
    if recorded_request is not None:
        metadata["evaluation_request_sha256"] = canonical_sha256(recorded_request)
    if (reused_from := raw.get(REUSED_FROM_RUN)) is not None:
        metadata[REUSED_FROM_RUN] = reused_from
    return dataclasses.replace(turn, metadata=metadata) if metadata != turn.metadata else turn


def _grading_retry_turn(reader: ReadView, old: RolloutAttempt | None) -> ModelTurn | None:
    """Reuse one completed generation when its verifier, rather than the model, failed."""
    if old is None or old.outcome.status is not Outcome.INFRA_ERROR:
        return None
    if old.failure is None and (
        not old.grades or old.grades[0].status not in (Outcome.INFRA_ERROR, Outcome.UNAVAILABLE)
    ):
        return None
    return _completed_turn_from_rollout(reader, old)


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
        self._rollout_attempts: dict[tuple[str, str, int], list[RolloutAttempt]] = {}
        self._legacy_attempts: dict[tuple[str, str, int], list[Attempt]] = {}
        tables = set(self._reader.table_names())
        if ROLLOUT_ATTEMPTS_TABLE in tables:
            for attempt in read_rollout_attempts(self._reader):
                if attempt.input_row is None or attempt.input_row.identity is None:
                    continue
                if attempt.input_row.uri in datasets:
                    key = (datasets[attempt.input_row.uri], attempt.input_row.identity, attempt.repetition_index)
                    self._rollout_attempts.setdefault(key, []).append(attempt)
        elif ATTEMPTS_TABLE in tables:
            for row in self._reader.iter_rows(ATTEMPTS_TABLE):
                legacy = attempt_from_row(row)
                if legacy.phase is AttemptPhase.FINISHED and legacy.dataset in datasets:
                    key = (datasets[legacy.dataset], legacy.source_row, legacy.trial)
                    self._legacy_attempts.setdefault(key, []).append(legacy)

    def response(self, benchmark: str, source_row: str, trial: int) -> tuple[dict[str, str], ModelTurn] | None:
        """The latest completed model response of that attempt, with provenance."""
        key = (benchmark, source_row, trial)
        for attempt in sorted(self._rollout_attempts.get(key, ()), key=lambda old: -old.retry_index):
            turn = _completed_turn_from_rollout(self._reader, attempt)
            if turn is not None:
                provenance = {"root": self.source.root, "run": self.source.run, "rollout_id": attempt.rollout_id}
                return provenance, turn
        for legacy in sorted(self._legacy_attempts.get(key, ()), key=lambda old: -old.retry):
            assert legacy.result_blob is not None
            saved = self._reader.read_blob(legacy.result_blob)
            assert saved is not None
            raw = json.loads(saved)
            turn = _completed_turn_from_legacy_blob(raw) if "conversations" in raw else None
            if turn is not None:
                provenance = {"root": self.source.root, "run": self.source.run, "result_blob": legacy.result_blob}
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


def _serialized_request(request: ModelRequest) -> dict[str, Any]:
    return {**dataclasses.asdict(request), "messages": chat_messages_to_wire(request.messages)}


async def _stored_or_model_turn(
    request: ModelRequest, *, stored: ModelTurn, source: dict[str, str], model: Model
) -> ModelTurn:
    """Return the stored model response if this attempt sends the request that produced it, else ask the model."""
    metadata = dict(stored.metadata)
    raw_message = metadata.pop("evaluation_raw_message", None)
    recorded_sha = metadata.pop("evaluation_request_sha256", None)
    if raw_message is None or recorded_sha is None:
        return await model(request)
    if recorded_sha != canonical_sha256(_serialized_request(request)):
        return await model(request)
    if stored.reasoning:
        # Restore the transport's message: generation_turn copied stored.reasoning into the raw message.
        raw_message = {key: value for key, value in raw_message.items() if key != "reasoning"}
    return dataclasses.replace(
        stored, message=ChatMessage.from_wire(raw_message), metadata={**metadata, REUSED_FROM_RUN: source}
    )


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
            request,
            messages=chat_messages_from_wire(wire_messages(chat_messages_to_wire(request.messages), operation)),
            options=options,
        )
    turn = await model(request)
    raw_message = turn.message.to_wire()
    if turn.reasoning:
        raw_message["reasoning"] = turn.reasoning
    selection = operation.response_selection if isinstance(operation, ChatGeneration) else "combine"
    if turn.refusal:
        raw_message["refusal"] = turn.refusal
    content = completion_text(raw_message, turn.stop_reason, selection)
    updated_extra = (
        {key: value for key, value in turn.message.extra.items() if key != "content"}
        if "content" in turn.message.extra
        else turn.message.extra
    )
    return dataclasses.replace(
        turn,
        message=(
            ChatMessage(role="assistant", content=content)
            if selection == "provider_response"
            else dataclasses.replace(turn.message, content=content, extra=updated_extra)
        ),
        text=content,
        metadata={
            **turn.metadata,
            "evaluation_raw_message": raw_message,
            "evaluation_request_sha256": canonical_sha256(_serialized_request(request)),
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
    return await model(dataclasses.replace(request, options=merged))


def episode_runtime(runtime: MachineRuntimeSpec, requirements: EnvironmentRequirements) -> MachineRuntimeSpec:
    """Apply the task's network policy and declared machine resources to the task runtime."""
    return runtime.model_copy(
        update={
            "network": requirements.network or runtime.network,
            "cpus": runtime.cpus if requirements.cpus is None else requirements.cpus,
            "memory_mb": runtime.memory_mb if requirements.memory_mb is None else requirements.memory_mb,
            "storage_mb": runtime.storage_mb if requirements.storage_mb is None else requirements.storage_mb,
            "gpus": runtime.gpus if requirements.gpus is None else requirements.gpus,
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


def episode_limits(
    run: ExecutionLimits, operation: AgentEpisode, task_limits: ExecutionLimits | None
) -> ExecutionLimits:
    """Task limits over the protocol's; the run supplies only tool-turn and cleanup deadlines."""
    resolved = operation.limits_for(task_limits)
    return resolved.model_copy(
        update={
            "tool_turn_timeout": (
                run.tool_turn_timeout if resolved.tool_turn_timeout is None else resolved.tool_turn_timeout
            ),
            "cleanup_timeout": run.cleanup_timeout if resolved.cleanup_timeout is None else resolved.cleanup_timeout,
        }
    )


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


async def _save_rollout(
    writer: _EvaluationWriter,
    attempt: RolloutAttempt,
    conversations: Sequence[RolloutConversation],
    artifacts: Mapping[str, bytes] = MappingProxyType({}),
) -> None:
    def write(transaction: Transaction) -> None:
        for name, content in artifacts.items():
            transaction.write_object(name, content)
        transaction.table(ROLLOUT_ATTEMPTS_TABLE).add(attempt.model_dump())
        transaction.table(ROLLOUT_CONVERSATIONS_TABLE).extend(
            conversation.model_dump() for conversation in conversations
        )

    await writer.commit(write)


async def _score_likelihood(
    case: EvaluationCase,
    protocol: EvaluationProtocol,
    scorer: LikelihoodScorer,
    writer: _EvaluationWriter,
    *,
    attempt_id: str,
    dataset_id: str,
    trial: int,
    retry: int,
    seed: int | None,
    timeout: float | None,
    task_evidence: TaskEvidenceSetting = TaskEvidence.EMBEDDED,
) -> _Scored:
    operation = case.item.operation
    assert isinstance(operation, ChoiceLikelihood | ContinuationLikelihood)
    requests = operation.requests if isinstance(operation, ChoiceLikelihood) else (operation.request,)
    results = []
    failure_evidence = None
    failure_identity: ErrorIdentity | None = None
    permanent_error = None
    outcome = Outcome.GRADED
    error = None
    transient = False
    try:
        async with asyncio.timeout(timeout):
            for request in requests:
                results.append(await scorer(request.context, request.continuation, seed=seed))
    except InvalidLikelihoodRequest as failure:
        outcome = Outcome.INVALID_TASK
        error = str(failure)
    except (APIError, LikelihoodTransportError, TimeoutError) as failure:
        # Preserve partial endpoint evidence and retry the same logical attempt on resume.
        outcome = Outcome.INFRA_ERROR
        error = f"{type(failure).__name__}: {failure}"
        failure_identity = exception_identity(failure)
        transient = failure_identity.retry_disposition is RetryDisposition.TRANSIENT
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
        )
        if outcome is Outcome.GRADED
        else {}
    )
    primary = metrics.get(protocol.primary_metric)
    model_choice = (
        max(range(len(results)), key=lambda index: results[index].loglikelihood)
        if outcome is Outcome.GRADED and results and isinstance(operation, ChoiceLikelihood)
        else None
    )
    target_choices = set(operation.gold) if isinstance(operation, ChoiceLikelihood) else set()
    choices = (
        [
            ScoredChoice(
                label=str(index),
                text=choice,
                loglikelihood=results[index].loglikelihood if index < len(results) else None,
                is_greedy=results[index].is_greedy if index < len(results) else None,
                is_target=index in target_choices,
                is_selected=model_choice == index,
            )
            for index, choice in enumerate(operation.choices)
        ]
        if isinstance(operation, ChoiceLikelihood)
        else None
    )
    usage_values = [result.usage for result in results]
    known_usage = outcome is Outcome.GRADED and all(value is not None for value in usage_values)
    token_usage = (
        RolloutTokenUsage(
            prompt_tokens=sum(value.prompt_tokens for value in usage_values if value is not None),
            completion_tokens=sum(value.completion_tokens for value in usage_values if value is not None),
        )
        if known_usage
        else None
    )
    rid = _rollout_id(dataset_id, case.item.source_row, trial, retry)
    passed = primary_passed(protocol, primary)
    verdict = GradeVerdict.NOT_REPORTED if passed is None else (GradeVerdict.PASS if passed else GradeVerdict.FAIL)
    artifacts: list[RolloutArtifact] = []
    blobs: dict[str, bytes] = {}
    _embed_task_artifact(
        case.task,
        task_evidence,
        attempt_id=attempt_id,
        rollout_id=rid,
        artifacts=artifacts,
        blobs=blobs,
    )
    attempt = RolloutAttempt(
        attempt_id=attempt_id,
        rollout_id=rid,
        phase="eval",
        evaluation=protocol.benchmark,
        evaluation_step=EVAL_ONLY_STEP,
        group_id=f"{dataset_id}:{case.item.source_row}",
        repetition_index=trial,
        retry_index=retry,
        seed=seed,
        finished_at_ms=int(time.time() * 1000),
        task_id=case.task.id,
        native_uid=case.item.source_row,
        groups=dict(case.item.groups) or None,
        harness="likelihood",
        input_row=TaskInputRow(uri=dataset_id, index=case.item.source_ordinal, identity=case.item.source_row),
        usage=token_usage,
        grades=[
            RolloutGrade(
                source=GraderSource.TASK_GRADING,
                status=outcome,
                score=primary,
                verdict=verdict,
                reason=error,
                method="taskcompendium:likelihood",
                metric=protocol.primary_metric,
                detail_json=rollout_json([dataclasses.asdict(result) for result in results]),
            )
        ],
        outcome=RolloutOutcome(status=outcome, reward=primary, reason=error),
        passed=passed,
        target_text=operation.request.continuation if isinstance(operation, ContinuationLikelihood) else None,
        choices=choices,
        failure=_rollout_failure(failure_identity, failure_evidence),
        artifacts=artifacts,
        metrics=[RolloutMetric(name=name, value=value) for name, value in metrics.items()],
    )
    conversation = RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rid,
        conversation_index=0,
        messages=[rollout_message(ChatMessage(role="user", content=requests[0].context))],
    )
    await _save_rollout(writer, attempt, (conversation,), blobs)
    if permanent_error is not None:
        raise permanent_error
    return _Scored(outcome, transient)


async def _score_rollout(
    case: EvaluationCase,
    protocol: EvaluationProtocol,
    config: EvaluationRunConfig,
    model: Model,
    writer: _EvaluationWriter,
    *,
    attempt_id: str,
    dataset_id: str,
    trial: int,
    retry: int,
    seed: int | None,
    max_tokens: int,
    machines: ShellboxContext,
    harnesses: Mapping[str, HarnessFactory],
    judge_connection: JudgeConnection | None,
    retry_turn: ModelTurn | None,
    stored: tuple[dict[str, str], ModelTurn] | None,
) -> _Scored:
    task = case.task
    options = generation_options(protocol, config, trial)
    options["max_tokens"] = max_tokens
    operation = case.item.operation
    if isinstance(operation, AgentEpisode):
        assert config.task_machine is not None
        harness = operation.harness.kind
        engine = RolloutEngine(
            machines, {harness: _episode_harness(operation, harnesses, config.model.context_window, max_tokens)}
        )
        task_machine = episode_runtime(config.task_machine, task.environment_requirements)
        limits = episode_limits(config.limits, operation, task.default_limits)
        # Pi and mini-swe-agent send their own sampling and output limit, and Pi its thinking switch, as they do
        # under Harbor. Other agents also send the model's agent request body, as Harbor's agents do.
        agent_options = {**options, "extra_body": {**options["extra_body"], **config.agent_extra_body}}
        policy_model = (
            model
            if isinstance(operation.harness, PiAgent | MiniSweAgent)
            else partial(episode_turn, model=model, options=agent_options)
        )
    else:
        assert isinstance(operation, ChatGeneration | TextGeneration)
        engine = RolloutEngine(machines, {EXACT_CHAT_HARNESS: ExactChatHarness(options)})
        harness = EXACT_CHAT_HARNESS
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
    try:
        result = await engine.run_task(spec, policy_model)
        rollout, grade = result.rollout, result.grade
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
        graded_after_rejection = (
            isinstance(operation, AgentEpisode)
            and _rejected_request(cause)
            and any(conversation.steps for conversation in rollout.conversations)
        )
        verifier_ran = graded_after_rejection or error.operation is RolloutOperation.GRADE
        if isinstance(cause, MachineDiskFull | CommandOutputLost) and error.operation is not RolloutOperation.START:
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
    metrics = _eval_metrics(protocol, grade)
    turns = [step.turn for conversation in rollout.conversations for step in conversation.steps]
    reused_from_run = next((turn.metadata[REUSED_FROM_RUN] for turn in turns if REUSED_FROM_RUN in turn.metadata), None)
    single_turn = turns[0] if len(rollout.conversations) == 1 and len(turns) == 1 else None
    reuse_diagnostics: dict[str, Any] = {}
    if single_turn is not None:
        if "evaluation_raw_message" in single_turn.metadata:
            reuse_diagnostics["evaluation_raw_message"] = single_turn.metadata["evaluation_raw_message"]
        if "evaluation_request_sha256" in single_turn.metadata:
            reuse_diagnostics["evaluation_request_sha256"] = single_turn.metadata["evaluation_request_sha256"]
    if retry_turn is not None:
        reuse_diagnostics["reused_response_from_retry"] = retry - 1
    rid = _rollout_id(dataset_id, case.item.source_row, trial, retry)
    conversations = [
        rollout_conversation(
            conversation,
            attempt_id=attempt_id,
            rollout_id=rid,
            conversation_index=index,
        )
        for index, conversation in enumerate(rollout.conversations)
    ]
    artifacts: list[RolloutArtifact] = []
    blobs: dict[str, bytes] = {}
    _embed_task_artifact(
        task,
        config.task_evidence,
        attempt_id=attempt_id,
        rollout_id=rid,
        artifacts=artifacts,
        blobs=blobs,
    )
    for index, (path, content) in enumerate(sorted(rollout.outputs.items())):
        name = f"rollout-artifacts/{attempt_id}/{rid}/{index}"
        blobs[name] = content
        artifacts.append(
            RolloutArtifact(path=path, uri=build_uri(BlobTables.DESCRIPTORS, name), size_bytes=len(content))
        )
    token_usage = (
        RolloutTokenUsage(
            prompt_tokens=sum(turn.usage.prompt_tokens if turn.usage else len(turn.prompt_token_ids) for turn in turns),
            completion_tokens=sum(
                turn.usage.completion_tokens if turn.usage else len(turn.response_token_ids) for turn in turns
            ),
        )
        if turns
        else None
    )
    primary = metrics.get(protocol.primary_metric, grade.reward)
    attempt = RolloutAttempt(
        attempt_id=attempt_id,
        rollout_id=rid,
        phase="eval",
        evaluation=protocol.benchmark,
        evaluation_step=EVAL_ONLY_STEP,
        group_id=f"{dataset_id}:{case.item.source_row}",
        repetition_index=trial,
        retry_index=retry,
        seed=seed,
        finished_at_ms=int(time.time() * 1000),
        task_id=task.id,
        native_uid=case.item.source_row,
        groups=dict(case.item.groups) or None,
        harness=harness,
        input_row=TaskInputRow(uri=dataset_id, index=case.item.source_ordinal, identity=case.item.source_row),
        sampling_json=rollout_json(options),
        stop_reason=rollout.stop_reason,
        usage=token_usage,
        grades=[_rollout_grade(task, protocol, grade, reuse_diagnostics=reuse_diagnostics)],
        outcome=RolloutOutcome(status=outcome, reward=primary, reason=grade.error),
        passed=primary_passed(protocol, primary, grade.passed),
        failure=_rollout_failure(rollout.failure, failure_evidence),
        reused_from=rollout_json(reused_from_run) if reused_from_run is not None else None,
        artifacts=artifacts,
        metrics=[RolloutMetric(name=name, value=value) for name, value in metrics.items()],
    )
    await _save_rollout(writer, attempt, conversations, blobs)
    if permanent_error is not None:
        raise permanent_error
    if outcome is not Outcome.INFRA_ERROR:
        return _Scored(outcome)
    transient = (
        rollout.failure.retry_disposition is RetryDisposition.TRANSIENT
        if rollout.failure is not None
        else _grading_outage(grade)
    )
    return _Scored(outcome, transient, unexpected)


def _grading_outage(grade: GradeResult) -> bool:
    """Whether a failed grade came from a judge provider outage: a lost connection, a 429 or a 5xx response.

    Timeouts, rejections, malformed verdicts and episodes with no response can fail the same way on every pass,
    because a retry re-grades the same saved answer.
    """
    attempts = (grade.detail or {}).get("transport_attempts") or ()
    if not attempts or attempts[-1].get("outcome") != "failed":
        return False
    last = attempts[-1]
    if last.get("reason") == "connection":
        return True
    status = last.get("status")
    return status == 429 or (status is not None and status >= 500)


def _latest_attempts(reader: ReadView) -> dict[tuple[str, str, int], RolloutAttempt]:
    if ROLLOUT_ATTEMPTS_TABLE not in reader.table_names():
        return {}
    return terminal_rollout_attempts(reader)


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
    """The runtime resolves templates from the worker's environment, so each name must be one the run supplies."""
    unsupplied = host_variables(task.environment_requirements.environment_variables) - set(supplied)
    if unsupplied:
        raise ValueError(f"Task machine reads host variables the run does not supply: {sorted(unsupplied)} ({task.id})")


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
) -> None:
    """Stream selected source rows through RolloutEngine; resume without resampling completed trials.

    Every physical attempt has an append-only start and finish. Its sample, terminal state and raw
    evidence commit together. Infrastructure failures remain retryable on a later invocation with the
    same run identity and seed. Summaries belong to the consumer of these raw results.

    ``harnesses`` builds agent harnesses, keyed by the kind of ``AgentEpisode.harness``; their task machines use
    ``config.task_machine`` and the deployment's Shellbox context.

    For ``reuse_from``, see "Regrade stored model responses" in ``docs/references/evaluation-tasks.md``.
    """
    if (config.judge is None) != (judge_connection is None):
        raise ValueError("A judge requires both an explicit connection and a recorded judge identity")
    if config.judge is not None:
        assert judge_connection is not None
        judge_connection = dataclasses.replace(judge_connection, default_model=config.judge.default_model or "")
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
        register_rollout_tables(store)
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

        queue: asyncio.Queue[tuple[EvaluationCase, EvaluationProtocol, Selection, int, int, ModelTurn | None] | None] = (
            asyncio.Queue(maxsize=config.concurrency * 2)
        )
        tally = _PassTally()

        async def dispatch(
            protocol: EvaluationProtocol,
            dataset_id: str,
            records: list[dict],
            cases: list[tuple[EvaluationCase, Selection]],
        ) -> None:
            # Cohort decisions are durable before expanding trials, including on resumed runs.
            # One commit covers up to `concurrency` cases, so dispatch keeps pace with the consumers.
            await writer.append_rows(SELECTIONS_TABLE, records[:])
            records.clear()
            for case, selection in cases:
                for trial in range(protocol.trials.count):
                    old = latest.get(_attempt_key(dataset_id, case.item.source_row, trial))
                    if old is not None and old.outcome.status in (
                        Outcome.GRADED,
                        Outcome.SUBMISSION_FAILURE,
                        Outcome.INVALID_TASK,
                    ):
                        continue
                    await queue.put(
                        (
                            case,
                            protocol,
                            selection,
                            trial,
                            0 if old is None else old.retry_index + 1,
                            (
                                _grading_retry_turn(reader, old)
                                if isinstance(case.item.operation, ChatGeneration | TextGeneration)
                                else None
                            ),
                        )
                    )
            cases.clear()

        async def produce() -> None:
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
            for _ in range(config.concurrency):
                await queue.put(None)

        async def consume() -> None:
            while (work := await queue.get()) is not None:
                case, protocol, selection, trial, retry, retry_turn = work
                # Each lookup reads a source result blob; a worker thread lets the reads of concurrent attempts overlap.
                stored = (
                    await asyncio.to_thread(responses.response, protocol.benchmark, case.item.source_row, trial)
                    if responses is not None
                    and retry_turn is None
                    and isinstance(case.item.operation, ChatGeneration | TextGeneration)
                    else None
                )
                seed = protocol.trials.seed_for(trial) if config.seed is None else config.seed + trial
                if isinstance(case.item.operation, ChoiceLikelihood | ContinuationLikelihood):
                    assert likelihood is not None
                    tally.add(
                        await _score_likelihood(
                            case,
                            protocol,
                            likelihood,
                            writer,
                            attempt_id=identity,
                            dataset_id=selection.dataset,
                            trial=trial,
                            retry=retry,
                            seed=seed,
                            timeout=config.limits.attempt_timeout,
                            task_evidence=config.task_evidence,
                        )
                    )
                    continue
                transport = completion_model if isinstance(case.item.operation, TextGeneration) else model
                assert transport is not None and selection.max_tokens is not None
                scored = await _score_rollout(
                    case,
                    protocol,
                    config,
                    transport,
                    writer,
                    attempt_id=identity,
                    dataset_id=selection.dataset,
                    trial=trial,
                    retry=retry,
                    seed=seed,
                    max_tokens=selection.max_tokens,
                    machines=machines,
                    harnesses=harnesses,
                    judge_connection=judge_connection,
                    retry_turn=retry_turn,
                    stored=stored,
                )
                tally.add(scored)
                if len(tally.first_errors) == REPEATED_ERROR_ATTEMPTS:
                    tally.check_repeated()

        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            for _ in range(config.concurrency):
                group.create_task(consume())
        # A pass smaller than REPEATED_ERROR_ATTEMPTS stops on an error that all of its attempts repeat.
        tally.check_repeated()
        if tally.failures:
            raise EvaluationInfrastructureError(tally.attempts, tally.failures, tally.transient_failures)
        await writer.seal()
