# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record one attempt's model turns under its limits, and run a harness without the engine."""

import asyncio
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from typing import Any, NoReturn

from rigging.task_errors import ErrorIdentity, exception_identity
from shellbox.machine import Machine
from shellbox.task_errors import ERROR_CATEGORIES
from taskcompendium.models import TaskSpec

from rolloutengine.cleanup import _Cleanup
from rolloutengine.harness.core import OUTPUT_LIMIT_OPTION_KEYS, Harness, HarnessContext, reply_options_match
from rolloutengine.models import (
    BUDGET_STOP_REASON,
    LENGTH_STOP_REASON,
    MAX_TURNS_STOP_REASON,
    REPEAT_STALL_STOP_REASON,
    REPETITION_STOP_REASON,
    TOTAL_TOOL_TIME_STOP_REASON,
    TOTAL_TURN_TIMEOUT_STOP_REASON,
    TRACE_METRIC,
    ContextRecovery,
    ContextRejected,
    ContextWindowExceeded,
    Continuation,
    ConversationRecord,
    ConversationStarted,
    EventSink,
    GenerationLimitReached,
    LimitReached,
    Model,
    ModelRequest,
    ModelRequestError,
    ModelTurn,
    ModelTurnCompleted,
    OverlappingModelRequest,
    Prompt,
    RenderedRequestFailure,
    Rollout,
    RolloutContractError,
    RolloutEnded,
    RolloutEventPayload,
    RolloutInterrupted,
    RolloutLimits,
    RolloutOperation,
    RolloutStep,
    TraceMode,
    Transition,
    TransitionCompleted,
)
from rolloutengine.tool_stall import ToolAction, ToolBatch, ToolStallWindow
from rolloutengine.trace import _token_trace

ADVANCE_INCOMPLETE = "advance_incomplete"
"""``Transition.metrics`` key of a turn that the harness did not finish handling; training must exclude its step."""
FAILURE_ERROR_LIMIT = 2_000
"""The characters of the failure's message that ``ErrorIdentity.diagnostics["error"]`` keeps."""


def _failure_record(operation: RolloutOperation, cause: BaseException) -> ErrorIdentity:
    """The failure of an interrupted attempt: its operation, the cause's type, message, and notes, and the
    diagnostics its producer attached. A wrapped provider error's message is left out: it can carry
    credential-bearing URLs, so backends put only safe fields in their diagnostics."""
    producer = getattr(cause, "failure", None)
    diagnostics: dict[str, Any] = dict(producer.diagnostics) if isinstance(producer, ErrorIdentity) else {}
    diagnostics["error"] = str(cause)[:FAILURE_ERROR_LIMIT]
    notes = getattr(cause, "__notes__", ())
    if notes:
        diagnostics["notes"] = list(notes)
    return exception_identity(cause, operation=operation.value, categories=ERROR_CATEGORIES).model_copy(
        update={"diagnostics": diagnostics}
    )


class _NoEvents:
    def emit(self, payload: RolloutEventPayload) -> None:
        pass


NO_EVENTS: EventSink = _NoEvents()


class _Conversation:
    """One conversation as it grows: its chat through the last response, its token trace, and its steps."""

    def __init__(self, prompt: Prompt, mode: TraceMode):
        self.mode = mode
        self.messages: list[dict[str, Any]] = list(prompt.messages)
        self.options = prompt.options
        self.prompt_token_ids = prompt.token_ids
        self.submission_schema = prompt.submission_schema
        self.trace = _token_trace(mode)
        self.steps: list[RolloutStep] = []
        self.pending: RolloutStep | None = None
        self.assistant_index: int | None = None
        self.unserved_prompt: tuple[int, ...] | None = None
        self.unanswered_request: ModelRequest | None = None

    @property
    def has_turn(self) -> bool:
        return bool(self.steps) or self.pending is not None

    def request(self, observations: tuple[dict[str, Any], ...], token_ids: tuple[int, ...] | None) -> ModelRequest:
        messages = (*self.messages, *observations)
        if token_ids is not None:
            return ModelRequest(
                messages, self.options, prompt_token_ids=token_ids, submission_schema=self.submission_schema
            )
        # A chat endpoint re-tokenizes every request, so a messages trace never continues served tokens.
        if self.assistant_index is None or self.mode == TraceMode.MESSAGES:
            return ModelRequest(messages, self.options, submission_schema=self.submission_schema)
        return ModelRequest(
            messages,
            self.options,
            Continuation(self.trace.prefix, self.assistant_index),
            submission_schema=self.submission_schema,
        )

    def add_turn(self, turn: ModelTurn, request_options: dict[str, Any]) -> None:
        # The last step's transition holds the observations and the pinned tokens of the request that this turn answers.
        last = self.steps[-1].transition if self.steps else None
        pinned = self.prompt_token_ids if last is None else last.token_ids
        if pinned is not None and turn.prompt_token_ids != pinned:
            raise RolloutContractError("Model transport changed the replay token prefix")
        self.trace.append(turn)
        if last is not None:
            self.messages.extend(last.observations)
        self.assistant_index = len(self.messages)
        self.messages.append(turn.message)
        self.pending = RolloutStep(
            turn, Transition(done=True), self.trace.response_end, self.assistant_index, request_options
        )

    def complete(self, transition: Transition) -> None:
        assert self.pending is not None
        self.steps.append(replace(self.pending, transition=transition))
        self.pending = None

    def record(self, incomplete: Transition) -> ConversationRecord:
        steps = tuple(self.steps)
        if self.pending is not None:
            # Token evidence belongs to the attempt even if the harness did not finish handling the turn.
            steps = (*steps, replace(self.pending, transition=incomplete))
        prompt = self.trace.prompt if self.unserved_prompt is None else self.unserved_prompt
        return ConversationRecord(
            tuple(self.messages),
            prompt,
            self.trace.response,
            self.trace.loss_mask,
            self.trace.logprobs,
            steps,
            self.unanswered_request,
        )


@dataclass(frozen=True)
class _CleanupScope:
    """``HarnessCleanup`` on exit stacks: each close runs within the cleanup deadline, and failures are recorded.

    ``stopped`` closes when the harness ends, and ``released`` after grading.
    """

    stopped: AsyncExitStack
    released: AsyncExitStack
    cleanup: _Cleanup

    def push(self, name: str, close: Callable[[], Coroutine[Any, Any, None]]) -> None:
        self.stopped.push_async_callback(self.cleanup.run, name, close)

    def push_after_grading(self, name: str, close: Callable[[], Coroutine[Any, Any, None]]) -> None:
        self.released.push_async_callback(self.cleanup.run, name, close)


@dataclass(frozen=True)
class _Deadlines:
    total: asyncio.Timeout
    tool: asyncio.Timeout
    total_tool: asyncio.Timeout
    attempt: asyncio.Timeout | None

    def attempt_expired(self) -> bool:
        return self.attempt is not None and self.attempt.expired()


@dataclass(frozen=True)
class _Request:
    """A request that the harness sent and that the recorder did not record yet.

    ``conversation`` is the new conversation of a ``start``. ``waited`` is the time from the last turn to the
    request, that is, the time that the harness used on that turn.
    """

    observations: tuple[dict[str, Any], ...]
    token_ids: tuple[int, ...] | None
    conversation: _Conversation | None
    waited: float
    tool_batch: ToolBatch | None = None


class _Recorder:
    """The ``ModelSession`` of one attempt: send the harness's requests, record them, and apply the limits.

    It is outside the attempt deadline, so an interrupted attempt keeps all that it recorded. A request
    changes the record only when the model answers or fails. Thus a request that is cancelled while the
    model generates changes nothing, and the harness can send it again. When the harness ends or a turn or
    attempt deadline expires, the record is final: the recorder stops an open model call, ignores its result,
    and records a sent request that has no answer. Final observations replace such a request.
    """

    def __init__(
        self,
        model: Model,
        limits: RolloutLimits,
        mode: TraceMode,
        events: EventSink,
        *,
        context_recovery: ContextRecovery,
    ):
        self.model = model
        self.limits = limits
        self.mode = mode
        self.events = events
        self.context_recovery = context_recovery
        self.tool_stall = None if limits.repeat_stall_copies is None else ToolStallWindow(limits.repeat_stall_copies)
        self.earlier: list[ConversationRecord] = []
        self.conversation: _Conversation | None = None
        self.request: tuple[_Request, ModelRequest] | None = None
        self.turns = 0
        self.spent_tokens = 0
        self.budget_reached = False
        self.stop_reason = "error"
        self.stopped = False
        self.model_error: Exception | None = None
        self.no_response_reason = "The attempt ended before the first response"
        self.rejected_request: ModelRequest | None = None
        self.model_call: asyncio.Timeout | None = None
        self.step_observations: tuple[dict[str, Any], ...] = ()
        self.step_data: object = None
        self.step_metrics: dict[str, Any] = {}
        self.turn_ended = 0.0
        self.tool_time_spent = 0.0
        self._tool_started: float | None = None
        self.deadlines: _Deadlines | None = None

    @property
    def has_response(self) -> bool:
        """Whether a conversation has a model turn. The engine grades only then."""
        conversation = self.conversation
        return (conversation is not None and conversation.has_turn) or any(record.steps for record in self.earlier)

    def graded_conversation(self) -> ConversationRecord | None:
        """The last conversation that has a model turn, or ``None``."""
        conversation = self.conversation
        if conversation is not None and conversation.has_turn:
            return conversation.record(self._incomplete())
        return next((record for record in reversed(self.earlier) if record.steps), None)

    async def start(self, prompt: Prompt) -> ModelTurn:
        await self._enter()
        current = self.conversation
        if current is not None and (
            self.budget_reached or (self.limits.max_turns is not None and self.turns >= self.limits.max_turns)
        ):
            # The turn and token limits end the attempt before a new conversation. A length stop does not.
            self._stop_at_limit(self.step_observations, None)
        if current is None:
            self.begin_turn_budget()
        conversation = _Conversation(prompt, self.mode)
        request = _Request(self.step_observations, None, conversation, self._waited())
        return await self._send(request, conversation.request((), prompt.token_ids))

    def begin_turn_budget(self) -> None:
        deadlines = self.deadlines
        assert deadlines is not None
        if deadlines.total.when() is None and self.limits.total_turn_timeout is not None:
            deadlines.total.reschedule(asyncio.get_running_loop().time() + self.limits.total_turn_timeout)

    async def reply(
        self,
        observations: tuple[dict[str, Any], ...],
        *,
        token_ids: tuple[int, ...] | None = None,
        options: dict[str, Any] | None = None,
        tool_actions: tuple[ToolAction, ...] = (),
    ) -> ModelTurn:
        await self._enter()
        conversation = self.conversation
        if conversation is None or conversation.pending is None:
            raise RuntimeError("A harness replies only after a model turn")
        if self.step_observations:
            raise RuntimeError("A turn has recorded final observations, so the harness cannot reply to it")
        if options is not None and not reply_options_match(conversation.options, options):
            raise ValueError(f"A reply can change only {', '.join(sorted(OUTPUT_LIMIT_OPTION_KEYS))}")
        if (
            self.stop_reason == LENGTH_STOP_REASON
            or self.budget_reached
            or (self.limits.max_turns is not None and self.turns >= self.limits.max_turns)
        ):
            self._stop_at_limit(observations, token_ids)
        served = conversation.trace.prefix
        if token_ids is not None and self.mode == TraceMode.EXACT_TOKENS and token_ids[: len(served)] != served:
            # The harness pinned the wrong tokens, so no model sees this request. As at a limit, the refused
            # request ends the last turn's step, so that a later record adds to that step.
            self._end_step(done=False, observations=observations, token_ids=token_ids, waited=self._waited())
            self.model_error = RolloutContractError("Pinned prompt tokens must start with the tokens served so far")
            raise RolloutEnded("The pinned prompt broke the token contract") from self.model_error
        tool_batch = None
        if self.tool_stall is not None and tool_actions:
            results = (observation["content"] for observation in observations)
            tool_batch = tuple(zip(tool_actions, results, strict=True))
            if self.tool_stall.stalls_with(tool_batch):
                self._stop_at_limit(observations, token_ids, reason=REPEAT_STALL_STOP_REASON)
        request = _Request(observations, token_ids, None, self._waited(), tool_batch)
        model_request = conversation.request(observations, token_ids)
        if options is not None:
            model_request = replace(model_request, options=options)
        turn = await self._send(request, model_request)
        conversation.options = model_request.options
        return turn

    def record(
        self,
        *,
        observations: tuple[dict[str, Any], ...] = (),
        data: object = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        if self._ended():
            raise RolloutEnded("The harness ended, or a deadline expired")
        if self.model_call is not None:
            raise RuntimeError("A harness records step data only between model requests")
        if self.stopped or self.model_error is not None:
            # The refused request ended the last turn's step, but the harness can still add to it until it returns.
            if observations:
                raise RuntimeError("A refused request ended the last turn's step, so it takes no more observations")
            self._add_to_ended_step(data, metrics)
            return
        if self.conversation is None or self.conversation.pending is None:
            raise RuntimeError("A harness records step data only after a model turn")
        if observations:
            self.request = None
            self.step_observations = observations
        if data is not None:
            self.step_data = data
        if metrics:
            self.step_metrics.update(metrics)

    def _add_to_ended_step(self, data: object, metrics: Mapping[str, Any] | None) -> None:
        def added(step: RolloutStep) -> RolloutStep:
            transition = step.transition
            data_now = transition.data if data is None else data
            metrics_now = {**transition.metrics, **(metrics or {})}
            return replace(step, transition=replace(transition, data=data_now, metrics=metrics_now))

        conversation = self.conversation
        if conversation is not None and conversation.steps:
            conversation.steps[-1] = added(conversation.steps[-1])
        elif self.earlier and self.earlier[-1].steps:
            # The model failed on the first request of a new conversation, so the last turn is in the earlier one.
            record = self.earlier[-1]
            self.earlier[-1] = replace(record, steps=(*record.steps[:-1], added(record.steps[-1])))
        else:
            # Without a turn there is no step. The refusal stays the outcome, also for a harness that records
            # a final reward in its handler of the refusal.
            refusal = self._refusal()
            assert refusal is not None
            raise refusal

    async def _enter(self) -> None:
        refusal = self._refusal()
        if refusal is not None:
            # Yield first, so that a harness that catches the refusal and asks again cannot block a deadline.
            await asyncio.sleep(0)
            deadlines = self.deadlines
            if deadlines is not None and deadlines.attempt_expired():
                # The harness caught the cancellation at the attempt deadline. Its requests are cancelled all the same.
                raise asyncio.CancelledError
            raise refusal
        if self.model_call is not None:
            raise OverlappingModelRequest()

    def _refusal(self) -> RolloutEnded | None:
        """Why the attempt takes no more requests, or ``None`` if it takes them."""
        if self.stopped:
            return LimitReached(self.stop_reason)
        if self.model_error is not None:
            return RolloutEnded("The rollout ended after a failed model request")
        if self._ended():
            return RolloutEnded("The harness ended, or a deadline expired")
        return None

    def _ended(self) -> bool:
        deadlines = self.deadlines
        return (
            deadlines is None
            or deadlines.tool.expired()
            or deadlines.total.expired()
            or deadlines.total_tool.expired()
            or deadlines.attempt_expired()
        )

    def _stop_at_limit(
        self,
        observations: tuple[dict[str, Any], ...],
        token_ids: tuple[int, ...] | None,
        *,
        reason: str | None = None,
    ) -> NoReturn:
        """Refuse the request at a limit, and record the observations as the end of the last turn's step."""
        self._end_step(done=False, observations=observations, token_ids=token_ids, waited=self._waited())
        self._clear_tool_deadline()
        if reason is not None:
            self.stop_reason = reason
        elif self.stop_reason != LENGTH_STOP_REASON:
            self.stop_reason = BUDGET_STOP_REASON if self.budget_reached else MAX_TURNS_STOP_REASON
        self.stopped = True
        raise LimitReached(self.stop_reason)

    async def _send(self, request: _Request, model_request: ModelRequest) -> ModelTurn:
        self.request = (request, model_request)
        self.rejected_request = None
        self._clear_tool_deadline()
        started = time.monotonic()
        task = asyncio.current_task()
        assert task is not None
        cancelling = task.cancelling()
        call = self.model_call = asyncio.timeout(self.limits.model_turn_timeout)
        try:
            try:
                async with call:
                    outcome: ModelTurn | Exception = await self.model(model_request)
            except Exception as error:
                outcome = error
            if task.cancelling() > cancelling:
                # The transport caught the cancellation of the caller. The request is cancelled all the same.
                raise asyncio.CancelledError
        except asyncio.CancelledError:
            # The record does not change. After a turn, the harness gets a new tool deadline to send a request again.
            if self.turns:
                self._start_tool_deadline()
            raise
        finally:
            self.model_call = None
        if call.expired():
            # Also when the transport caught the deadline's cancellation and answered or failed in another way.
            outcome = TimeoutError("The model turn deadline expired")
        if self._ended():
            raise RolloutEnded("The harness ended, or a deadline expired, while the model generated")
        cause = outcome.error if isinstance(outcome, ContextRejected) else outcome
        if isinstance(cause, (GenerationLimitReached, ModelRequestError)) and cause.prompt_token_ids:
            model_request = replace(model_request, continuation=None, prompt_token_ids=cause.prompt_token_ids)
            self.request = (request, model_request)
        if isinstance(outcome, RenderedRequestFailure):
            outcome = outcome.error
        if isinstance(outcome, ContextRejected):
            if self.context_recovery == ContextRecovery.ALWAYS or (
                self.context_recovery == ContextRecovery.AFTER_TURN and self.has_response
            ):
                self.request = None
                self.rejected_request = model_request
                if not self.has_response:
                    self.no_response_reason = "The model rejected the first request for its context"
                self._start_tool_deadline()
                raise ContextWindowExceeded(str(outcome)) from outcome.error
            outcome = outcome.error
        self._record_request(request)
        conversation = self.conversation
        assert conversation is not None
        if isinstance(outcome, GenerationLimitReached):
            conversation.unanswered_request = model_request
            if not conversation.has_turn:
                conversation.unserved_prompt = outcome.prompt_token_ids
            if not self.has_response:
                self.no_response_reason = "Generation limit reached before the first response"
            self.stop_reason = LENGTH_STOP_REASON
            self.stopped = True
            raise LimitReached(LENGTH_STOP_REASON) from outcome
        if isinstance(outcome, Exception):
            conversation.unanswered_request = model_request
            self.model_error = outcome
            raise RolloutEnded("The model request failed") from outcome
        return self._accept_turn(conversation, model_request, outcome, started)

    def _accept_turn(
        self, conversation: _Conversation, model_request: ModelRequest, turn: ModelTurn, started: float
    ) -> ModelTurn:
        """Record a sampled turn and apply its stop reason before the harness uses it."""
        try:
            if self.limits.max_total_tokens is not None and turn.usage is None and not turn.prompt_token_ids:
                raise RolloutContractError("A token budget needs ModelTurn.usage or prompt token IDs from the model")
            conversation.add_turn(turn, model_request.options)
        except RolloutContractError as error:
            conversation.unanswered_request = model_request
            self.model_error = error
            raise RolloutEnded("The model turn broke the token contract") from error
        self.spent_tokens += turn.request_tokens
        # Without a new conversation, the next prompt holds at least this request's prompt and response,
        # so stop when that prompt alone would reach the budget.
        max_total = self.limits.max_total_tokens
        self.budget_reached = max_total is not None and self.spent_tokens + turn.request_tokens >= max_total
        self.stop_reason = turn.stop_reason
        self.step_observations, self.step_data, self.step_metrics = (), None, {}
        self.events.emit(
            ModelTurnCompleted(
                self.turns,
                turn.message,
                turn.stop_reason,
                len(turn.prompt_token_ids),
                len(turn.response_token_ids),
                turn.usage,
                turn.metadata,
                time.monotonic() - started,
            )
        )
        self.turns += 1
        self.turn_ended = time.monotonic()
        if turn.stop_reason == REPETITION_STOP_REASON:
            # A cutoff completes the sampled turn before the harness can execute a partial action.
            self._end_step(done=True, observations=(), token_ids=None, waited=0.0)
            self.stopped = True
            raise LimitReached(self.stop_reason)
        self._start_tool_deadline()
        return turn

    def _record_request(self, request: _Request) -> None:
        """Record a sent request: it ends the previous step, and a ``start`` begins its conversation."""
        self.request = None
        if self.tool_stall is not None:
            self.tool_stall.record(request.tool_batch)
        new = request.conversation
        if new is None:
            self._end_step(
                done=False, observations=request.observations, token_ids=request.token_ids, waited=request.waited
            )
            return
        if self.conversation is not None:
            self._end_step(done=False, observations=request.observations, token_ids=None, waited=request.waited)
            self.earlier.append(self.conversation.record(self._incomplete()))
        self.conversation = new
        self.events.emit(ConversationStarted(tuple(new.messages), new.options, request.waited))

    def _end_step(
        self, *, done: bool, observations: tuple[dict[str, Any], ...], token_ids: tuple[int, ...] | None, waited: float
    ) -> None:
        conversation = self.conversation
        if conversation is None or conversation.pending is None:
            return
        transition = Transition(done, observations, token_ids, dict(self.step_metrics), self.step_data)
        conversation.complete(transition)
        self.events.emit(TransitionCompleted(self.turns - 1, done, observations, waited))

    def _waited(self) -> float:
        return time.monotonic() - self.turn_ended

    def _incomplete(self) -> Transition:
        metrics = {**self.step_metrics, ADVANCE_INCOMPLETE: 1.0}
        return Transition(True, self.step_observations, None, metrics, self.step_data)

    def _start_tool_deadline(self) -> None:
        if self.deadlines is None or self.deadlines.tool.expired() or self.deadlines.total_tool.expired():
            return
        now = asyncio.get_running_loop().time()
        self._tool_started = now
        if self.limits.tool_turn_timeout is not None:
            self.deadlines.tool.reschedule(now + self.limits.tool_turn_timeout)
        if self.limits.total_tool_time is not None:
            remaining = max(0.0, self.limits.total_tool_time - self.tool_time_spent)
            self.deadlines.total_tool.reschedule(now + remaining)

    def _clear_tool_deadline(self) -> None:
        if self._tool_started is not None:
            self.tool_time_spent += max(0.0, asyncio.get_running_loop().time() - self._tool_started)
            self._tool_started = None
        if self.deadlines is None:
            return
        if not self.deadlines.tool.expired():
            self.deadlines.tool.reschedule(None)
        if not self.deadlines.total_tool.expired():
            self.deadlines.total_tool.reschedule(None)

    def close(self) -> None:
        """The harness ended: stop an open model call, and record a sent request that has no answer."""
        self._clear_tool_deadline()
        self.deadlines = None
        call = self.model_call
        if call is not None and not call.expired():
            # Another task, such as an agent's HTTP handler, waits for the model. The record does not take its answer.
            call.reschedule(asyncio.get_running_loop().time())
        if self.request is not None:
            request, model_request = self.request
            self._record_request(request)
            assert self.conversation is not None
            self.conversation.unanswered_request = model_request

    def finish(self) -> None:
        self._end_step(done=True, observations=self.step_observations, token_ids=None, waited=self._waited())

    def stop_at_turn_deadline(self) -> None:
        if not self.stopped:
            self.stop_reason = TOTAL_TURN_TIMEOUT_STOP_REASON
        self.stopped = True
        if not self.has_response:
            self.no_response_reason = "Turn deadline expired before the first response"

    def stop_at_tool_time_limit(self) -> None:
        if not self.stopped:
            self.stop_reason = TOTAL_TOOL_TIME_STOP_REASON
        self.stopped = True
        if not self.has_response:
            self.no_response_reason = "Tool-time limit expired before the first response"

    def rollout(self, rollout_id: str, outputs: dict[str, bytes]) -> Rollout:
        conversations = list(self.earlier)
        if self.conversation is not None:
            conversations.append(self.conversation.record(self._incomplete()))
        # The metrics of the last step, also when a new conversation failed before its first turn.
        steps = next((record.steps for record in reversed(conversations) if record.steps), ())
        metrics = dict(steps[-1].transition.metrics) if steps else {}
        if self.mode == TraceMode.MESSAGES:
            metrics[TRACE_METRIC] = TraceMode.MESSAGES.value
        return Rollout(
            rollout_id, tuple(conversations), self.stop_reason, metrics, outputs, rejected_request=self.rejected_request
        )


async def _run_harness(
    harness: Harness, context: HarnessContext, recorder: _Recorder, *, attempt_deadline: asyncio.Timeout | None
) -> tuple[RolloutOperation, BaseException] | None:
    """Run the harness under the turn deadlines, and return its failure.

    After the engine's ``attempt_deadline`` expires, the session refuses requests, and the attempt fails also
    when the harness caught the cancellation.
    """
    failure: Exception | None = None
    recorder.turn_ended = time.monotonic()
    # The recorder arms the total deadline when turns begin and the tool deadlines after each turn.
    total, tool, total_tool = asyncio.timeout(None), asyncio.timeout(None), asyncio.timeout(None)
    try:
        async with total, tool, total_tool:
            recorder.deadlines = _Deadlines(total, tool, total_tool, attempt_deadline)
            try:
                await harness.run(context, recorder)
            except Exception as error:
                # The harness's own error, also when a deadline expired before it.
                failure = error
            finally:
                # The recorder refuses later requests, and no rescheduled deadline fires.
                recorder.close()
    except TimeoutError:
        pass
    refused = failure is None or isinstance(failure, RolloutEnded)
    if tool.expired() and refused:
        failure, refused = TimeoutError("Tool-turn deadline expired"), False
    if isinstance(recorder.model_error, RolloutContractError):
        return RolloutOperation.MODEL, recorder.model_error
    if isinstance(failure, RolloutContractError):
        return (RolloutOperation.ADVANCE if recorder.turns else RolloutOperation.PREPARE), failure
    if refused and attempt_deadline is not None and attempt_deadline.expired():
        return RolloutOperation.ATTEMPT, TimeoutError("Attempt deadline expired")
    if recorder.model_error is not None and refused:
        return RolloutOperation.MODEL, recorder.model_error
    if refused and total.expired():
        recorder.stop_at_turn_deadline()
        return None
    if refused and total_tool.expired():
        recorder.stop_at_tool_time_limit()
        return None
    if failure is None or (refused and recorder.stopped):
        # A limit, or a model that rejected a request for its context, can end the attempt before the first turn.
        # Otherwise the harness returned too early.
        if not recorder.has_response and not recorder.stopped and recorder.rejected_request is None:
            return RolloutOperation.PREPARE, RuntimeError("The harness returned before its first model turn")
        recorder.finish()
        return None
    return (RolloutOperation.ADVANCE if recorder.turns else RolloutOperation.PREPARE), failure


async def harness_rollout(
    harness: Harness,
    task: TaskSpec,
    model: Model,
    *,
    limits: RolloutLimits,
    machine: Machine | None = None,
    trace: TraceMode = TraceMode.EXACT_TOKENS,
    events: EventSink = NO_EVENTS,
    rollout_id: str | None = None,
) -> Rollout:
    """Run one harness on one task with one model, without the engine: no machine startup and no grading.

    ``machine`` is a task machine that is ready, for example from ``task_machine``. The turn limits and
    ``total_turn_timeout`` apply; the attempt, verifier, and machine deadlines belong to the engine. The
    harness's resources close at the end, and ``Rollout.metrics`` counts the closes that failed. An
    attempt that fails raises ``RolloutInterrupted`` with the rollout so far.
    """
    harness.check(task, limits)
    rollout_id = uuid.uuid4().hex if rollout_id is None else rollout_id
    recorder = _Recorder(model, limits, trace, events, context_recovery=harness.context_recovery)
    cleanup = _Cleanup(limits.cleanup_timeout)
    async with AsyncExitStack() as released, AsyncExitStack() as stopped:
        context = HarnessContext(
            task,
            limits,
            machine,
            events,
            _CleanupScope(stopped, released, cleanup),
            rollout_id,
            recorder.begin_turn_budget,
        )
        failure = await _run_harness(harness, context, recorder, attempt_deadline=None)
    rollout = recorder.rollout(rollout_id, {})
    if cleanup.errors:
        rollout = replace(rollout, metrics={**rollout.metrics, "cleanup_error_count": float(len(cleanup.errors))})
    if failure is None:
        return rollout
    operation, cause = failure
    if isinstance(cause, RolloutContractError):
        raise cause
    rollout = replace(rollout, failure=_failure_record(operation, cause))
    raise RolloutInterrupted(rollout, operation) from cause
