"""Model transports used by trajectory runners."""

import asyncio
import json
import re
from contextlib import aclosing
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import partial
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, NotRequired, Protocol
from uuid import uuid4

import numpy as np
from transformers import PreTrainedTokenizerBase
from rolloutengine.harness.core import OUTPUT_LIMIT_OPTION_KEYS
from rolloutengine.models import (
    ModelRequestError,
    ModelTurn,
    ModelTurnCancelled,
    RenderedRequestFailure,
    RolloutContractError,
)

from skyrl_gym.envs.nemotron_ultra.answer_extraction import final_answer_text
from verifyit.reasoning_markup import (
    REASONING_DELIMITERS,
    TURN_END_MARKERS,
    ReasoningViolation,
    first_reasoning_violation,
    reasoning_span_violation,
    reasoning_closer_from_prompt,
)
from verifyit.closure_compiler import (
    CLOSURE_VIOLATIONS_KEY,
    StructuralViolation,
    compile_structure,
    localize_sampled_tokens,
)
from skyrl_train.config.closure_compiler import ClosureCompilerConfig

from skyrl_train.inference_engines.base import (
    CHOICE_POLICY_STEPS_KEY,
    RESPONSE_ROUTES_KEY,
    SESSION_ID_HEADER,
    ChatContinuation,
    InferenceEngineInput,
    InferenceEngineOutput,
    request_id_for_session,
)
from skyrl_train.inference_engines.chat_continuation import (
    CHAT_TOKENIZE_FIELDS,
    EXACT_PROMPT_TOKEN_IDS_KEY,
    render_exact_chat_continuation,
)
from skyrl_train.inference_engines.chat_template import (
    SINGLE_TOOL_CALL_TEMPLATE_ERROR,
    sequentialize_multi_tool_call_turns,
    template_error_from_exception,
)
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.chat_template import assistant_prefix_token_ids
from skyrl_train.inference_engines.response_topk import select_chat_response_topk
from skyrl_train.trajectory_runners.types import TokenProvenance
from skyrl_train.trajectory_runners.routed_experts import (
    decode_response_routed_experts,
    encode_routed_experts,
    normalize_routed_experts,
)
from skyrl_train.rollout_observability import rollout_phase


# The per-turn output limit, as the trainer config (`max_generate_length`) and vLLM (`max_tokens`) spell it. Chat
# requests carry it only as `max_completion_tokens`, which vLLM prefers over `max_tokens`.
_SAMPLING_OUTPUT_LIMIT_KEYS = ("max_generate_length", "max_tokens")
_CHAT_SAMPLING_EXCLUSIONS = frozenset({*_SAMPLING_OUTPUT_LIMIT_KEYS, "logprobs", "stop"})


REASONING_VIOLATIONS_KEY = "reasoning_violations"
REASONING_VIOLATION_TOKENS_KEY = "reasoning_violation_tokens"

# vLLM's Hermes parser serializes tool-call arguments with ensure_ascii=False, so a JSON \u escape for half of
# a surrogate pair becomes a lone surrogate, which the tokenizer cannot encode when it renders the next turn.
# vLLM decodes the arguments before the chat template writes them, so an escape in the arguments string does
# not help: the decoded value must be valid Unicode.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_REPLACEMENT_CHARACTER = "\ufffd"


class ModelClientOutput(InferenceEngineOutput):
    """Normalized model output with explicit token provenance."""

    token_provenance: TokenProvenance
    generation_token_budgets: NotRequired[list[int | None]]
    reasoning_violations: NotRequired[list[ReasoningViolation | None]]
    reasoning_violation_tokens: NotRequired[list[int | None]]
    closure_violations: NotRequired[list[list[dict[str, Any]]]]


class ModelClient(Protocol):
    """Transport-neutral model request boundary for trajectory runners."""

    async def generate(self, request: InferenceEngineInput) -> ModelClientOutput: ...


class ModelServerError(ModelRequestError):
    """A model-serving failure with safe diagnostics for retained trajectories."""

    def __init__(
        self,
        category: str,
        request_id: str | None,
        status_code: int | None,
        *,
        prompt_token_ids: tuple[int, ...] | None = None,
    ):
        self.category = category
        self.request_id = request_id
        self.status_code = status_code
        self.prompt_token_ids = prompt_token_ids
        super().__init__(f"Model server error: {category}; request_id={request_id}")


class ContextLengthExceededError(ModelServerError):
    """A serving rejection caused by an overlong model context."""


class GenerationBudgetExceededError(ContextLengthExceededError):
    """A local token limit stopped the request before inference."""

    def __init__(self, prompt_token_ids: list[int]):
        super().__init__(
            category="context_overflow", request_id=None, status_code=None, prompt_token_ids=tuple(prompt_token_ids)
        )


def _generation_token_budget(
    request: InferenceEngineInput, prompt_ids: list[int], options: dict[str, Any]
) -> int | None:
    """Return the tightest output cap, or None when uncapped.

    Raise GenerationBudgetExceededError if the prompt exceeds its cap or fills the context.
    """
    max_prompt_length = request.get("max_prompt_length")
    if max_prompt_length is not None and len(prompt_ids) > max_prompt_length:
        raise GenerationBudgetExceededError(prompt_ids)
    sampling = request.get("sampling_params") or {}
    configured = [int(sampling[key]) for key in _SAMPLING_OUTPUT_LIMIT_KEYS if sampling.get(key) is not None]
    configured.extend(int(value) for key in OUTPUT_LIMIT_OPTION_KEYS if (value := options.get(key)) is not None)
    max_context_length = request.get("max_context_length")
    if max_context_length is not None:
        remaining = max_context_length - len(prompt_ids)
        if remaining <= 0:
            raise GenerationBudgetExceededError(prompt_ids)
        configured.append(remaining)
    return min(configured) if configured else None


@dataclass(frozen=True)
class _ChatResult:
    prompt_ids: list[int]
    response_ids: list[int]
    response_logprobs: list[float] | None
    student_topk_indices: list[list[int]] | None
    behavior_topk_logprobs: list[list[float]] | None
    text: str
    stop_reason: str
    assistant_message: dict[str, Any]
    generation_token_budget: int | None
    routed_experts: np.ndarray | None = None
    policy_steps: list[int] | None = None
    reasoning_violation: ReasoningViolation | None = None
    reasoning_violation_token: int | None = None
    closure_violations: tuple[StructuralViolation, ...] = ()


def _ends_turn(tokenizer: PreTrainedTokenizerBase, response_ids: list[int], stop_reason: str) -> bool:
    """Whether the response ended its turn with the EOS or a chat template's turn terminator.

    A length stop never ended its turn, even when its last sampled token is a terminator.
    """
    if not response_ids or stop_reason == "length":
        return False
    return response_ids[-1] in _turn_end_tokens(tokenizer)


def _visible_text(tokenizer: PreTrainedTokenizerBase, response_ids: list[int], stop_reason: str, text: str) -> str:
    """Return ``text`` without its trailing terminator when the turn ended; a length stop keeps all its text."""
    if not _ends_turn(tokenizer, response_ids, stop_reason):
        return text
    return text.removesuffix(tokenizer.decode(response_ids[-1:], skip_special_tokens=False))


def _turn_end_tokens(tokenizer: PreTrainedTokenizerBase) -> set[int]:
    tokens = {tokenizer.eos_token_id}
    # Llama-style templates can use <|eot_id|> for turns and <|end_of_text|> for EOS.
    for marker in TURN_END_MARKERS:
        token_ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(token_ids) == 1:
            tokens.add(token_ids[0])
    return tokens


def _choice_routed_experts(choice: dict[str, Any], prompt_ids: list[int], response_ids: list[int]) -> np.ndarray | None:
    if choice.get(RESPONSE_ROUTES_KEY) is not None:
        return decode_response_routed_experts(choice[RESPONSE_ROUTES_KEY], len(response_ids))
    provider_fields = choice.get("provider_specific_fields") or {}
    routes = choice.get("routed_experts", provider_fields.get("routed_experts"))
    if routes is None:
        return None
    return normalize_routed_experts(routes, prompt_ids, response_ids)


def _assemble_chat_results(results: list[_ChatResult]) -> ModelClientOutput:
    logprobs = [result.response_logprobs for result in results]
    selected_indices = [result.student_topk_indices for result in results]
    selected_scores = [result.behavior_topk_logprobs for result in results]
    output = ModelClientOutput(
        prompt_ids=[result.prompt_ids for result in results],
        response_ids=[result.response_ids for result in results],
        response_logprobs=logprobs if all(value is not None for value in logprobs) else None,
        responses=[result.text for result in results],
        stop_reasons=[result.stop_reason for result in results],
        prompt_logprobs=None,
        assistant_messages=[result.assistant_message for result in results],
        token_provenance=TokenProvenance.ENGINE,
        generation_token_budgets=[result.generation_token_budget for result in results],
    )
    if any(result.reasoning_violation is not None for result in results):
        output[REASONING_VIOLATIONS_KEY] = [result.reasoning_violation for result in results]
        output[REASONING_VIOLATION_TOKENS_KEY] = [result.reasoning_violation_token for result in results]
    if any(result.closure_violations for result in results):
        output[CLOSURE_VIOLATIONS_KEY] = [[asdict(error) for error in result.closure_violations] for result in results]
    if all(rows is not None for rows in selected_indices):
        output["student_topk_indices"] = selected_indices
        output["behavior_topk_logprobs"] = selected_scores
    if any(result.routed_experts is not None for result in results):
        output["routed_experts"] = [result.routed_experts for result in results]
    if all(result.policy_steps is not None for result in results):
        output["response_policy_steps"] = [result.policy_steps for result in results]
    return output


def _replace_lone_surrogates(message: dict[str, Any]) -> dict[str, Any]:
    """Replace each lone surrogate in the message's tool-call arguments with U+FFFD."""
    if not message.get("tool_calls"):
        return message
    tool_calls = [
        {
            **call,
            "function": {
                **call["function"],
                "arguments": _LONE_SURROGATE.sub(_REPLACEMENT_CHARACTER, call["function"]["arguments"]),
            },
        }
        for call in message["tool_calls"]
    ]
    return {**message, "tool_calls": tool_calls}


async def _render_chat_prompt(
    tokenize: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    render_request: dict[str, Any],
    continuation: ChatContinuation | None,
) -> tuple[list[dict[str, Any]], list[int]]:
    async def render(request: dict[str, Any], current_continuation: ChatContinuation | None) -> list[int] | None:
        if current_continuation is None:
            return (await tokenize(request)).get("tokens")
        return await render_exact_chat_continuation(
            tokenize,
            request,
            assistant_message_index=current_continuation["assistant_message_index"],
            served_prefix_token_ids=current_continuation["served_prefix_token_ids"],
        )

    messages = render_request["json"]["messages"]
    try:
        prompt_ids = await render(render_request, continuation)
    except Exception as error:
        template_error = template_error_from_exception(error)
        if template_error is None:
            raise
        if SINGLE_TOOL_CALL_TEMPLATE_ERROR not in str(template_error):
            raise template_error from error
        assistant_index = continuation["assistant_message_index"] if continuation is not None else None
        messages, assistant_index = sequentialize_multi_tool_call_turns(messages, assistant_index)
        if messages == render_request["json"]["messages"]:
            raise template_error from error
        render_request = deepcopy(render_request)
        render_request["json"]["messages"] = messages
        if continuation is not None:
            assert assistant_index is not None
            continuation = ChatContinuation(
                served_prefix_token_ids=continuation["served_prefix_token_ids"],
                assistant_message_index=assistant_index,
            )
        try:
            prompt_ids = await render(render_request, continuation)
        except Exception as retry_error:
            retry_template_error = template_error_from_exception(retry_error)
            if retry_template_error is not None:
                raise retry_template_error from retry_error
            raise
    if prompt_ids is None:
        raise RuntimeError("Cannot preserve the exact served token prefix across this chat turn")
    if not isinstance(prompt_ids, list) or not all(isinstance(token, int) for token in prompt_ids):
        raise RuntimeError("vLLM tokenization did not return prompt token IDs")
    return messages, prompt_ids


def _reasoning_marker_tokens(tokenizer: PreTrainedTokenizerBase) -> dict[int, str]:
    markers = {}
    for pair in REASONING_DELIMITERS:
        for marker in pair:
            token_ids = tokenizer.encode(marker, add_special_tokens=False)
            if len(token_ids) == 1:
                markers[token_ids[0]] = marker
    return markers


def _reasoning_violation(
    tokenizer: PreTrainedTokenizerBase, response_ids: Sequence[int], decoded: str, stop_reason: str
) -> tuple[ReasoningViolation | None, int | None]:
    """Classify a reply's reasoning span and locate the token where it goes wrong.

    An unclosed span is located at the last token. The token is ``None`` when the one-token markers are
    well formed, i.e. the violation is in literal marker text.
    """
    # Training keeps the rule that a leading closing marker ends a span the chat template opened.
    violation = reasoning_span_violation(decoded, stop_reason, prompt_opens_span=True)
    if violation is None:
        return None, None
    markers = _reasoning_marker_tokens(tokenizer)
    positions = [index for index, token in enumerate(response_ids) if token in markers]
    error = first_reasoning_violation(
        [markers[response_ids[index]] for index in positions], stop_reason, prompt_opens_span=True
    )
    if error is None:
        return violation, None
    if error.marker_index is None:
        return violation, len(response_ids) - 1
    return violation, positions[error.marker_index]


def _chat_closure_violations(
    tokenizer: PreTrainedTokenizerBase,
    response_ids: Sequence[int],
    decoded: str,
    stop_reason: str,
    prompt_ids: Sequence[int],
    tools: Sequence[dict[str, Any]],
    submission_schema: dict[str, Any] | None,
) -> tuple[StructuralViolation, ...]:
    prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    errors = compile_structure(
        decoded,
        stop_reason,
        tools=tools,
        submission_schema=submission_schema,
        prompt_reasoning_closer=reasoning_closer_from_prompt(prompt_text),
    )
    return localize_sampled_tokens(errors, response_ids, tokenizer)


async def _retained_chat_completion(client: InferenceEngineClient, payload: dict[str, Any]) -> dict[str, Any]:
    """Assemble streamed chat deltas and retain sampled evidence on cancellation."""
    body = {**payload["json"], "stream": True}
    prompt_ids = body[EXACT_PROMPT_TOKEN_IDS_KEY]
    token_ids: list[int] = []
    logprobs: list[dict[str, Any]] = []
    policy_steps: list[int] = []
    route_chunks: list[np.ndarray] = []
    route_presence: bool | None = None
    message: dict[str, Any] = {"role": "assistant", "content": ""}
    tools: dict[int, dict[str, Any]] = {}
    finish_reason = None
    stop_reason = None
    try:
        async with aclosing(client.chat_completion_stream({**payload, "json": body})) as stream:
            async for chunk in stream:
                for line in chunk.splitlines():
                    if not line.startswith("data: ") or line[6:].strip() == "[DONE]":
                        continue
                    data = json.loads(line[6:])
                    if "error" in data or data.get("object") == "error":
                        error = data.get("error", data)
                        raise ModelServerError(
                            data.get("error_category", "server_error"),
                            data.get("request_id"),
                            error.get("code"),
                            prompt_token_ids=tuple(prompt_ids),
                        )
                    for choice in data.get("choices", []):
                        if choice["index"] != 0:
                            raise RolloutContractError("Retained chat requires one completion per request")
                        delta = choice.get("delta") or {}
                        ids = choice.get("token_ids", (delta.get("provider_specific_fields") or {}).get("token_ids"))
                        if ids is None:
                            if any(
                                delta.get(key)
                                for key in ("content", "reasoning", "reasoning_content", "tool_calls", "refusal")
                            ):
                                raise RolloutContractError("Streamed chat did not return exact token IDs")
                            ids = []
                        if not isinstance(ids, list) or not all(isinstance(token, int) for token in ids):
                            raise RolloutContractError("Streamed token IDs must be integers")
                        token_ids.extend(ids)
                        if ids:
                            encoded = choice.get(RESPONSE_ROUTES_KEY)
                            has_routes = encoded is not None
                            if route_presence is not None and route_presence != has_routes:
                                raise RolloutContractError("Streamed routed experts must cover every sampled token")
                            route_presence = has_routes
                            if encoded is not None:
                                routes = decode_response_routed_experts(encoded, len(ids))
                                if route_chunks and routes.shape[1:] != route_chunks[0].shape[1:]:
                                    raise RolloutContractError("Streamed routed-expert geometry changed during a turn")
                                route_chunks.append(routes)
                        logprobs.extend((choice.get("logprobs") or {}).get("content") or [])
                        policy_steps.extend(choice.get(CHOICE_POLICY_STEPS_KEY) or [])
                        for key in ("content", "reasoning_content", "reasoning", "refusal"):
                            if delta.get(key) is not None:
                                message[key] = (message.get(key) or "") + delta[key]
                        for tool in delta.get("tool_calls") or []:
                            current = tools.setdefault(
                                tool["index"], {"type": "function", "function": {"name": "", "arguments": ""}}
                            )
                            if tool.get("id"):
                                current["id"] = tool["id"]
                            for key in ("name", "arguments"):
                                current["function"][key] += (tool.get("function") or {}).get(key) or ""
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]
                            stop_reason = choice.get("stop_reason")
    except asyncio.CancelledError as error:
        tokenizer = client.tokenizer
        text = tokenizer.decode(token_ids, skip_special_tokens=False)
        metadata: dict[str, Any] = {}
        if route_chunks:
            metadata["routed_experts"] = np.concatenate(route_chunks, axis=0)
        if policy_steps:
            if len(policy_steps) != len(token_ids):
                raise RolloutContractError("Streamed policy steps must align with sampled tokens") from error
            metadata["response_policy_steps"] = policy_steps
        if body.get("top_logprobs") and len(logprobs) == len(token_ids):
            selected = [
                select_chat_response_topk(item.get("top_logprobs") or [], body["top_logprobs"] - 1) for item in logprobs
            ]
            metadata["student_topk_indices"] = [ids for ids, _ in selected]
            metadata["behavior_topk_logprobs"] = [values for _, values in selected]
        raise ModelTurnCancelled(
            ModelTurn(
                message={"role": "assistant", "content": text},
                prompt_token_ids=tuple(prompt_ids),
                response_token_ids=tuple(token_ids),
                logprobs=tuple(float(item["logprob"]) for item in logprobs)
                if body.get("logprobs") and len(logprobs) == len(token_ids)
                else None,
                stop_reason="cancelled",
                text=text,
                metadata=metadata,
            )
        ) from error
    if finish_reason is None:
        raise ModelServerError(
            "incomplete_stream",
            payload.get("headers", {}).get("x-request-id"),
            None,
            prompt_token_ids=tuple(prompt_ids),
        )
    if tools:
        message["tool_calls"] = [tools[index] for index in sorted(tools)]
    choice = {
        "index": 0,
        "message": message,
        "token_ids": token_ids,
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "logprobs": {"content": logprobs} if body.get("logprobs") else None,
    }
    if policy_steps:
        choice[CHOICE_POLICY_STEPS_KEY] = policy_steps
    if route_chunks:
        choice[RESPONSE_ROUTES_KEY] = encode_routed_experts(np.concatenate(route_chunks, axis=0))
    return {"choices": [choice]}


class RetainedModelClient:
    """Use exact-token chat streaming for rollouts whose timeouts need judging."""

    def __init__(self, client: InferenceEngineClient):
        self.inference = client
        self.chat_completion = partial(_retained_chat_completion, client)
        self.client = DirectModelClient(client, chat_completion=self.chat_completion, generate=self._generate_tokens)

    async def generate(self, request: InferenceEngineInput) -> ModelClientOutput:
        return await self.client.generate(request)

    async def _generate_tokens(self, request: InferenceEngineInput) -> InferenceEngineOutput:
        prompts = request["prompt_token_ids"]
        if prompts is None or len(prompts) != 1:
            raise ValueError("Retained token generation requires one exact prompt per request")
        sampling = dict(request.get("sampling_params") or {})
        sampling.pop("max_generate_length", None)
        logprobs = sampling.pop("logprobs", None)
        session_id = (request.get("session_ids") or [None])[0]
        headers = {} if session_id is None else {SESSION_ID_HEADER: str(session_id)}
        body = {
            "model": self.inference.model_name,
            "messages": [{"role": "user", "content": ""}],
            **sampling,
            EXACT_PROMPT_TOKEN_IDS_KEY: prompts[0],
            "logprobs": logprobs is not None,
            "include_stop_str_in_output": True,
        }
        if isinstance(logprobs, int) and logprobs > 0:
            body.update(top_logprobs=logprobs + 1, return_tokens_as_token_ids=True)
        response = await self.chat_completion({"json": body, "headers": headers})
        choice = response["choices"][0]
        ids = choice["token_ids"]
        text = self.inference.tokenizer.decode(ids, skip_special_tokens=False)
        items = (choice.get("logprobs") or {}).get("content")
        selected = (
            None
            if not logprobs or items is None
            else [select_chat_response_topk(item.get("top_logprobs") or [], logprobs) for item in items]
        )
        return _assemble_chat_results(
            [
                _ChatResult(
                    prompts[0],
                    ids,
                    None if items is None else [float(item["logprob"]) for item in items],
                    None if selected is None else [row[0] for row in selected],
                    None if selected is None else [row[1] for row in selected],
                    text,
                    choice["finish_reason"],
                    {"role": "assistant", "content": text},
                    sampling.get("max_tokens"),
                    routed_experts=_choice_routed_experts(choice, prompts[0], ids),
                    policy_steps=choice.get(CHOICE_POLICY_STEPS_KEY),
                )
            ]
        )


class DirectModelClient:
    """Delegate model requests to the colocated inference-engine client."""

    def __init__(
        self,
        inference_engine_client: InferenceEngineClient,
        compiler: ClosureCompilerConfig = ClosureCompilerConfig(),
        *,
        chat_completion: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        generate: Callable[[InferenceEngineInput], Awaitable[InferenceEngineOutput]] | None = None,
    ):
        self._client = inference_engine_client
        self._compiler = compiler
        self._chat_completion = chat_completion
        self._generate = generate

    async def generate(self, request: InferenceEngineInput) -> ModelClientOutput:
        if request.get("chat_completion_params") is not None:
            return await self._generate_chat(request)
        if self._compiler.enabled:
            raise ValueError("Closure compilation requires the normal chat transport")
        generate = self._generate or self._client.generate
        output = await generate(request)
        responses = [
            _visible_text(self._client.tokenizer, response_ids, stop_reason, text)
            for response_ids, stop_reason, text in zip(
                output["response_ids"], output["stop_reasons"], output["responses"], strict=True
            )
        ]
        return ModelClientOutput(**{**output, "responses": responses, "token_provenance": TokenProvenance.ENGINE})

    async def _generate_assistant_prefix(
        self, request: InferenceEngineInput, messages: list[dict[str, Any]], options: dict[str, Any], session_id: str
    ) -> _ChatResult:
        prompt_ids = assistant_prefix_token_ids(self._client.tokenizer, messages, options)
        sampling = dict(request.get("sampling_params") or {})
        token_budget = _generation_token_budget(request, prompt_ids, options)
        if token_budget is not None:
            sampling["max_tokens"] = token_budget
        sampling.pop("max_generate_length", None)
        sampling.update(skip_special_tokens=False, include_stop_str_in_output=True)
        # Raw completions retain delimiters and bypass chat tool/reasoning parsers.
        generate = self._generate or self._client.generate
        output = await generate(
            {
                "prompts": None,
                "prompt_token_ids": [prompt_ids],
                "session_ids": [session_id],
                "sampling_params": sampling,
            }
        )
        if output.get("prompt_ids") != [prompt_ids]:
            raise RolloutContractError("Assistant prefix inference did not report the rendered prompt token IDs")
        response_ids = output["response_ids"][0]
        text = _visible_text(self._client.tokenizer, response_ids, output["stop_reasons"][0], output["responses"][0])
        message = {**(output.get("assistant_messages") or [{"role": "assistant"}])[0], "content": text}
        return _ChatResult(
            prompt_ids,
            response_ids,
            None if output.get("response_logprobs") is None else output["response_logprobs"][0],
            None if output.get("student_topk_indices") is None else output["student_topk_indices"][0],
            None if output.get("behavior_topk_logprobs") is None else output["behavior_topk_logprobs"][0],
            text,
            output["stop_reasons"][0],
            message,
            token_budget,
            (output.get("routed_experts") or [None])[0],
            (output.get("response_policy_steps") or [None])[0],
        )

    @staticmethod
    def _chat_options(options: dict[str, Any]) -> dict[str, Any]:
        result = dict(options)
        result.pop("input", None)
        if not result.get("tools"):
            result.pop("tools", None)
        for key in OUTPUT_LIMIT_OPTION_KEYS:
            result.pop(key, None)
        return result

    async def _generate_chat(self, request: InferenceEngineInput) -> ModelClientOutput:
        prompts = request.get("prompts")
        options = request.get("chat_completion_params")
        if prompts is None or options is None or len(prompts) != len(options):
            raise ValueError("Chat generation requires aligned prompts and chat_completion_params")
        session_ids = request.get("session_ids") or [None] * len(prompts)
        if len(session_ids) != len(prompts):
            raise ValueError("session_ids and prompts must have the same batch size")
        continuations = request.get("chat_continuations") or [None] * len(prompts)
        if len(continuations) != len(prompts):
            raise ValueError("chat_continuations and prompts must have the same batch size")
        submission_schemas = request.get("submission_schemas") or [None] * len(prompts)
        if len(submission_schemas) != len(prompts):
            raise ValueError("submission schemas and prompts must have the same batch size")
        sampling_params = dict(request.get("sampling_params") or {})
        requested_top_k = sampling_params.get("logprobs")
        requested_top_k = requested_top_k if isinstance(requested_top_k, int) and requested_top_k > 0 else None

        async def generate_one(messages, row_options, session_id, continuation, submission_schema):
            if row_options.get("extra_body", {}).get("continue_final_message") is True:
                if self._compiler.enabled:
                    raise ValueError("Closure compilation requires the normal chat transport")
                if continuation is not None:
                    raise ValueError("An initial assistant prefix cannot reuse a sampled chat continuation")
                return await self._generate_assistant_prefix(request, messages, row_options, session_id)
            # Agent relays use the OpenAI client's extra_body convention. The direct client
            # sends raw vLLM requests and tokenizes that same flattened body.
            row_options = dict(row_options)
            extra = row_options.pop("extra_body", {})
            template = {**row_options.get("chat_template_kwargs", {}), **extra.get("chat_template_kwargs", {})}
            row_options.update(extra)
            if template:
                row_options["chat_template_kwargs"] = template
            chat_options = self._chat_options(row_options)
            response_format = chat_options.get("response_format") or {}
            if submission_schema is None and response_format.get("type") == "json_schema":
                submission_schema = response_format["json_schema"]["schema"]
            tokenize_options = {key: value for key, value in chat_options.items() if key in CHAT_TOKENIZE_FIELDS}
            render_request = {
                "json": {
                    "model": self._client.model_name,
                    "messages": messages,
                    **tokenize_options,
                    "add_generation_prompt": True,
                },
                "headers": {},
            }
            with rollout_phase("tokenize"):
                messages, prompt_ids = await _render_chat_prompt(self._client.tokenize, render_request, continuation)
            token_budget = _generation_token_budget(request, prompt_ids, row_options)
            if token_budget is not None:
                chat_options["max_completion_tokens"] = token_budget

            body = {
                "model": self._client.model_name,
                "messages": messages,
                "session_id": session_id,
                **{key: value for key, value in sampling_params.items() if key not in _CHAT_SAMPLING_EXCLUSIONS},
                **chat_options,
                "include_stop_str_in_output": True,
            }
            body[EXACT_PROMPT_TOKEN_IDS_KEY] = prompt_ids
            if sampling_params.get("stop") is not None:
                body["stop"] = sampling_params["stop"]
            if sampling_params.get("logprobs") is not None:
                body["logprobs"] = True
            if requested_top_k is not None:
                # vLLM may include the sampled token outside the natural top K.
                body["top_logprobs"] = requested_top_k + 1
                body["return_tokens_as_token_ids"] = True
            request_id = uuid4().hex if session_id is None else request_id_for_session(session_id)
            headers = {"x-request-id": request_id}
            if session_id is not None:
                headers[SESSION_ID_HEADER] = str(session_id)
            try:
                chat_completion = self._chat_completion or self._client.chat_completion
                response = await chat_completion({"json": body, "headers": headers})
            except ModelRequestError as error:
                error.prompt_token_ids = tuple(prompt_ids)
                raise
            except Exception as error:
                raise RenderedRequestFailure(error, tuple(prompt_ids)) from error
            if "choices" not in response:
                error = response.get("error") or {}
                error_type = (
                    ContextLengthExceededError
                    if response.get("error_category") == "context_overflow"
                    else ModelServerError
                )
                raise error_type(
                    category=response.get("error_category", "server_error"),
                    request_id=response.get("request_id", request_id),
                    status_code=error.get("code") if isinstance(error, dict) else None,
                    prompt_token_ids=tuple(prompt_ids),
                )
            choice = response["choices"][0]
            response_ids = choice.get("token_ids")
            if not isinstance(response_ids, list) or not all(isinstance(token, int) for token in response_ids):
                error = RuntimeError("vLLM chat completion did not return exact token IDs")
                raise RenderedRequestFailure(error, tuple(prompt_ids)) from error
            tokenizer = self._client.tokenizer
            stop_reason = choice["finish_reason"]
            message = _replace_lone_surrogates(choice["message"])
            text = _visible_text(tokenizer, response_ids, stop_reason, message.get("content") or "")
            if message.get("content") is not None:
                message = {**message, "content": text}
            # Some serving configurations omit reasoning parsers and remove
            # special delimiters from content. Exact tokens retain the boundary.
            semantic_ids = response_ids[:-1] if _ends_turn(tokenizer, response_ids, stop_reason) else response_ids
            decoded = tokenizer.decode(semantic_ids, skip_special_tokens=False)
            if any(marker in decoded for pair in REASONING_DELIMITERS for marker in pair):
                answer = final_answer_text(decoded)
                # The answer extractor drops a final `<|eot_id|>`; a length stop keeps the terminator its text kept.
                unended = len(semantic_ids) == len(response_ids)
                if unended and response_ids and response_ids[-1] in _turn_end_tokens(tokenizer):
                    terminator = tokenizer.decode(response_ids[-1:], skip_special_tokens=False)
                    if text.endswith(terminator):
                        answer = answer.removesuffix(terminator) + terminator
                text = answer
                if not message.get("tool_calls"):
                    message = {**message, "content": text}
            logprob_items = (choice.get("logprobs") or {}).get("content")
            response_logprobs = (
                [float(item["logprob"]) for item in logprob_items] if logprob_items is not None else None
            )
            selected = None
            if requested_top_k is not None and logprob_items is not None:
                if len(logprob_items) != len(response_ids):
                    raise ValueError("chat response top-K rows must align with exact token IDs")
                selected = [
                    select_chat_response_topk(item.get("top_logprobs") or [], requested_top_k) for item in logprob_items
                ]
            token_budget = chat_options.get("max_completion_tokens")
            if (
                stop_reason == "tool_calls"
                and token_budget is not None
                and len(response_ids) >= token_budget
                and choice.get("stop_reason") is None
                and len(semantic_ids) == len(response_ids)
            ):
                # A tool parser can replace the backend's output-budget stop reason.
                stop_reason = "length"
            reasoning_violation, reasoning_violation_token = _reasoning_violation(
                tokenizer, response_ids, decoded, stop_reason
            )
            closure_violations = ()
            if self._compiler.enabled:
                closure_violations = _chat_closure_violations(
                    tokenizer,
                    response_ids,
                    decoded,
                    stop_reason,
                    prompt_ids,
                    chat_options.get("tools") or (),
                    submission_schema,
                )
            return _ChatResult(
                prompt_ids,
                response_ids,
                response_logprobs,
                None if selected is None else [ids for ids, _ in selected],
                None if selected is None else [scores for _, scores in selected],
                text,
                stop_reason,
                message,
                token_budget,
                _choice_routed_experts(choice, prompt_ids, response_ids),
                choice.get(CHOICE_POLICY_STEPS_KEY),
                reasoning_violation,
                reasoning_violation_token,
                closure_violations,
            )

        results = await asyncio.gather(
            *(
                generate_one(messages, row_options, session_id, continuation, schema)
                for messages, row_options, session_id, continuation, schema in zip(
                    prompts,
                    options,
                    session_ids,
                    continuations,
                    submission_schemas,
                    strict=True,
                )
            )
        )
        return _assemble_chat_results(results)
