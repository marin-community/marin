# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve OpenAI HTTP requests and vLLM gRPC generation on one inference queue."""

import asyncio
import collections
import collections.abc
import logging
import math
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Union, cast

import grpc
import haliax as hax
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import jax.random as jrandom
import numpy as np
from pydantic import BaseModel, Field
import uvicorn
from fastapi import FastAPI, HTTPException, Request as HttpRequest
from fastapi.responses import StreamingResponse
from openai.types import Completion, CompletionUsage, Model
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice as ChatCompletionChoice
from openai.types.chat.chat_completion import ChoiceLogprobs
from openai.types.chat.chat_completion_chunk import Choice as ChatCompletionChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_chunk import ChoiceLogprobs as ChunkChoiceLogprobs
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_token_logprob import ChatCompletionTokenLogprob
from openai.types.completion_choice import CompletionChoice, Logprobs
from levanter.inference import inference_pb2 as pb, inference_pb2_grpc
from levanter.inference.engine import (
    GenerationResult,
    InferenceEngine,
    InferenceEngineConfig,
    Request,
    TokenSequenceLogprobs,
)
from levanter.inference.jit_scheduler import FinishReason, SeqDecodingParams, format_finish_reason
from levanter.inference.openai_protocol import (
    ChatCompletionRequest,
    ChatMessage,
    ChatTokenizeRequest,
    ChatTokenizeResponse,
    CompletionRequest,
    MAX_POLICY_ID_LENGTH,
    TokenList,
    TokensRequest,
    TokensResponse,
)
from levanter.inference.utils import INVALID
from levanter.layers.sampler import LogprobMode
from levanter.models.lm_model import LmHeadModel
from levanter.tokenizers import MarinTokenizer
from levanter.trainer import TrainerConfig

logger = logging.getLogger(__name__)

POLICY_MISMATCH = "The requested policy is no longer active"
CONTROL_SUCCESS = {"status": "ok"}


DEFAULT_MODEL_NAME = "levanter"
VLLM_DEFAULT_MAX_NEW_TOKENS = 20
RESERVED_CHAT_TEMPLATE_KWARGS = frozenset(
    {"add_generation_prompt", "chat_template", "continue_final_message", "return_dict", "tokenize"}
)


@dataclass
class InferenceServerConfig:
    """Configuration for the HTTP and optional gRPC listeners."""

    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    tokenizer: str | None = None

    # Inference service/memory layout configuration
    service: InferenceEngineConfig = field(default_factory=lambda: InferenceEngineConfig(4096))

    model_name: str = DEFAULT_MODEL_NAME
    """Model id this server advertises from ``/v1/models``."""
    initial_policy_id: str | None = None
    """Immutable weight identity supplied by the publisher."""

    # Default generation parameters for API
    temperature: float = 0.7
    seed: int = 42

    batch_timeout: float = 0.1  # seconds to wait for more requests before processing batch

    shutdown_timeout: float = 30.0  # seconds for the inference and batch workers to exit

    host: str = "localhost"
    port: int = 0  # auto-assign port
    grpc_port: int | None = None
    """Optional exact-token gRPC listener on the same host. Use 0 for an ephemeral port."""


@dataclass
class InferenceRequest:
    """Internal request structure for the inference thread"""

    request_id: str
    queue_id: int
    prompt_tokens: List[int]
    max_tokens: int
    temperature: float
    top_p: float | None
    stop_tokens: List[List[int]] | None
    seed: int | None
    future: asyncio.Future
    abort_event: threading.Event = field(default_factory=threading.Event)
    n_generations: int = 1
    echo_logprobs_top_k: int | None = None
    expected_policy_id: str | None = None
    ignore_eos: bool = False


@dataclass
class InferenceResponse:
    """Internal response structure for the inference thread"""

    request_id: str
    text: str
    tokens: List[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: FinishReason
    logprobs: Optional[List[float]] = None
    echo_token_ids: List[int] | None = None
    echo_logprobs: TokenSequenceLogprobs | None = None
    model_version: int = 0
    policy_id: str | None = None


class PauseGenerationRequest(BaseModel):
    mode: Literal["abort"]
    clear_cache: Literal[True]


class AbortRequest(BaseModel):
    request_ids: list[str] = Field(min_length=1)


class PolicyMismatchError(ValueError):
    """The requested policy ID differs from the active policy ID."""


class InferenceBatch(list):
    def num_seqs(self) -> int:
        return sum(req.n_generations for req in self)

    def total_tokens(self) -> int:
        return sum(len(req.prompt_tokens) + req.max_tokens for req in self)


# A callback which replaces the current model.
WeightSource = collections.abc.Callable[[LmHeadModel], LmHeadModel]


def _fetch_all_from_queue(q: queue.Queue, timeout: float) -> List:
    """Fetch all items from `q` which arrive within `timeout` seconds."""
    deadline = time.time() + timeout
    items = []
    while time.time() < deadline:
        try:
            item = q.get(timeout=max(0, deadline - time.time()))
            items.append(item)
        except queue.Empty:
            break
    return items


def _encode_stop_tokens(stop: Union[str, List[str], None], tokenizer: MarinTokenizer) -> List[List[int]] | None:
    """Tokenize each stop string as a separate sequence."""
    if not stop:
        return None
    stop_list = [stop] if isinstance(stop, str) else stop
    sequences = [tokenizer.encode(text, add_special_tokens=False) for text in stop_list]
    return [seq for seq in sequences if seq] or None


class InferenceContext:
    """Background thread that manages the InferenceEngine and processes requests"""

    def __init__(
        self,
        model: LmHeadModel,
        tokenizer,
        engine: InferenceEngine,
        config: InferenceServerConfig,
        *,
        mesh: Mesh | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.engine = engine
        self.config = config
        self.mesh = config.trainer.device_mesh if mesh is None else mesh
        self.request_queue: queue.Queue[InferenceRequest] = queue.Queue()
        self.batch_queue: queue.Queue[InferenceBatch] = queue.Queue()
        self.shutdown_event = threading.Event()
        self.model_lock = threading.Lock()
        self._publication_lock = threading.Lock()
        self._publication_pending = threading.Event()
        self._paused = threading.Event()
        self._model_version = 0
        self._policy_id = config.initial_policy_id
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.batch_thread = threading.Thread(target=self._batch_processing_loop, daemon=True)
        self._next_request_id = 0
        self._requests_lock = threading.Lock()
        self._http_requests: dict[str, threading.Event] = {}
        self._queued_requests: dict[int, InferenceRequest] = {}

    def start(self):
        """Start the inference and batch processing threads"""
        logger.info("Starting inference context...")
        self.inference_thread.start()
        self.batch_thread.start()

    def shutdown(self):
        """Signal shutdown and raise TimeoutError if a worker misses the shared deadline."""
        logger.info("Shutting down inference context.")
        self.shutdown_event.set()
        deadline = time.monotonic() + self.config.shutdown_timeout
        workers = (("admission", self.inference_thread), ("generation", self.batch_thread))
        for _, worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        active_workers = [name for name, worker in workers if worker.is_alive()]
        if active_workers:
            names = ", ".join(active_workers)
            raise TimeoutError(f"Inference workers still active after the shutdown deadline: {names}")

    def unload(self):
        """Unload the inference model to free up resources."""
        logger.info("Unloading inference model...")
        with self.model_lock:
            # pyrefly: ignore[bad-assignment]  # unload() deliberately clears the model; reload() restores it
            self.model = None
            self.engine = None  # type: ignore[assignment]
        logger.info("Inference model unloaded.")

    def pause_generation(self) -> None:
        """Abort outstanding generation and wait for the serving cache to clear."""
        with self._publication_lock:
            with self._requests_lock:
                self._paused.set()
                for request in self._queued_requests.values():
                    request.abort_event.set()
                    self._abort_queued_request(request)
                self._queued_requests.clear()
            with (
                self.model_lock,
                hax.partitioning.set_mesh(self.mesh),
                hax.axis_mapping(self.config.trainer.compute_axis_mapping),
            ):
                self.engine.reset()
                jax.block_until_ready(self.engine.gen_state)

    def resume_generation(self) -> None:
        """Reopen admission after any in-flight pause or publication completes."""
        with self._publication_lock, self._requests_lock:
            self._paused.clear()

    def reload(
        self, weight_callback: WeightSource, *, expected_version: int | None = None, policy_id: str | None = None
    ) -> int:
        """Install new weights and return the serving version after resetting the cache."""
        with self._publication_lock:
            self._publication_pending.set()
            try:
                with self.model_lock:
                    if expected_version is not None and expected_version != self._model_version:
                        raise ValueError(f"Expected model version {expected_version}, serving {self._model_version}")
                    if policy_id is not None and (
                        not 0 < len(policy_id) <= MAX_POLICY_ID_LENGTH or policy_id == self._policy_id
                    ):
                        raise ValueError("A weight update requires a new, nonempty policy ID")

                    with (
                        hax.partitioning.set_mesh(self.mesh),
                        hax.axis_mapping(self.config.trainer.compute_axis_mapping),
                    ):
                        model = weight_callback(self.model)
                        engine = InferenceEngine.from_model_with_config(
                            model=model,
                            tokenizer=self.tokenizer,
                            config=self.config.service,
                            axis_resources=self.config.trainer.compute_axis_mapping,
                        )
                    self.model, self.engine = model, engine
                    with self._requests_lock:
                        self._model_version += 1
                        self._policy_id = policy_id
                    return self._model_version
            finally:
                self._publication_pending.clear()

    def submit_request(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        stop_tokens: List[List[int]] | None,
        seed: int | None,
        future: asyncio.Future,
        n_generations: int = 1,
        echo_logprobs_top_k: int | None = None,
        *,
        abort_event: threading.Event | None = None,
        expected_policy_id: str | None = None,
        ignore_eos: bool = False,
        request_id: str = "",
    ) -> str:
        """Submit a request to the inference queue."""
        assert self.shutdown_event.is_set() is False, "InferenceContext is shut down"
        with self._requests_lock:
            queue_id = self._next_request_id
            self._next_request_id += 1
            request_id = request_id or f"req_{queue_id}"

            request = InferenceRequest(
                request_id=request_id,
                queue_id=queue_id,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_tokens=stop_tokens,
                seed=seed,
                future=future,
                abort_event=abort_event if abort_event is not None else threading.Event(),
                n_generations=n_generations,
                echo_logprobs_top_k=echo_logprobs_top_k,
                expected_policy_id=expected_policy_id,
                ignore_eos=ignore_eos,
            )
            if self._paused.is_set() or request.abort_event.is_set():
                self._abort_queued_request(request)
            else:
                self._queued_requests[queue_id] = request
                self.request_queue.put(request)
            return request_id

    @asynccontextmanager
    async def http_generation(self, request: HttpRequest) -> collections.abc.AsyncIterator[threading.Event]:
        """Track a generation and cancel it if the HTTP client disconnects."""
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        event = threading.Event()
        with self._requests_lock:
            if request_id in self._http_requests:
                raise HTTPException(status_code=409, detail="Request ID is already active")
            self._http_requests[request_id] = event

        async def wait_for_disconnect() -> None:
            while (await request.receive())["type"] != "http.disconnect":
                pass
            self.abort([request_id])

        disconnect = asyncio.create_task(wait_for_disconnect())
        try:
            yield event
        except BaseException:
            self.abort([request_id])
            raise
        finally:
            disconnect.cancel()
            with self._requests_lock:
                del self._http_requests[request_id]
            with suppress(asyncio.CancelledError):
                await disconnect

    def abort(self, request_ids: collections.abc.Sequence[str]) -> None:
        """Abort queued or running generation for the supplied HTTP request IDs."""
        with self._requests_lock:
            for request_id in request_ids:
                event = self._http_requests.get(request_id)
                if event is not None:
                    event.set()
            cancelled = [request for request in self._queued_requests.values() if request.abort_event.is_set()]
            for request in cancelled:
                del self._queued_requests[request.queue_id]
                self._abort_queued_request(request)

    def _abort_queued_request(self, request: InferenceRequest) -> None:
        if request.expected_policy_id is not None and request.expected_policy_id != self._policy_id:
            self._resolve_request(request, PolicyMismatchError(POLICY_MISMATCH))
            return
        self._resolve_request(
            request,
            [
                InferenceResponse(
                    request_id=request.request_id,
                    text="",
                    tokens=[],
                    logprobs=[],
                    prompt_tokens=len(request.prompt_tokens),
                    completion_tokens=0,
                    finish_reason=FinishReason.ABORT,
                    model_version=self._model_version,
                    policy_id=self._policy_id,
                )
                for _ in range(request.n_generations)
            ],
        )

    def _inference_loop(self) -> None:
        """Collect requests from the serving and batch them into batches of appropriate size for inference."""
        logger.info("Inference thread started")

        while not self.shutdown_event.is_set():
            requests: list[InferenceRequest] = _fetch_all_from_queue(self.request_queue, self.config.batch_timeout)
            if not requests:
                continue

            batch = InferenceBatch()
            max_tokens_per_batch = self.engine.config.page_size * self.engine.config.max_pages  # type: ignore
            for r in requests:
                if r.abort_event.is_set():
                    continue
                if (
                    batch.num_seqs() + r.n_generations <= self.engine.config.max_seqs
                    and batch.total_tokens() + (len(r.prompt_tokens) + r.max_tokens) <= max_tokens_per_batch
                ):
                    batch.append(r)
                else:
                    if batch:
                        self.batch_queue.put(batch)
                    batch = InferenceBatch([r])

            if batch:
                self.batch_queue.put(batch)

        logger.info("Inference thread shutting down")

    def _batch_processing_loop(self) -> None:
        waiting: collections.deque[InferenceRequest] = collections.deque()

        def poll(capacity: int) -> InferenceBatch:
            if not waiting:
                try:
                    waiting.extend(self.batch_queue.get_nowait())
                except queue.Empty:
                    return InferenceBatch()
            admitted = InferenceBatch()
            while waiting and capacity >= waiting[0].n_generations:
                request = waiting.popleft()
                admitted.append(request)
                capacity -= request.n_generations
            return admitted

        while not self.shutdown_event.is_set():
            if waiting:
                batch = InferenceBatch(waiting)
                waiting.clear()
            else:
                try:
                    batch = self.batch_queue.get(timeout=1)
                except queue.Empty:
                    continue
            try:
                # A waiting publication gets a chance to acquire the model lock
                # before the next generation window starts.
                with self._publication_lock:
                    pass
                with (
                    self.model_lock,
                    hax.partitioning.set_mesh(self.mesh),
                    hax.axis_mapping(self.config.trainer.compute_axis_mapping),
                ):
                    self._execute_batch(batch, poll)
            except Exception as exc:
                logger.exception("Inference window failed")
                for request in batch:
                    self._resolve_request(request, exc)

    def _filter_policy_requests(self, requests: InferenceBatch) -> InferenceBatch:
        admitted = InferenceBatch()
        for request in requests:
            with self._requests_lock:
                queued = self._queued_requests.pop(request.queue_id, None)
                if queued is not None and request.abort_event.is_set():
                    self._abort_queued_request(request)
                    continue
            if queued is None or request.future.cancelled():
                continue
            if request.expected_policy_id is not None and request.expected_policy_id != self._policy_id:
                self._resolve_request(request, PolicyMismatchError(POLICY_MISMATCH))
            else:
                admitted.append(request)
        return admitted

    @staticmethod
    def _resolve_request(request: InferenceRequest, outcome: list[InferenceResponse] | Exception) -> None:
        def resolve() -> None:
            if request.future.done():
                return
            if isinstance(outcome, Exception):
                request.future.set_exception(outcome)
            else:
                request.future.set_result(outcome)

        request.future.get_loop().call_soon_threadsafe(resolve)

    @staticmethod
    def _engine_request(request: InferenceRequest, request_id: int) -> Request:
        stop_ids = None
        if request.stop_tokens:
            width = max(map(len, request.stop_tokens))
            padded = [[INVALID] * (width - len(seq)) + seq for seq in request.stop_tokens]
            stop_ids = hax.named(jnp.asarray(padded, dtype=jnp.int32), ("stop_seq", "position"))
        seed = request.seed
        if seed is None:
            seed = np.random.default_rng().integers(np.iinfo(np.uint32).max, endpoint=True, dtype=np.uint32)
        params = SeqDecodingParams(
            max_num_tokens=jnp.asarray(len(request.prompt_tokens) + request.max_tokens, dtype=jnp.int32),
            stop_tokens=stop_ids,
            temperature=jnp.asarray(request.temperature, dtype=jnp.float32),
            top_p=jnp.asarray(1.0 if request.top_p is None else request.top_p, dtype=jnp.float32),
            key=jrandom.PRNGKey(seed),
            ignore_eos=request.ignore_eos,
        )
        return Request(request.prompt_tokens, request_id, params, request.n_generations)

    def _execute_batch(self, requests: InferenceBatch, poll: collections.abc.Callable[[int], InferenceBatch]) -> None:
        if not self.engine:
            raise RuntimeError("Inference engine is not initialized.")
        outstanding: dict[int, InferenceRequest] = {}
        next_id = 0

        def admit(batch: InferenceBatch) -> list[Request]:
            nonlocal next_id
            admitted = []
            for request in self._filter_policy_requests(batch):
                try:
                    engine_request = self._engine_request(request, next_id)
                except Exception as exc:
                    self._resolve_request(request, exc)
                    continue
                outstanding[next_id] = request
                admitted.append(engine_request)
                next_id += 1
            return admitted

        def receive(capacity: int) -> list[Request]:
            if self._paused.is_set() or self._publication_pending.is_set() or self.shutdown_event.is_set():
                return []
            return admit(poll(capacity))

        def complete(request_id: int, result: GenerationResult) -> None:
            request = outstanding.pop(request_id)
            if request.future.cancelled():
                return
            try:
                self._complete_request(request, result)
            except Exception as exc:
                self._resolve_request(request, exc)

        def should_abort(request_id: int) -> bool:
            request = outstanding[request_id]
            return self._paused.is_set() or request.abort_event.is_set() or request.future.cancelled()

        try:
            initial = admit(requests)
            self.engine.generate_continuously(
                initial,
                on_complete=complete,
                poll_requests=receive,
                should_abort=should_abort,
            )
        except Exception as exc:
            for request in outstanding.values():
                self._resolve_request(request, exc)
            raise

    def _complete_request(self, request: InferenceRequest, result: GenerationResult) -> None:
        outputs = []
        for index, tokens in enumerate(result.tokens):
            echo_token_ids = echo_logprobs = None
            if request.echo_logprobs_top_k is not None and (
                tokens or result.finish_reasons[index] != FinishReason.ABORT
            ):
                echo_token_ids = request.prompt_tokens + tokens
                echo_logprobs = self.engine.score_token_logprobs(echo_token_ids, request.echo_logprobs_top_k)
            outputs.append(
                InferenceResponse(
                    request_id=request.request_id,
                    text=self.tokenizer.decode(tokens, skip_special_tokens=True),
                    tokens=tokens,
                    prompt_tokens=len(request.prompt_tokens),
                    completion_tokens=len(tokens),
                    finish_reason=result.finish_reasons[index],
                    logprobs=result.logprobs[index] if result.logprobs is not None else None,
                    model_version=self._model_version,
                    policy_id=self._policy_id,
                    echo_token_ids=echo_token_ids,
                    echo_logprobs=echo_logprobs,
                )
            )

        self._resolve_request(request, outputs)


def _health_check() -> dict:
    """Health check endpoint."""
    return {"status": "healthy", "service": "levanter-inference"}


def _sse_event(payload: str) -> str:
    return f"data: {payload}\n\n"


def _chat_completion_events(completion: ChatCompletion) -> collections.abc.Iterator[str]:
    """Render a finished chat completion as an OpenAI server-sent-event stream.

    The engine returns each generation whole, so a choice is delivered as one content chunk
    followed by a chunk carrying its finish reason: the events are well-formed but not
    incremental, and a client sees the whole completion in the first delta it receives.
    """
    for choice in completion.choices:
        logprobs = (
            ChunkChoiceLogprobs(content=choice.logprobs.content, refusal=choice.logprobs.refusal)
            if choice.logprobs is not None
            else None
        )
        content = ChatCompletionChunkChoice(
            index=choice.index,
            delta=ChoiceDelta(role="assistant", content=choice.message.content),
            logprobs=logprobs,
        )
        finish = ChatCompletionChunkChoice(index=choice.index, delta=ChoiceDelta()).model_copy(
            update={"finish_reason": choice.finish_reason}
        )
        for chunk_choice in (content, finish):
            chunk = ChatCompletionChunk(
                id=completion.id,
                object="chat.completion.chunk",
                created=completion.created,
                model=completion.model,
                choices=[chunk_choice],
            )
            yield _sse_event(chunk.model_dump_json())
    yield _sse_event("[DONE]")


def _completion_events(completion: Completion) -> collections.abc.Iterator[str]:
    """Render a finished text completion as an OpenAI server-sent-event stream.

    The streaming and non-streaming completion payloads share a shape, so each choice rides
    its own event. As with chat, the events are well-formed but not incremental.
    """
    for choice in completion.choices:
        chunk = Completion(
            id=completion.id,
            object="text_completion",
            created=completion.created,
            model=completion.model,
            choices=[choice],
        )
        yield _sse_event(chunk.model_dump_json())
    yield _sse_event("[DONE]")


def _decoded_token_pieces(tokenizer: MarinTokenizer, token_ids: List[int]) -> List[str]:
    return [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in token_ids]


def _token_text_offsets(tokens: List[str]) -> List[int]:
    offsets = []
    offset = 0
    for token in tokens:
        offsets.append(offset)
        offset += len(token)
    return offsets


@dataclass(frozen=True)
class CompletionLogprobData:
    tokens: List[str]
    token_logprobs: List[float]
    top_logprobs: List[dict[str, float]]
    text_offset: List[int]


def _completion_logprobs(
    tokenizer: MarinTokenizer,
    token_ids: List[int],
    sequence_logprobs: TokenSequenceLogprobs,
) -> CompletionLogprobData:
    tokens = _decoded_token_pieces(tokenizer, token_ids)
    if len(tokens) != len(sequence_logprobs.token_logprobs):
        raise ValueError(f"Expected {len(tokens)} token logprobs, got {len(sequence_logprobs.token_logprobs)}")
    if len(tokens) != len(sequence_logprobs.top_token_logprobs):
        raise ValueError(
            f"Expected {len(tokens)} top-logprob entries, got {len(sequence_logprobs.top_token_logprobs)}"
        )

    top_logprobs = [
        {
            tokenizer.decode([token_id], skip_special_tokens=False): logprob
            for token_id, logprob in token_logprobs.items()
        }
        for token_logprobs in sequence_logprobs.top_token_logprobs
    ]
    return CompletionLogprobData(
        tokens=tokens,
        token_logprobs=sequence_logprobs.token_logprobs,
        top_logprobs=top_logprobs,
        text_offset=_token_text_offsets(tokens),
    )


def _generation_options_error(
    config: InferenceEngineConfig, num_choices: int, stops: list[list[int]] | None, vocab_size: int
) -> str | None:
    if not 1 <= num_choices <= config.max_seqs:
        return "Requested choices exceed the configured capacity"
    if stops and (
        len(stops) > config.max_stop_seqs
        or any(not 0 < len(sequence) <= config.max_stop_tokens for sequence in stops)
        or any(not 0 <= token < vocab_size for sequence in stops for token in sequence)
    ):
        return "Stop tokens exceed the configured capacity or vocabulary"
    return None


def _format_completion_choice(
    tokenizer: MarinTokenizer,
    request: CompletionRequest,
    prefix: str,
    generation: InferenceResponse,
    index: int,
    score_mode: LogprobMode,
) -> CompletionChoice:
    choice_text = prefix + generation.text

    logprobs = None
    if request.echo and request.logprobs and (generation.tokens or generation.finish_reason != FinishReason.ABORT):
        if generation.echo_token_ids is None or generation.echo_logprobs is None:
            raise RuntimeError("Echo logprobs requested but missing from generation result.")
        echo_logprobs = _completion_logprobs(
            tokenizer,
            generation.echo_token_ids,
            generation.echo_logprobs,
        )
        logprobs = Logprobs(
            tokens=echo_logprobs.tokens,
            token_logprobs=echo_logprobs.token_logprobs,
            text_offset=echo_logprobs.text_offset,
            top_logprobs=echo_logprobs.top_logprobs,
        )
    elif not request.echo and request.logprobs is not None:
        tokens = []
        token_logprobs = []
        for token_id, score in zip(generation.tokens, generation.logprobs or [], strict=True):
            tokens.append(tokenizer.convert_ids_to_tokens(token_id))
            token_logprobs.append(float(score))
        logprobs = Logprobs(tokens=tokens, token_logprobs=token_logprobs)

    choice = CompletionChoice.model_construct(
        text=choice_text,
        index=index,
        finish_reason=format_finish_reason(generation.finish_reason),
        logprobs=logprobs,
    )
    if request.return_token_ids:
        metadata = {
            "token_ids": generation.tokens,
            "model_version": generation.model_version,
            "policy_id": generation.policy_id,
        }
        if not request.echo and request.logprobs is not None:
            metadata["logprob_mode"] = score_mode
        choice = choice.model_copy(update=metadata)
    return choice


def _completion_prompts(
    prompt: str | list[str] | list[int] | list[list[int]],
) -> collections.abc.Sequence[str | list[int]]:
    if isinstance(prompt, str):
        return [prompt]
    if not prompt:
        raise HTTPException(status_code=400, detail="A completion request needs at least one prompt")
    if isinstance(prompt[0], int):
        return [cast(list[int], prompt)]
    return cast(list[str] | list[list[int]], prompt)


async def _create_completion(
    ctx: InferenceContext, request: CompletionRequest, abort_event: threading.Event | None = None
) -> Completion:
    """Create a text completion using OpenAI API format."""
    try:
        prompts = _completion_prompts(request.prompt)

        stop_tokens = _encode_stop_tokens(request.stop, ctx.tokenizer)
        if request.stop_token_ids:
            stop_tokens = (stop_tokens or []) + [[token] for token in request.stop_token_ids]
        config = ctx.config.service
        n = request.n or 1
        if request.echo and request.expected_logprob_mode is not None:
            raise HTTPException(status_code=400, detail="expected_logprob_mode applies to sampled scores without echo")
        if request.expected_logprob_mode is not None and request.expected_logprob_mode != config.logprob_mode:
            raise HTTPException(status_code=400, detail="The server is configured for a different logprob mode")
        if error := _generation_options_error(config, n, stop_tokens, ctx.model.Vocab.size):
            raise HTTPException(status_code=400, detail=error)

        # Create futures for all prompts
        futures = []
        choices = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        prompt_token_lists: List[List[int]] = []
        prefixes: list[str] = []
        echo_logprobs_top_k = int(request.logprobs) if request.echo and request.logprobs else None

        for prompt in prompts:
            if isinstance(prompt, str):
                prompt_tokens = ctx.tokenizer.encode(prompt, add_special_tokens=False)
                prefix = prompt if request.echo else ""
            else:
                prompt_tokens = prompt
                if min(prompt_tokens, default=-1) < 0 or max(prompt_tokens, default=-1) >= ctx.model.Vocab.size:
                    raise HTTPException(status_code=400, detail="Prompt contains an out-of-vocabulary token")
                if request.max_tokens < 1 or len(prompt_tokens) + request.max_tokens > config.max_seq_len:
                    raise HTTPException(
                        status_code=400, detail="Prompt and generation must fit the configured context"
                    )
                prefix = ctx.tokenizer.decode(prompt_tokens, skip_special_tokens=False) if request.echo else ""
            prefixes.append(prefix)
            scored_token_budget = len(prompt_tokens) + request.max_tokens
            if echo_logprobs_top_k is not None and scored_token_budget > config.max_seq_len:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "echo logprobs are not supported when prompt tokens plus max_tokens exceeds "
                        f"max_seq_len={config.max_seq_len}"
                    ),
                )
            if error := config.prompt_length_error(len(prompt_tokens)):
                raise HTTPException(status_code=400, detail=error)
            prompt_token_lists.append(prompt_tokens)
            total_prompt_tokens += len(prompt_tokens)

        for prompt_tokens in prompt_token_lists:
            # Create future for this request
            future: asyncio.Future = asyncio.Future()
            futures.append(future)

            # Submit to inference thread
            ctx.submit_request(
                prompt_tokens=prompt_tokens,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stop_tokens=stop_tokens,
                seed=request.seed,
                future=future,
                n_generations=n,
                echo_logprobs_top_k=echo_logprobs_top_k,
                abort_event=abort_event,
                expected_policy_id=request.expected_policy_id,
                ignore_eos=request.ignore_eos,
            )

        # Wait for all results
        results: List[List[InferenceResponse]] = await asyncio.gather(*futures)

        # Format responses
        choice_idx = 0
        for prefix, result in zip(prefixes, results, strict=True):
            for generation in result:
                choice = _format_completion_choice(
                    ctx.tokenizer, request, prefix, generation, choice_idx, config.logprob_mode
                )
                choices.append(choice)
                total_completion_tokens += generation.completion_tokens
                choice_idx += 1

        return Completion(
            id=f"cmpl-{uuid.uuid4().hex[:8]}",
            object="text_completion",
            created=int(time.time()),
            model=request.model,
            choices=choices,
            usage=CompletionUsage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
        )

    except PolicyMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error in completion.", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _compute_tokens(
    messages: list[ChatMessage],
    tokenizer: MarinTokenizer,
    tools: list[dict[str, object]] | None = None,
    chat_template_kwargs: dict[str, object] | None = None,
    *,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> List[int]:
    """Encode a conversation with the tokenizer's chat template.

    A model with no chat template cannot represent a conversation, so a chat request against one
    is rejected rather than rendered into some invented format the model never saw. Base and
    midtrained checkpoints are served through ``/v1/completions`` instead.
    """
    if tokenizer.chat_template is None:
        raise HTTPException(
            status_code=400,
            detail="This model has no chat template; use /v1/completions, or serve it with a chat template.",
        )
    dict_messages = [msg.model_dump(exclude_none=True) for msg in messages]
    template_kwargs = dict(chat_template_kwargs or {})
    overridden = sorted(RESERVED_CHAT_TEMPLATE_KWARGS.intersection(template_kwargs))
    if overridden:
        names = ", ".join(overridden)
        raise HTTPException(status_code=400, detail=f"chat_template_kwargs may not override: {names}")
    if tools is not None:
        template_kwargs["tools"] = tools
    # return_dict=False pins the token ids to a flat list; tokenizers otherwise hand back a
    # BatchEncoding here, which is the shape the rest of this module cannot use.
    result = tokenizer.apply_chat_template(
        dict_messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
        return_dict=False,
        **template_kwargs,
    )
    assert isinstance(result, list)
    return result


async def _fetch_tokens(ctx: InferenceContext, request: TokensRequest) -> TokensResponse:
    """Fetch tokenized prompts after system prompt injection and encoding."""
    try:
        results = []
        for messages in request.message_list:
            token_ids = _compute_tokens(messages, ctx.tokenizer)
            results.append(TokenList(tokens=token_ids))

        return TokensResponse(results=results)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error in tokenization.", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def _create_chat_completion(
    ctx: InferenceContext, request: ChatCompletionRequest, abort_event: threading.Event | None = None
) -> ChatCompletion:
    """Create a chat completion using OpenAI API format."""
    try:
        # Convert Pydantic models to dicts for tokenizer
        prompt_tokens = _compute_tokens(
            request.messages,
            ctx.tokenizer,
            request.tools,
            request.chat_template_kwargs,
        )

        if error := ctx.config.service.prompt_length_error(len(prompt_tokens)):
            raise HTTPException(status_code=400, detail=error)
        stop_tokens = _encode_stop_tokens(request.stop, ctx.tokenizer)
        num_choices = request.n or 1
        if error := _generation_options_error(ctx.config.service, num_choices, stop_tokens, ctx.model.Vocab.size):
            raise HTTPException(status_code=400, detail=error)

        # Create future and submit request
        future: asyncio.Future = asyncio.Future()
        ctx.submit_request(
            prompt_tokens=prompt_tokens,
            max_tokens=(
                request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
            ),
            temperature=request.temperature,
            top_p=request.top_p,
            stop_tokens=stop_tokens,
            seed=request.seed,
            future=future,
            n_generations=num_choices,
            abort_event=abort_event,
        )

        # Wait for result
        results: List[InferenceResponse] = await future

        # Format response
        choices = []
        total_completion_tokens = 0

        for i, generation in enumerate(results):
            # Format logprobs if available
            logprobs = None
            if request.logprobs:
                generated_tokens = generation.tokens

                # Create content logprobs in OpenAI format
                content_logprobs = []
                assert generation.logprobs is not None, "Logprobs requested but missing in generation result"
                for token_id, lp in zip(generated_tokens, generation.logprobs, strict=True):
                    # Use convert_ids_to_tokens to preserve BPE format (e.g., Ġ for spaces)
                    # This allows the client to round-trip: convert_tokens_to_ids(token_str) == token_id
                    token_str = ctx.tokenizer.convert_ids_to_tokens(token_id)
                    content_logprobs.append(
                        ChatCompletionTokenLogprob(
                            token=token_str,
                            logprob=float(lp),
                            bytes=list(token_str.encode("utf-8")),
                            top_logprobs=[],
                        )
                    )

                logprobs = ChoiceLogprobs(content=content_logprobs)

            choices.append(
                ChatCompletionChoice.model_construct(
                    index=i,
                    message=ChatCompletionMessage(role="assistant", content=generation.text),
                    finish_reason=format_finish_reason(generation.finish_reason),
                    logprobs=logprobs,
                )
            )
            total_completion_tokens += generation.completion_tokens

        response = ChatCompletion(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            object="chat.completion",
            created=int(time.time()),
            model=request.model,
            choices=choices,
            usage=CompletionUsage(
                prompt_tokens=len(prompt_tokens),
                completion_tokens=total_completion_tokens,
                total_tokens=len(prompt_tokens) + total_completion_tokens,
            ),
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat completion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _unsupported_grpc_option(request: pb.GenerateRequest) -> str | None:
    """Reject options that would change inference or omit requested results."""
    if request.capture_router_replay or request.HasField("expected_policy_id"):
        return "Router replay and policy binding"
    if request.sampling.top_k or request.sampling.min_p or request.decoding.ListFields():
        return "Additional sampling and decoding constraints"
    stopping = request.stopping
    if stopping.stop_strings or stopping.min_new_tokens or stopping.ignore_eos or stopping.include_stop_strings:
        return "String stops, minimum length and EOS overrides"
    options = request.response
    if options.prompt_logprobs or options.HasField("prompt_candidates") or options.HasField("output_candidates"):
        return "Prompt or candidate logprobs"
    if options.HasField("skip_special_tokens") and not options.skip_special_tokens:
        return "Decoding special tokens"
    if request.media or request.lora_name or request.watermarking:
        return "Multimodal inputs, LoRA and watermarking"
    if request.priority or request.session_id or request.kv.ListFields() or request.truncate_prompt_tokens:
        return "Priority, session, KV and truncation overrides"
    return None


def _grpc_sequence_output(index: int, output: InferenceResponse, options: pb.ResponseOptions) -> pb.SequenceOutput:
    include_text = not options.HasField("output_text") or options.output_text
    return pb.SequenceOutput(
        index=index,
        num_tokens=len(output.tokens),
        token_ids=output.tokens if options.output_token_ids else (),
        text=output.text if include_text else "",
        logprobs=output.logprobs if options.output_logprobs else (),
    )


class _GrpcInference:
    def __init__(self, inference_context: InferenceContext):
        self._inference_context = inference_context

    async def Generate(self, request: pb.GenerateRequest, context: grpc.aio.ServicerContext) -> pb.GenerateResponse:
        if request.sampling.num_sequences > 1:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Use GenerateStream for multiple sequences")
        return await anext(self.GenerateStream(request, context))

    async def GenerateStream(
        self, request: pb.GenerateRequest, context: grpc.aio.ServicerContext
    ) -> collections.abc.AsyncIterator[pb.GenerateResponse]:
        """Emit one complete sequence per choice in request order."""
        ctx = self._inference_context
        if request.model and request.model != ctx.config.model_name:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Unknown model")
        if unsupported := _unsupported_grpc_option(request):
            await context.abort(grpc.StatusCode.UNIMPLEMENTED, f"{unsupported} not supported")

        config = ctx.engine.config
        mode = pb.LOGPROB_MODE_POLICY if config.logprob_mode == LogprobMode.POLICY else pb.LOGPROB_MODE_BEHAVIOR
        if request.expected_logprob_mode not in (pb.LOGPROB_MODE_UNSPECIFIED, mode):
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "Server logprob mode does not match the request")

        if request.HasField("text"):
            prompt = ctx.tokenizer.encode(request.text, add_special_tokens=False)
        else:
            prompt = list(request.token_ids.ids)
        max_tokens = request.stopping.max_new_tokens or VLLM_DEFAULT_MAX_NEW_TOKENS
        sampling = request.sampling
        num_choices = sampling.num_sequences or 1
        temperature = request.temperature  # The vLLM gRPC default is greedy.
        top_p = sampling.top_p or 1.0
        seed = sampling.seed if sampling.HasField("seed") else None
        stops = [[token] for token in request.stopping.stop_token_ids]
        stops.extend(list(sequence.ids) for sequence in request.stopping.stop_sequences)

        if error := config.prompt_length_error(len(prompt)):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, error)
        if len(prompt) + max_tokens > config.max_seq_len:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "Prompt and generation must fit the configured context"
            )
        if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid temperature or top_p")
        if seed is not None and not 0 <= seed < 2**32:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Seed must fit an unsigned 32-bit JAX key")
        vocab_size = ctx.model.Vocab.size
        if any(token >= vocab_size for token in prompt):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Prompt contains an out-of-vocabulary token")
        if error := _generation_options_error(config, num_choices, stops, vocab_size):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, error)

        future = asyncio.get_running_loop().create_future()
        ctx.submit_request(
            prompt,
            max_tokens,
            temperature,
            top_p,
            stops or None,
            seed,
            future,
            n_generations=num_choices,
            request_id=request.request_id,
        )
        try:
            # The inference thread completes the queue's future even when the caller disconnects.
            outputs = await asyncio.shield(future)
        except ValueError:
            logger.exception("Generation failed after request validation")
            await context.abort(grpc.StatusCode.INTERNAL, "Generation failed")

        prompt_info = pb.PromptInfo(
            num_prompt_tokens=len(prompt), token_ids=prompt if request.response.prompt_token_ids else ()
        )
        for index, output in enumerate(outputs):
            if not output.tokens or (
                request.response.output_logprobs and len(output.logprobs or ()) != len(output.tokens)
            ):
                await context.abort(grpc.StatusCode.INTERNAL, "Incomplete generation output")
            yield pb.GenerateResponse(
                prompt_info=prompt_info if index == 0 else None,
                outputs=_grpc_sequence_output(index, output, request.response),
                logprob_mode=mode,
            )


class InferenceServer:
    """Manage the HTTP and gRPC listeners sharing one inference context."""

    _server: uvicorn.Server | None
    app: FastAPI
    config: InferenceServerConfig
    inference_context: InferenceContext

    def __init__(self, config: InferenceServerConfig, inference_context: InferenceContext, app: FastAPI):
        """Initialize the inference server with pre-built components.

        Use InferenceServer.create() to build a new server instance.
        """
        self.config = config
        self.inference_context = inference_context
        self.app = app
        self._server = None

    @staticmethod
    def create(
        config: InferenceServerConfig,
        model: LmHeadModel,
        tokenizer: MarinTokenizer,
        *,
        mesh: Mesh | None = None,
    ) -> "InferenceServer":
        """Create and initialize a new InferenceServer.

        This factory method loads the model, tokenizer, and creates all necessary
        components for the inference server.
        """
        mesh = config.trainer.device_mesh if mesh is None else mesh
        with hax.partitioning.set_mesh(mesh):
            service = InferenceEngine.from_model_with_config(
                model=model,
                tokenizer=tokenizer,
                config=config.service,
                axis_resources=config.trainer.compute_axis_mapping,
            )

        # Create and start inference thread
        inference_context = InferenceContext(model, tokenizer, service, config, mesh=mesh)
        inference_context.start()

        # Create FastAPI app with initialized context
        app = InferenceServer._create_app(inference_context)
        return InferenceServer(config, inference_context, app)

    @staticmethod
    def _create_app(inference_context: InferenceContext) -> FastAPI:
        """Create and configure the FastAPI application."""
        config = inference_context.config

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            if config.grpc_port is None:
                yield
                return
            server = grpc.aio.server()
            inference_pb2_grpc.add_InferenceServicer_to_server(_GrpcInference(inference_context), server)
            host = f"[{config.host}]" if ":" in config.host and not config.host.startswith("[") else config.host
            app.state.grpc_port = server.add_insecure_port(f"{host}:{config.grpc_port}")
            await server.start()
            try:
                yield
            finally:
                await server.stop(grace=0)

        app = FastAPI(title="Levanter Inference Service", version="1.0.0", lifespan=lifespan)
        model_name = config.model_name

        # Register routes with thin wrappers that call helper functions
        @app.get("/health")
        async def health_check():
            return _health_check()

        @app.post("/pause_generation")
        async def pause_generation(_request: PauseGenerationRequest):
            await asyncio.to_thread(inference_context.pause_generation)
            return CONTROL_SUCCESS

        @app.post("/resume_generation")
        async def resume_generation():
            await asyncio.to_thread(inference_context.resume_generation)
            return CONTROL_SUCCESS

        @app.post("/abort")
        async def abort(request: AbortRequest):
            inference_context.abort(request.request_ids)
            return CONTROL_SUCCESS

        @app.get("/v1/models")
        async def list_models() -> dict:
            model = Model(id=model_name, object="model", created=int(time.time()), owned_by="levanter")
            return {
                "object": "list",
                "data": [
                    {**model.model_dump(mode="json"), "max_model_len": inference_context.engine.config.max_seq_len}
                ],
            }

        # A streaming request returns a StreamingResponse, which FastAPI passes through
        # untouched; `response_model` still describes the non-streaming body.
        @app.post("/v1/chat/completions", response_model=ChatCompletion)
        async def create_chat_completion(request: ChatCompletionRequest, raw_request: HttpRequest):
            async with inference_context.http_generation(raw_request) as abort_event:
                completion = await _create_chat_completion(inference_context, request, abort_event)
            if not request.stream:
                return completion
            return StreamingResponse(_chat_completion_events(completion), media_type="text/event-stream")

        @app.post("/v1/completions", response_model=Completion)
        async def create_completion(request: CompletionRequest, raw_request: HttpRequest):
            async with inference_context.http_generation(raw_request) as abort_event:
                completion = await _create_completion(inference_context, request, abort_event)
            if not request.stream:
                return completion
            return StreamingResponse(_completion_events(completion), media_type="text/event-stream")

        @app.post("/v1/tokens", response_model=TokensResponse)
        async def fetch_tokens(request: TokensRequest) -> TokensResponse:
            return await _fetch_tokens(inference_context, request)

        @app.post("/tokenize", response_model=ChatTokenizeResponse)
        async def tokenize_chat(request: ChatTokenizeRequest) -> ChatTokenizeResponse:
            try:
                tokens = _compute_tokens(
                    request.messages,
                    inference_context.tokenizer,
                    request.tools,
                    request.chat_template_kwargs,
                    add_generation_prompt=request.add_generation_prompt,
                    continue_final_message=request.continue_final_message,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return ChatTokenizeResponse(
                tokens=tokens, count=len(tokens), max_model_len=inference_context.config.service.max_seq_len
            )

        return app

    def unload(self):
        """Unload the inference model to free up resources."""
        self.inference_context.unload()

    def reload(
        self, weight_callback: WeightSource, *, expected_version: int | None = None, policy_id: str | None = None
    ) -> int:
        """Install the weights and immutable policy identity in one serving version."""
        return self.inference_context.reload(weight_callback, expected_version=expected_version, policy_id=policy_id)

    def address(self):
        """Get the full address the server is running on."""
        for server in self._server.servers:
            for sock in server.sockets:
                addr = sock.getsockname()
                host, port = addr[0], addr[1]
                # handle weird ipv6 localhost address which confuses clients
                if host == "::1" or host == ":1":
                    host = "localhost"
                return f"{host}:{port}"
        return None

    def port(self):
        """Get the port the server is running on."""
        if self.config.port > 0:
            return self.config.port

        # query the uvicorn server socket list for the port
        for server in self._server.servers:
            for sock in server.sockets:
                addr = sock.getsockname()
                return addr[1]

        return None

    def serve(self):
        with self.shutdown_on_exit():
            logger.info(f"Starting Levanter inference server on {self.config.host}:{self.config.port}")
            self._server = uvicorn.Server(uvicorn.Config(self.app, host=self.config.host, port=self.config.port))
            self._server.run()

    async def serve_async(self):
        with self.shutdown_on_exit():
            logger.info(f"Starting Levanter inference server on {self.config.host}:{self.config.port}")
            config = uvicorn.Config(self.app, host=self.config.host, port=self.config.port)
            self._server = uvicorn.Server(config)
            await self._server.serve()

    @contextmanager
    def shutdown_on_exit(self) -> collections.abc.Iterator[None]:
        """Shut down after serving. Log a timeout during error recovery."""
        try:
            yield
        except BaseException:
            try:
                self.shutdown()
            except TimeoutError:
                logger.exception("Shutdown failed during error recovery")
            raise
        else:
            self.shutdown()

    def shutdown(self):
        """Shut down the inference context, raising on a worker timeout."""
        self.inference_context.shutdown()
