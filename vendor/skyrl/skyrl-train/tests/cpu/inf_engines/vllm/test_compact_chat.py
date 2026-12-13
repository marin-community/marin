"""Numeric chat evidence and request lifetimes at the engine boundary."""

import asyncio
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from skyrl_train.inference_engines.chat_continuation import EXACT_PROMPT_TOKEN_IDS_KEY
from skyrl_train.inference_engines.response_topk import CHAT_TOPK_WIDTH_KEY, CHOICE_TOPK_KEY, select_flat_response_topk
from skyrl_train.inference_engines.vllm.compact_chat import CompactChatEngineClient, chat_capture_width
from skyrl_train.inference_engines.vllm.utils import apply_openai_sampling, response_sampling_params


@dataclass
class SamplingParams:
    temperature: float = 1.0
    logprobs: int | None = None
    flat_logprobs: bool = False
    max_tokens: int = 4096

    def clone(self):
        return replace(self)


def _output(top_k, temperature=1.0):
    logits = np.asarray([[0.5, -0.25, 1.3, -2, -0.8, 0.2, -3], [1.2, 0.2, 2, -3, -1, 0.5, -2]])
    scaled = logits / temperature
    normalized = scaled - np.log(np.exp(scaled).sum(-1, keepdims=True))
    chosen = [6, 2]
    ids = np.column_stack((chosen, np.argsort(-normalized, axis=-1)[:, :top_k]))
    scores = np.take_along_axis(normalized, ids, axis=-1).astype(np.float32)
    stride = top_k + 1
    flat = SimpleNamespace(
        start_indices=[0, stride],
        end_indices=[stride, 2 * stride],
        token_ids=ids.reshape(-1).tolist(),
        logprobs=scores.reshape(-1).tolist(),
    )
    return SimpleNamespace(
        finished=True,
        outputs=[SimpleNamespace(token_ids=chosen, logprobs=flat, text="answer", finish_reason="stop")],
    ), normalized


@pytest.mark.asyncio
@pytest.mark.parametrize("temperature", [1.0, 0.7])
async def test_compact_chat_preserves_full_vocabulary_probabilities_and_sampling_options(temperature):
    class Engine:
        async def generate(self, prompt, sampling_params, request_id, **kwargs):
            self.received = prompt, sampling_params, request_id, kwargs
            yield _output(sampling_params.logprobs, sampling_params.temperature)[0]

    engine = Engine()
    client = CompactChatEngineClient(engine)
    params = SamplingParams(temperature=temperature)
    with client.capture(2) as capture:
        outputs = [output async for output in client.generate([1, 2], params, "chat-1", data_parallel_rank=3)]
    token_ids, selected = capture.response
    _, normalized = _output(2, temperature)
    expected_ids = np.argsort(-normalized, axis=-1)[:, :2]
    np.testing.assert_array_equal(selected.topk_indices, expected_ids)
    np.testing.assert_allclose(
        selected.topk_logprobs,
        np.take_along_axis(normalized, expected_ids, axis=-1).astype(np.float32),
        rtol=0,
        atol=0,
    )
    np.testing.assert_allclose(
        selected.sampled_logprobs, normalized[[0, 1], token_ids].astype(np.float32), rtol=0, atol=0
    )
    assert np.all(np.exp(selected.topk_logprobs).sum(-1) < 1)
    assert token_ids == outputs[0].outputs[0].token_ids == [6, 2]
    assert outputs[0].outputs[0].text == "answer"
    assert outputs[0].outputs[0].finish_reason == "stop"
    assert engine.received == ([1, 2], SamplingParams(temperature, 2, True), "chat-1", {"data_parallel_rank": 3})
    assert params == SamplingParams(temperature=temperature)
    assert selected.topk_indices.dtype == np.int32
    assert selected.topk_logprobs.dtype == np.float32


@pytest.mark.asyncio
async def test_concurrent_compact_and_ordinary_chats_keep_separate_candidates():
    class Engine:
        def __init__(self):
            self.started = set()
            self.ready = asyncio.Event()

        async def generate(self, prompt, sampling_params, request_id, **kwargs):
            self.started.add(request_id)
            if len(self.started) == 3:
                self.ready.set()
            await self.ready.wait()
            if sampling_params.logprobs is None:
                yield SimpleNamespace(finished=True, outputs=[SimpleNamespace(logprobs=None)])
            else:
                yield _output(sampling_params.logprobs)[0]

    client = CompactChatEngineClient(Engine())

    async def compact(request_id, width):
        with client.capture(width) as capture:
            async for _ in client.generate([1], SamplingParams(), request_id):
                pass
        return capture.response[1]

    async def ordinary():
        return [output async for output in client.generate([1], SamplingParams(), "ordinary")]

    first, second, plain = await asyncio.gather(compact("first", 1), compact("second", 2), ordinary())
    np.testing.assert_array_equal(first.topk_indices, [[2], [2]])
    np.testing.assert_array_equal(second.topk_indices, [[2, 0], [2, 0]])
    assert plain[0].outputs[0].logprobs is None


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["close", "cancel", "error"])
async def test_incomplete_chat_closes_engine_iterator_and_releases_capture(ending):
    class Engine:
        def __init__(self):
            self.waiting = asyncio.Event()
            self.release = asyncio.Event()
            self.active = set()

        async def generate(self, prompt, sampling_params, request_id, **kwargs):
            self.active.add(request_id)
            try:
                yield SimpleNamespace(finished=False)
                self.waiting.set()
                if ending == "error":
                    raise RuntimeError("engine failed")
                await self.release.wait()
            finally:
                self.active.remove(request_id)

    engine = Engine()
    client = CompactChatEngineClient(engine)
    with client.capture(2) as capture:
        iterator = client.generate([1], SamplingParams(), "interrupted")
        assert not (await anext(iterator)).finished
        if ending == "close":
            await iterator.aclose()
        elif ending == "error":
            with pytest.raises(RuntimeError, match="engine failed"):
                await anext(iterator)
        else:
            pending = asyncio.create_task(anext(iterator))
            await engine.waiting.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    assert capture.response is None
    assert not engine.active


@pytest.mark.asyncio
async def test_abort_before_first_token_keeps_empty_aligned_evidence():
    class Engine:
        async def generate(self, prompt, sampling_params, request_id, **kwargs):
            yield SimpleNamespace(
                finished=True,
                outputs=[SimpleNamespace(token_ids=[], logprobs=None, finish_reason="abort")],
            )

    client = CompactChatEngineClient(Engine())
    with client.capture(128) as capture:
        output = [output async for output in client.generate([1], SamplingParams(), "empty")]
    ids, selected = capture.response
    assert ids == selected.sampled_logprobs == []
    assert selected.topk_indices.shape == selected.topk_logprobs.shape == (0, 128)
    assert output[0].outputs[0].finish_reason == "abort"


@pytest.mark.asyncio
async def test_chat_matches_generate_at_tied_boundary_and_rejects_token_drift():
    # Both rows have a sampled column followed by two candidates. The first
    # token falls outside the top two, the second is tied at the boundary.
    flat = SimpleNamespace(
        start_indices=[0, 3],
        end_indices=[3, 6],
        token_ids=[8, 2, 5, 4, 3, 9],
        logprobs=[-12500, -0.5, -1.5, -2, -1, -2],
    )
    tokens = [8, 4]

    class Engine:
        async def generate(self, prompt, sampling_params, request_id):
            yield SimpleNamespace(finished=True, outputs=[SimpleNamespace(token_ids=tokens, logprobs=flat)])

    client = CompactChatEngineClient(Engine())
    with client.capture(2) as capture:
        async for _ in client.generate([1], SamplingParams(), "chat"):
            pass
    with pytest.raises(ValueError, match="token IDs"):
        capture.attach({"choices": [{"token_ids": [8, 3]}]})
    response = {"choices": [{"token_ids": tokens}]}
    capture.attach(response)
    actual = response["choices"][0][CHOICE_TOPK_KEY]
    generated = select_flat_response_topk(flat, tokens, 2)
    assert actual.sampled_logprobs == generated.sampled_logprobs == [-12500, -2]
    np.testing.assert_array_equal(actual.topk_indices, [[2, 5], [3, 4]])
    np.testing.assert_array_equal(actual.topk_indices, generated.topk_indices)
    np.testing.assert_array_equal(actual.topk_logprobs, generated.topk_logprobs)


def test_native_capture_enforces_training_sampling_and_keeps_public_echo_options():
    defaults = {"temperature": 0.7}
    body = {EXACT_PROMPT_TOKEN_IDS_KEY: [1, 2], "echo": True}
    payload = {"json": body, CHAT_TOPK_WIDTH_KEY: 128}
    width = chat_capture_width(payload, "/chat/completions")
    for override in ({"top_p": 0.7}, {"temperature": 0.8}):
        with pytest.raises(ValueError):
            apply_openai_sampling({**body, **override}, defaults, True, capture_width=width)
    for extra in ({}, {"prompt_logprobs": 3}):
        public = {**body, **extra, "logprobs": True, "top_logprobs": 5}
        width = chat_capture_width({"json": public}, "/chat/completions")
        resolved = apply_openai_sampling(public, defaults, True, capture_width=width)
        assert resolved["logprobs"] and resolved["echo"] and resolved["top_logprobs"] == 5
        assert resolved.get("prompt_logprobs") == extra.get("prompt_logprobs")
        with pytest.raises(ValueError):
            chat_capture_width({**payload, "json": public}, "/chat/completions")


@pytest.mark.parametrize(
    "overrides",
    [
        {"logprobs": 0},
        {"prompt_logprobs": 0},
        {"prompt_logprob_token_ids": [7, 2]},
        {"logprob_token_ids": [7, 2]},
        {"flat_logprobs": False},
    ],
)
def test_generate_only_defaults_to_flat_for_natural_response_topk(overrides):
    params = {"logprobs": 2}
    assert response_sampling_params(params) == {"logprobs": 2, "flat_logprobs": True}
    assert params == {"logprobs": 2}
    assert response_sampling_params(params | overrides) == params | overrides
