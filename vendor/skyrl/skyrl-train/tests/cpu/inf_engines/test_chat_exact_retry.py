import base64
import io
import json
import asyncio
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import ray
from omegaconf import OmegaConf
from ray._private.test_utils import wait_for_condition

from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.policy_steps import PolicyStepStamps
from skyrl_train.inference_engines.ray_wrapped_inference_engine import RayWrappedInferenceEngine
from skyrl_train.inference_engines.streaming import InferenceStreams
from skyrl_train.inference_engines.vllm.streamed_routes import StreamedExpertRoutes
from skyrl_train.trajectory_runners.routed_experts import decode_response_routed_experts, normalize_routed_experts


STREAM_CHUNKS = (
    'data: {"choices":[{"token_ids":[17],"logprobs":{"content":[{"logprob":-0.25}]},'
    '"routed_experts":"AQID","policy_steps":[8]}]}\n\n',
    'data: {"choices":[{"token_ids":[18],"finish_reason":"stop"}]}\n\n',
    "data: [DONE]\n\n",
)


@ray.remote
class StreamingEngine:
    def __init__(self):
        self.streams = InferenceStreams()
        self.active = 0
        self.read_pending = asyncio.Event()

    async def chunks(self, blocked):
        self.active += 1
        try:
            yield STREAM_CHUNKS[0]
            if blocked:
                await asyncio.Event().wait()
            for chunk in STREAM_CHUNKS[1:]:
                yield chunk
        finally:
            self.active -= 1

    async def chat_completion_stream(self, request):
        return self.streams.start(self.chunks(request["blocked"]))

    async def read_chat_completion_stream(self, stream_id):
        self.read_pending.set()
        try:
            return await self.streams.read(stream_id)
        finally:
            self.read_pending.clear()

    async def wait_for_read(self):
        await self.read_pending.wait()

    async def close_chat_completion_stream(self, stream_id):
        await self.streams.close(stream_id)

    async def get_stats(self):
        return self.active

    @ray.method(num_returns="streaming")
    async def legacy_stream(self, marker):
        yield STREAM_CHUNKS[0]
        Path(marker).write_text("producer finished")


@pytest.fixture
def delayed_report_ray():
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        log_to_driver=False,
        _system_config={
            "testing_asio_delay_us": "CoreWorkerService.grpc_client.ReportGeneratorItemReturns=3000000:3000000"
        },
    )
    try:
        yield
    finally:
        ray.shutdown()


@pytest.mark.asyncio
async def test_delayed_stream_report_ack_keeps_batched_engine_responsive(delayed_report_ray, tmp_path):
    actor = StreamingEngine.remote()
    assert await actor.get_stats.remote() == 0
    marker = tmp_path / "legacy-finished"
    legacy = actor.legacy_stream.remote(str(marker))
    await asyncio.to_thread(wait_for_condition, marker.exists)
    # Reproduce the real SDK finalizer blocking unrelated actor calls.
    with pytest.raises(ray.exceptions.GetTimeoutError):
        await asyncio.to_thread(ray.get, actor.get_stats.remote(), timeout=0.2)
    assert [await ref async for ref in legacy] == [STREAM_CHUNKS[0]]

    engine = RayWrappedInferenceEngine(actor)
    stream = engine.chat_completion_stream({"blocked": False})
    assert [chunk async for chunk in stream] == list(STREAM_CHUNKS)
    assert await asyncio.wait_for(actor.get_stats.remote(), timeout=1) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_pending_read", [False, True])
async def test_stream_cancellation_closes_engine_producer(delayed_report_ray, cancel_pending_read):
    actor = StreamingEngine.remote()
    engine = RayWrappedInferenceEngine(actor)
    stream = engine.chat_completion_stream({"blocked": True})
    assert await anext(stream) == STREAM_CHUNKS[0]
    assert await actor.get_stats.remote() == 1
    if cancel_pending_read:
        pending = asyncio.create_task(anext(stream))
        await asyncio.wait_for(actor.wait_for_read.remote(), timeout=1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await asyncio.wait_for(actor.get_stats.remote(), timeout=1) == 0
    await stream.aclose()
    assert await asyncio.wait_for(actor.get_stats.remote(), timeout=1) == 0


@pytest.mark.asyncio
async def test_stream_error_preserves_prior_chunks_and_shutdown_closes_other_producers():
    streams = InferenceStreams()
    closed = asyncio.Event()

    async def broken():
        yield STREAM_CHUNKS[0]
        raise ValueError("stream failed")

    async def blocked():
        try:
            yield STREAM_CHUNKS[1]
            await asyncio.Event().wait()
        finally:
            closed.set()

    broken_id = streams.start(broken())
    blocked_id = streams.start(blocked())
    batch = await streams.read(broken_id)
    assert batch.chunks == (STREAM_CHUNKS[0],)
    assert batch.finished is False
    with pytest.raises(ValueError, match="stream failed"):
        await streams.read(broken_id)
    assert (await streams.read(blocked_id)).chunks == (STREAM_CHUNKS[1],)
    with pytest.raises(ExceptionGroup) as failure:
        await streams.close_all()
    assert isinstance(failure.value.exceptions[0], ValueError)
    assert closed.is_set()


def _make_min_cfg():
    return OmegaConf.create(
        {
            "trainer": {
                "policy": {"model": {"path": "dummy-model"}},
            },
            "generator": {
                "backend": "vllm",
                "enable_http_endpoint": False,
                "http_endpoint_host": "127.0.0.1",
                "http_endpoint_port": 0,
                "weight_sync_pause_timeout_seconds": 30.0,
            },
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", ["none", "routes", "missing_routes", "wrong_prompt"])
async def test_chat_completion_retry_keeps_exact_ids_and_optional_routes(capture):
    def encoded_routes(values):
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(values, dtype=np.uint8).reshape(-1, 1, 1))
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    class Engine:
        def __init__(self):
            self.requests = []
            self.responses = [
                {
                    "prompt_token_ids": [1, 2],
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "AB"},
                            "finish_reason": "abort",
                            "token_ids": [11, 12],
                            "routed_experts": encoded_routes([1, 2, 3]),
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
                },
                {
                    "prompt_token_ids": [1, 2, 11, 12],
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "C"},
                            "finish_reason": "stop",
                            "token_ids": [13],
                            "routed_experts": encoded_routes([1, 2, 3, 4]),
                        }
                    ],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
                },
            ]

        async def chat_completion(self, request):
            self.requests.append(deepcopy(request))
            response = deepcopy(self.responses.pop(0))
            if capture in ("none", "wrong_prompt") or (capture == "missing_routes" and len(self.requests) == 2):
                response["choices"][0].pop("routed_experts")
            if capture == "wrong_prompt" and len(self.requests) == 2:
                response["prompt_token_ids"][-1] = 99
            return response

    engine = Engine()
    client = InferenceEngineClient([engine], object(), _make_min_cfg())
    request = {"json": {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3}}
    if capture in ("missing_routes", "wrong_prompt"):
        with pytest.raises(ValueError):
            await client.chat_completion(request)
        return
    response = await client.chat_completion(request)
    choice = response["choices"][0]

    assert choice["token_ids"] == [11, 12, 13]
    assert engine.requests[1]["json"]["_skyrl_exact_prompt_token_ids"] == [1, 2, 11, 12]
    if capture == "routes":
        # Predictive-position routes start at the final prompt token.
        np.testing.assert_array_equal(
            normalize_routed_experts(choice["routed_experts"], response["prompt_token_ids"], choice["token_ids"]),
            [[[2]], [[3]], [[4]]],
        )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_response_routes_release_the_full_prompt_allocation(dtype):
    prompt = list(range(64000))
    response = [64000, 64001, 64002]
    captured = np.arange((len(prompt) + len(response) - 1) * 2, dtype=np.uint32).reshape(-1, 1, 2)
    captured = (captured % 200).astype(dtype)
    buffer = io.BytesIO()
    np.save(buffer, captured, allow_pickle=False)
    routes = normalize_routed_experts(base64.b64encode(buffer.getvalue()).decode(), prompt, response)
    np.testing.assert_array_equal(routes, captured[len(prompt) - 1 :])
    assert routes.flags.owndata
    assert routes.base is None
    assert routes.nbytes == len(response) * 2


def test_streamed_policy_stamps_keep_sampling_steps_across_weight_updates():
    stamps = PolicyStepStamps()
    stamps.install(7, installed_at=1.0)
    stamps.observe("stream", 3, sampled_at=2.0)
    first_chunk = stamps.take("stream", 2)
    stamps.install(8, installed_at=3.0)
    stamps.observe("stream", 2, sampled_at=4.0)
    second_chunk = stamps.take("stream", 2)
    last_chunk = stamps.finish("stream", 1)
    assert first_chunk + second_chunk + last_chunk == [7, 7, 7, 8, 8]


def test_streamed_router_capture_aligns_prefill_and_decode_with_chunked_token_delivery():
    capture = StreamedExpertRoutes()
    with capture.capture("chatcmpl-routes"):
        capture.observe("chatcmpl-routes", np.asarray([90, 91, 300], dtype=np.uint16).reshape(-1, 1, 1), 1)
        capture.observe("chatcmpl-routes", np.asarray([301, 302], dtype=np.uint16).reshape(-1, 1, 1), 2)
        received = []
        for tokens in ([10, 11], [], [12]):
            chunk = "data: " + json.dumps({"id": "chatcmpl-routes", "choices": [{"index": 0, "token_ids": tokens}]})
            choice = json.loads(capture.attach(chunk)[6:])["choices"][0]
            if tokens:
                received.extend(decode_response_routed_experts(choice["response_routed_experts"], len(tokens))[:, 0, 0])
        assert received == [300, 301, 302]
    # Reusing the ID after closing must not expose the previous request's tail.
    with capture.capture("chatcmpl-routes"):
        capture.observe("chatcmpl-routes", None, 1)
        with pytest.raises(ValueError, match="missing captured routed experts"):
            capture.take("chatcmpl-routes", 1)
