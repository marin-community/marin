import base64
import io
import json
from copy import deepcopy

import numpy as np
import pytest
from omegaconf import OmegaConf

from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.policy_steps import PolicyStepStamps
from skyrl_train.inference_engines.vllm.streamed_routes import StreamedExpertRoutes
from skyrl_train.trajectory_runners.routed_experts import decode_response_routed_experts, normalize_routed_experts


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
