import base64
import io
from copy import deepcopy
from inspect import getfile
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from ray.exceptions import ActorDiedError

from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient, InferenceFleetUnavailable
from skyrl_train.trajectory_runners.routed_experts import normalize_routed_experts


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "body"),
    [
        pytest.param("completion", {"json": {"prompt": [1]}}, id="single-completion"),
        pytest.param("completion", {"json": {"prompt": [[1], [2]]}}, id="batched-completion"),
        pytest.param("completion", {"json": {"prompt": [[1], [2], [3]]}}, id="batched-completion-all-dead"),
        pytest.param("generate", {"prompt_token_ids": [[1]], "sampling_params": {}}, id="single-generate"),
        pytest.param("generate", {"prompt_token_ids": [[1], [2]], "sampling_params": {}}, id="batched-generate"),
        pytest.param(
            "generate", {"prompt_token_ids": [[1], [2], [3]], "sampling_params": {}}, id="batched-generate-all-dead"
        ),
        pytest.param("chat_completion", {"json": {"messages": []}}, id="chat"),
        pytest.param("tokenize", {"json": {"messages": []}}, id="tokenize"),
        pytest.param("chat_completion_stream", {"json": {"messages": []}}, id="stream"),
    ],
)
async def test_inference_request_reports_last_actor_death(method, body):
    assert Path(getfile(InferenceEngineClient)).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    prompts = body.get("prompt_token_ids", body.get("json", {}).get("prompt", []))
    fleet_size = 1 if method == "chat_completion_stream" else max(2, len(prompts))

    class Engine:
        async def tokenize(self, _request):
            raise ActorDiedError()

        chat_completion = tokenize

        async def generate(self, request):
            # In a two-prompt batch, this actor answers its own prompt and dies during failover.
            if fleet_size == 2 and request["prompt_token_ids"] == [[2]]:
                return {"response_ids": [[20]], "responses": ["ok"], "stop_reasons": ["stop"]}
            raise ActorDiedError()

        async def completion(self, request):
            if fleet_size == 2 and request["json"]["prompt"] == [[2]]:
                return {"choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}]}
            raise ActorDiedError()

        async def chat_completion_stream(self, _request):
            yield "data: partial"
            raise ActorDiedError()

    client = InferenceEngineClient([Engine() for _ in range(fleet_size)], object(), _make_min_cfg())
    request = getattr(client, method)(deepcopy(body))
    with pytest.raises(InferenceFleetUnavailable) as failure:
        if method == "chat_completion_stream":
            assert await anext(request) == "data: partial"
            await anext(request)
        else:
            await request
    assert isinstance(failure.value.__cause__, ActorDiedError)

    with pytest.raises(InferenceFleetUnavailable) as next_failure:
        await client.tokenize({"json": {"messages": []}})
    assert next_failure.value.__cause__ is None


@pytest.mark.asyncio
async def test_tokenize_preserves_ray_error_when_retry_dies_with_an_engine_remaining():
    remaining_deaths = 2

    class Engine:
        dead = False

        async def tokenize(self, _request):
            nonlocal remaining_deaths
            if remaining_deaths and not self.dead:
                remaining_deaths -= 1
                self.dead = True
            if self.dead:
                raise ActorDiedError()
            return {"tokens": [42]}

    client = InferenceEngineClient([Engine(), Engine(), Engine()], object(), _make_min_cfg())
    request = {"json": {"messages": []}}
    with pytest.raises(ActorDiedError):
        await client.tokenize(request)
    assert await client.tokenize(request) == {"tokens": [42]}
