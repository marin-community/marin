# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.layers.sampler import LogprobMode
from levanter.models.llama import LlamaLMHeadModel
from levanter.testing.helpers import skip_if_no_torch
from levanter.testing.model_configs import llama_test_config
from levanter.testing.tokenizer import llama3_style_chat_tokenizer
from levanter.tokenizers import load_tokenizer
from levanter.trainer import TrainerConfig

try:
    import grpc
    import uvicorn
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    from openai.types import Completion

    from levanter.inference import inference_pb2 as pb, inference_pb2_grpc
    from levanter.inference.engine import (
        InferenceEngineConfig,
        score_token_sequence_logprobs,
    )
    from levanter.inference.jit_scheduler import FinishReason
    from levanter.inference.server import (
        InferenceResponse,
        InferenceServer,
        InferenceServerConfig,
        _compute_tokens,
    )
    from levanter.inference.openai_protocol import ChatMessage

except ImportError:
    pytest.skip("Serving imports not installed, use --extra=serve", allow_module_level=True)

logger = logging.getLogger(__name__)

TEST_MODEL_NAME = "tiny-random-llama"
TEST_MAX_SEQ_LEN = 64
GRPC_TEST_TIMEOUT = 30
TEST_CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)


@pytest.fixture(scope="module")
def trainer_config():
    return TrainerConfig()


@pytest.fixture(scope="module")
def inference_server_config():
    return InferenceServerConfig(
        service=InferenceEngineConfig(
            max_seq_len=TEST_MAX_SEQ_LEN,
            max_seqs=2,
            page_size=4,
            max_queued_tokens=32,
            hbm_utilization=0.1,
        ),
        model_name=TEST_MODEL_NAME,
        host="127.0.0.1",
        grpc_port=0,
        temperature=0.7,
        seed=42,
    )


@pytest.fixture(scope="module")
def llama_model_config(local_gpt2_tokenizer_path):
    return dataclasses.replace(
        llama_test_config(seq_len=TEST_MAX_SEQ_LEN, num_kv_heads=2),
        tie_word_embeddings=True,
        reference_checkpoint=None,
        tokenizer=local_gpt2_tokenizer_path,
    )


@pytest.fixture(scope="module")
def generated_model_and_tokenizer(trainer_config, llama_model_config, local_gpt2_tokenizer):
    tokenizer = local_gpt2_tokenizer.with_chat_template(TEST_CHAT_TEMPLATE)

    with trainer_config.use_device_mesh(), hax.axis_mapping(trainer_config.compute_axis_mapping):
        model = LlamaLMHeadModel.init(
            hax.Axis("vocab", len(tokenizer)),
            llama_model_config,
            key=jax.random.PRNGKey(0),
        )

    return model, tokenizer


@pytest.fixture(scope="module")
def inference_server(trainer_config, inference_server_config, generated_model_and_tokenizer):
    """Create an InferenceServer instance."""
    model, tokenizer = generated_model_and_tokenizer
    with trainer_config.use_device_mesh(), hax.axis_mapping(trainer_config.compute_axis_mapping):
        return InferenceServer.create(inference_server_config, model, tokenizer)


@pytest.fixture(scope="module")
def test_client(inference_server):
    """Create a test client for the inference server."""
    with TestClient(inference_server.app) as client:
        yield client, inference_server


@pytest.fixture(scope="module")
def local_hf_checkpoint(tmp_path_factory, trainer_config, generated_model_and_tokenizer):
    model, _tokenizer = generated_model_and_tokenizer
    checkpoint_path = tmp_path_factory.mktemp("tiny_llama_hf")
    converter = model.config.hf_checkpoint_converter()
    with trainer_config.use_device_mesh(), hax.axis_mapping(trainer_config.compute_axis_mapping):
        converter.save_pretrained(
            model,
            str(checkpoint_path),
            save_reference_code=False,
            chat_template=TEST_CHAT_TEMPLATE,
        )
    return checkpoint_path


@pytest.fixture(scope="module")
def hf_reference_model_and_tokenizer(local_hf_checkpoint):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(local_hf_checkpoint, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(local_hf_checkpoint, local_files_only=True)
    model.to("cpu")
    model.eval()

    return model, tokenizer


@skip_if_no_torch
def test_greedy_correctness_against_hf(test_client, hf_reference_model_and_tokenizer):
    """Ensure deterministic (greedy) Levanter generations match HF reference outputs."""
    (client, _server) = test_client
    hf_model, hf_tokenizer = hf_reference_model_and_tokenizer
    torch = pytest.importorskip("torch")

    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "In a distant future, humanity",
    ]
    max_tokens = 10
    levanter_generations: list[tuple[list[int], str]] = []

    for prompt in prompts:
        response = client.post(
            "/v1/completions",
            json={
                "model": TEST_MODEL_NAME,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "logprobs": True,
                "seed": 0,
            },
        )

        assert response.status_code == 200
        payload = response.json()
        choice = payload["choices"][0]
        logprobs = choice.get("logprobs") or {}

        tokens = logprobs.get("tokens") or []
        token_ids = hf_tokenizer.convert_tokens_to_ids(tokens)
        levanter_generations.append((token_ids, choice["text"]))

    for prompt, (levanter_ids, levanter_text) in zip(prompts, levanter_generations, strict=True):
        inputs = hf_tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(hf_model.device) for k, v in inputs.items()}
        input_length = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = hf_model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_tokens,
                pad_token_id=hf_tokenizer.eos_token_id,
                eos_token_id=hf_tokenizer.eos_token_id,
            )[0]

        generated_ids = output_ids[input_length:].tolist()
        hf_text = hf_tokenizer.decode(generated_ids, skip_special_tokens=True)

        assert levanter_ids == generated_ids, f"Token mismatch for prompt '{prompt}'"
        assert levanter_text == hf_text, f"Text mismatch for prompt '{prompt}'"


def test_endpoints_exist(test_client):
    """Test that the endpoints are properly defined"""
    _, server = test_client
    routes = [route.path for route in server.app.routes]
    assert "/health" in routes
    assert "/v1/models" in routes
    assert "/v1/completions" in routes
    assert "/v1/chat/completions" in routes


@pytest.mark.parametrize(
    ("times_out", "interrupts"),
    [
        pytest.param(False, False, id="drained"),
        pytest.param(True, False, id="timeout"),
        pytest.param(True, True, id="interrupted"),
    ],
)
def test_shutdown_during_generation(
    times_out, interrupts, monkeypatch, trainer_config, inference_server_config, generated_model_and_tokenizer
):
    model, tokenizer = generated_model_and_tokenizer
    config = dataclasses.replace(inference_server_config, shutdown_timeout=1 if times_out else 30)
    with trainer_config.use_device_mesh(), hax.axis_mapping(trainer_config.compute_axis_mapping):
        server = InferenceServer.create(config, model, tokenizer)

    ctx = server.inference_context
    generation_started = threading.Event()
    allow_generation = threading.Event()
    original_execute = ctx._execute_batch
    interruption = KeyboardInterrupt()

    def run_server(_server):
        if interrupts:
            raise interruption

    def blocked_execute(requests):
        generation_started.set()
        assert allow_generation.wait(timeout=20)
        original_execute(requests)

    payload = {
        "model": TEST_MODEL_NAME,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 2,
        "seed": 483,
    }
    try:
        with TestClient(server.app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            warmup = client.post("/v1/chat/completions", json=payload)
            assert warmup.status_code == 200, warmup.text
            monkeypatch.setattr(ctx, "_execute_batch", blocked_execute)
            monkeypatch.setattr(uvicorn.Server, "run", run_server)
            result = executor.submit(client.post, "/v1/chat/completions", json=payload)
            try:
                assert generation_started.wait(timeout=10)
                stopping = executor.submit(server.serve)
                assert ctx.shutdown_event.wait(timeout=5)
                if times_out:
                    error = stopping.exception(timeout=5)
                    if interrupts:
                        assert error is interruption
                    else:
                        assert isinstance(error, TimeoutError)
                    assert not result.done()
                else:
                    with pytest.raises(TimeoutError):
                        stopping.result(timeout=2)
            finally:
                allow_generation.set()

            if not times_out:
                stopping.result(timeout=10)
            assert result.result(timeout=15).status_code == 200
    finally:
        server.shutdown()


def test_models_endpoint_reports_the_configured_model(test_client):
    """A client discovering the server (OpenAI SDK, dashboards) reads the id it should send back."""
    client, server = test_client

    response = client.get("/v1/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "list"
    assert [model["id"] for model in payload["data"]] == [server.config.model_name]
    assert payload["data"][0]["max_model_len"] == server.inference_context.engine.config.max_seq_len


def test_chat_max_completion_tokens_takes_precedence(test_client):
    client, _server = test_client

    schema = client.get("/openapi.json").json()["components"]["schemas"]["ChatCompletionRequest"]
    assert {"max_tokens", "max_completion_tokens"} <= schema["properties"].keys()

    payload = {
        "model": TEST_MODEL_NAME,
        "messages": [{"role": "user", "content": "Hello"}],
        "n": 2,
        "seed": 483,
        "logprobs": True,
        "max_completion_tokens": 5,
    }
    complete = client.post("/v1/chat/completions", json=payload)
    assert complete.status_code == 200, complete.text
    assert complete.json()["usage"]["completion_tokens"] == 10

    streamed = client.post("/v1/chat/completions", json={**payload, "max_tokens": 2, "stream": True})
    assert streamed.status_code == 200, streamed.text
    data_prefix = "data: "
    events = [line.removeprefix(data_prefix) for line in streamed.text.splitlines() if line.startswith(data_prefix)]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    stream_scores = {
        choice["index"]: choice["logprobs"]["content"]
        for chunk in chunks
        for choice in chunk["choices"]
        if choice["logprobs"] is not None
    }
    assert stream_scores == {choice["index"]: choice["logprobs"]["content"] for choice in complete.json()["choices"]}


def test_chat_completion_without_a_chat_template_is_rejected(test_client, monkeypatch, local_gpt2_tokenizer):
    """A model with no chat template cannot represent a conversation, so chat requests are refused.

    Rendering one anyway would feed the model a prompt format it was never trained on and return
    it as a normal completion, leaving callers unable to tell a chat model from a base one.
    """
    client, server = test_client
    monkeypatch.setattr(server.inference_context, "tokenizer", local_gpt2_tokenizer)

    response = client.post(
        "/v1/chat/completions",
        json={"model": TEST_MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
    )

    assert response.status_code == 400
    assert "no chat template" in response.json()["detail"]


def test_chat_completion_renders_template_arguments_and_tool_definitions(local_gpt2_tokenizer):
    tokenizer = local_gpt2_tokenizer.with_chat_template(
        "{% if enable_thinking is sameas false %}thinking=disabled\n{% endif %}"
        "{% if custom_instructions %}instructions={{ custom_instructions }}\n{% endif %}"
        "{% if tools %}tool={{ tools[0]['function']['name'] }}\n{% endif %}"
        "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup_weather", "parameters": {"type": "object"}},
        }
    ]

    tokens = _compute_tokens(
        [ChatMessage(role="user", content="Will it rain?")],
        tokenizer,
        tools,
        chat_template_kwargs={
            "enable_thinking": False,
            "custom_instructions": "Be concise.",
            "tools": [{"type": "function", "function": {"name": "ignored_tool"}}],
        },
    )
    rendered = tokenizer.decode(tokens)

    assert "thinking=disabled" in rendered
    assert "instructions=Be concise." in rendered
    assert "tool=lookup_weather" in rendered
    assert "ignored_tool" not in rendered


def test_chat_completion_rejects_rendering_argument_overrides(local_gpt2_tokenizer):
    tokenizer = local_gpt2_tokenizer.with_chat_template(TEST_CHAT_TEMPLATE)

    with pytest.raises(HTTPException):
        _compute_tokens(
            [ChatMessage(role="user", content="Hello")],
            tokenizer,
            chat_template_kwargs={"tokenize": False},
        )


class _OpenAITestTokenizer:
    _id_to_piece = {0: "A", 1: " B", 2: " C", 3: " X"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("The test tokenizer does not define special tokens.")
        if text == "A":
            return [0]
        if text == "A B":
            return [0, 1]
        if text == " X":
            return [3]
        raise ValueError(f"Unexpected test text: {text}")

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._id_to_piece[int(token_id)] for token_id in token_ids)

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self._id_to_piece[int(token_id)]


class _DeterministicCompletionScoringModel(eqx.Module):
    Vocab: hax.Axis = eqx.field(static=True)

    def __init__(self):
        self.Vocab = hax.Axis("vocab", 4)

    def __call__(
        self,
        input_ids: hax.NamedArray,
        attn_mask: object,
        pos_ids: hax.NamedArray,
        key: object,
    ) -> hax.NamedArray:
        Pos = input_ids.resolve_axis("position")
        logits = jnp.full((Pos.size, self.Vocab.size), -8.0, dtype=jnp.float32)
        if Pos.size > 0:
            logits = logits.at[0, 1].set(4.0)
        if Pos.size > 1:
            logits = logits.at[1, 3].set(3.0)
        return hax.named(logits, (Pos, self.Vocab))


class _FakeCompletionContext:
    def __init__(self, max_seq_len: int = 4096):
        self.config = InferenceServerConfig(service=InferenceEngineConfig(max_seq_len=max_seq_len))
        self.model = _DeterministicCompletionScoringModel()
        self.tokenizer = _OpenAITestTokenizer()
        self.submitted_requests = 0

    def submit_request(
        self,
        prompt_tokens: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        stop_tokens: list[list[int]] | None,
        seed: int | None,
        future,
        n_generations: int = 1,
        echo_logprobs_top_k: int | None = None,
    ) -> str:
        if (
            prompt_tokens != [0, 1]
            or max_tokens != 1
            or temperature != 0
            or stop_tokens is not None
            or seed != 1234
            or n_generations != 1
            or echo_logprobs_top_k != 1
        ):
            raise ValueError("The deterministic test context only supports one fixed completion request.")
        self.submitted_requests += 1
        echo_token_ids = prompt_tokens + [3]
        future.set_result(
            [
                InferenceResponse(
                    request_id="req_0",
                    text=" X",
                    tokens=[3],
                    prompt_tokens=len(prompt_tokens),
                    completion_tokens=1,
                    finish_reason=FinishReason.LENGTH,
                    logprobs=[-123.0],
                    echo_token_ids=echo_token_ids,
                    echo_logprobs=score_token_sequence_logprobs(self.model, echo_token_ids, echo_logprobs_top_k),
                )
            ]
        )
        return "req_0"


def test_completion_echo_logprobs_are_lm_eval_aligned():
    ctx = _FakeCompletionContext()
    app = InferenceServer._create_app(ctx)

    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={
                "model": "gpt2",
                "prompt": "A B",
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": 1,
                "seed": 1234,
                "echo": True,
            },
        )

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    logprobs = choice["logprobs"]
    expected_prompt_logprob = float(jax.nn.log_softmax(jnp.array([-8.0, 4.0, -8.0, -8.0]))[1])
    expected_completion_logprob = float(jax.nn.log_softmax(jnp.array([-8.0, -8.0, -8.0, 3.0]))[3])

    assert choice["text"] == "A B X"
    assert logprobs["tokens"] == ["A", " B", " X"]
    assert logprobs["token_logprobs"] == pytest.approx([0.0, expected_prompt_logprob, expected_completion_logprob])
    assert logprobs["text_offset"] == [0, 1, 3]
    assert len(logprobs["tokens"]) == len(logprobs["token_logprobs"])
    assert len(logprobs["tokens"]) == len(logprobs["top_logprobs"])
    assert logprobs["top_logprobs"][0] == {"A": 0.0}
    assert logprobs["top_logprobs"][1][" B"] == pytest.approx(expected_prompt_logprob)
    assert logprobs["top_logprobs"][2][" X"] == pytest.approx(expected_completion_logprob)


def test_completion_echo_logprobs_rejects_scored_sequence_over_context():
    ctx = _FakeCompletionContext(max_seq_len=2)
    app = InferenceServer._create_app(ctx)

    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={
                "model": "gpt2",
                "prompt": ["A", "A B"],
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": 1,
                "seed": 1234,
                "echo": True,
            },
        )

    assert response.status_code == 400, response.text
    assert "echo logprobs" in response.json()["detail"]
    assert ctx.submitted_requests == 0


def test_score_token_sequence_logprobs_empty_and_single_token_sequences():
    model = _DeterministicCompletionScoringModel()

    empty_result = score_token_sequence_logprobs(model, [], top_k=1)
    assert empty_result.token_logprobs == []
    assert empty_result.top_token_logprobs == []

    single_token_result = score_token_sequence_logprobs(model, [2], top_k=3)
    assert single_token_result.token_logprobs == [0.0]
    assert single_token_result.top_token_logprobs == [{2: 0.0}]


def test_logprobs_deterministic_behavior(test_client):
    """Test that logprobs are deterministic with same seed."""
    client, server = test_client

    # Make the same request twice with same seed
    request_data = {
        "model": TEST_MODEL_NAME,
        "prompt": "Once upon a time",
        "max_tokens": 4,
        "temperature": 0.0,  # Deterministic
        "logprobs": True,
        "seed": 12345,
    }

    response1 = client.post("/v1/completions", json=request_data)
    response2 = client.post("/v1/completions", json=request_data)

    assert response1.status_code == 200
    assert response2.status_code == 200

    completion1 = Completion.model_validate(response1.json())
    completion2 = Completion.model_validate(response2.json())

    logprobs1 = completion1.choices[0].logprobs
    logprobs2 = completion2.choices[0].logprobs

    assert len(logprobs1.tokens) == len(logprobs2.tokens)

    for t1, t2 in zip(logprobs1.tokens, logprobs2.tokens):
        assert t1 == t2

    for lp1, lp2 in zip(logprobs1.token_logprobs, logprobs2.token_logprobs):
        assert abs(lp1 - lp2) < 1e-6

    print("Deterministic logprobs test passed!")


def test_many_requests_threaded(test_client):
    executor = ThreadPoolExecutor(max_workers=8)
    client, server = test_client
    futures = []
    num_requests = 20
    for i in range(num_requests):
        futures.append(
            executor.submit(
                client.post,
                "/v1/completions",
                json={
                    "model": TEST_MODEL_NAME,
                    "prompt": "The quick brown fox",
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "seed": i,
                },
            )
        )

    for i, future in enumerate(futures):
        response = future.result()
        assert response.status_code == 200
        completion = Completion.model_validate(response.json())
        choice = completion.choices[0]
        assert choice.text
        print(f"Request {i} generated text: '{choice.text}'")


def test_reload_with_zeros_clears_outputs(test_client):
    """Test that reloading with a zeroed-out model properly clears outputs."""
    client, server = test_client

    # Make a request before reload to establish baseline
    response1 = client.post(
        "/v1/completions",
        json={
            "model": TEST_MODEL_NAME,
            "prompt": "The quick brown fox",
            "max_tokens": 16,
            "temperature": 0.0,
            "seed": 42,
        },
    )

    assert response1.status_code == 200
    completion1 = Completion.model_validate(response1.json())
    original_text = completion1.choices[0].text
    assert len(original_text.strip()) > 0

    original_model = server.inference_context.model

    # Force a reload with a zeroed-out model callback
    def _new_model(old_model):
        return jax.tree_util.tree_map(lambda x: x * 0, old_model)

    server.reload(_new_model)

    # Make a request after reload - should get all zero tokens in theory
    response2 = client.post(
        "/v1/completions",
        json={
            "model": TEST_MODEL_NAME,
            "prompt": "The quick brown fox",
            "max_tokens": 16,
            "temperature": 0.0,
            "seed": 42,
        },
    )

    assert response2.status_code == 200
    completion2 = Completion.model_validate(response2.json())
    zeroed_text = completion2.choices[0].text

    # With zeroed weights, the output should be different from the original
    # probably empty but depends on the tokenizer & stop tokens
    assert completion2.usage.completion_tokens > 0
    print(f"Original text: '{original_text}'")
    print(f"Zeroed model text: '{zeroed_text}'")

    # now reload the original weights back
    def _original_model(old_model):
        return original_model

    server.reload(_original_model)
    response3 = client.post(
        "/v1/completions",
        json={
            "model": TEST_MODEL_NAME,
            "prompt": "The quick brown fox",
            "max_tokens": 16,
            "temperature": 0.0,
            "seed": 42,
        },
    )
    assert response3.status_code == 200
    completion3 = Completion.model_validate(response3.json())
    restored_text = completion3.choices[0].text
    assert restored_text == original_text


def test_tokens_endpoint(test_client):
    """Test the tokens endpoint for tokenizing chat messages."""
    client, server = test_client

    response = client.post(
        "/v1/tokens",
        json={
            "model": TEST_MODEL_NAME,
            "message_list": [
                [{"role": "user", "content": "Hello, how are you?"}],
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
            ],
        },
    )

    assert response.status_code == 200
    result = response.json()

    assert "results" in result
    assert isinstance(result["results"], list)
    assert len(result["results"]) == 2

    # Check that each result has tokens
    for token_list in result["results"]:
        assert "tokens" in token_list
        assert isinstance(token_list["tokens"], list)
        assert len(token_list["tokens"]) > 0
        assert all(isinstance(t, int) for t in token_list["tokens"])

    print(f"Tokenization results: {result['results']}")


@pytest.fixture
def grpc_channel(test_client):
    _, server = test_client
    with grpc.insecure_channel(f"{server.config.host}:{server.app.state.grpc_port}") as channel:
        yield channel


def test_vllm_unary_generation_returns_exact_token_ids_and_scores(grpc_channel):
    # Generated with the unmodified Rust inference.proto at ea031fb0a6d6. Pin the RPC path and
    # field numbers independently of our bindings. The request omits temperature and requests IDs only.
    request = bytes.fromhex("0a047465737422060a041207031232022811420208024a080801200028013001")
    generate = grpc_channel.unary_unary(
        "/vllm.Inference/Generate", response_deserializer=pb.GenerateResponse.FromString
    )
    result = generate(request, timeout=GRPC_TEST_TIMEOUT)
    assert list(result.prompt_info.token_ids) == [18, 7, 3, 18]
    assert result.prompt_info.num_prompt_tokens == 4
    assert result.outputs.text == ""
    assert result.outputs.num_tokens == len(result.outputs.token_ids) == len(result.outputs.logprobs) == 2
    assert np.isfinite(result.outputs.logprobs).all()
    assert result.logprob_mode == pb.LOGPROB_MODE_BEHAVIOR
    assert result.outputs.finish_info == pb.FinishInfo(num_output_tokens=2, finish_reason=pb.FinishInfo.LENGTH)


def test_grpc_returns_unwarped_policy_scores(trainer_config, inference_server_config, generated_model_and_tokenizer):
    model, tokenizer = generated_model_and_tokenizer
    service = dataclasses.replace(inference_server_config.service, logprob_mode=LogprobMode.POLICY)
    config = dataclasses.replace(inference_server_config, service=service)
    with trainer_config.use_device_mesh(), hax.axis_mapping(trainer_config.compute_axis_mapping):
        server = InferenceServer.create(config, jax.tree.map(jnp.zeros_like, model), tokenizer)
    request = pb.GenerateRequest(
        token_ids=pb.TokenIds(ids=[18, 7, 3, 18]),
        temperature=0.7,
        sampling=pb.RandomSampling(top_p=0.05, seed=17),
        stopping=pb.StoppingCriteria(max_new_tokens=1),
        response=pb.ResponseOptions(output_token_ids=True, output_logprobs=True),
        expected_logprob_mode=pb.LOGPROB_MODE_POLICY,
    )
    with (
        server.shutdown_on_exit(),
        TestClient(server.app),
        grpc.insecure_channel(f"{config.host}:{server.app.state.grpc_port}") as channel,
    ):
        stub = inference_pb2_grpc.InferenceStub(channel)
        result = stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
        assert result.logprob_mode == pb.LOGPROB_MODE_POLICY
        # Zero logits give a uniform policy over the entire vocabulary even after top-p narrows the sampler.
        np.testing.assert_allclose(result.outputs.logprobs, [-np.log(model.Vocab.size)], atol=1e-5, rtol=0)

        request.expected_logprob_mode = pb.LOGPROB_MODE_BEHAVIOR
        with pytest.raises(grpc.RpcError) as mismatch:
            stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
        assert mismatch.value.code() == grpc.StatusCode.FAILED_PRECONDITION


def test_grpc_choices_keep_stop_sequences_and_indices(grpc_channel, test_client):
    _, server = test_client
    stub = inference_pb2_grpc.InferenceStub(grpc_channel)
    request = pb.GenerateRequest(
        token_ids=pb.TokenIds(ids=[18, 7, 3, 18]),
        sampling=pb.RandomSampling(seed=17),
        stopping=pb.StoppingCriteria(max_new_tokens=2),
        response=pb.ResponseOptions(output_token_ids=True, output_logprobs=True),
        expected_logprob_mode=pb.LOGPROB_MODE_BEHAVIOR,
    )
    first = stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
    stop = first.outputs.token_ids[0]
    other = (stop + 1) % server.inference_context.model.Vocab.size
    request.sampling.num_sequences = 2
    request.stopping.stop_sequences.add(ids=[other, other])
    request.stopping.stop_token_ids.append(stop)
    with pytest.raises(grpc.RpcError) as invalid:
        stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
    assert invalid.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    responses = list(stub.GenerateStream(request, timeout=GRPC_TEST_TIMEOUT))
    assert [r.HasField("prompt_info") for r in responses] == [True, False]
    assert [r.outputs.index for r in responses] == [0, 1]
    assert [list(r.outputs.token_ids) for r in responses] == [[stop], [stop]]
    assert all(len(r.outputs.logprobs) == 1 for r in responses)
    for response in responses:
        assert response.outputs.finish_info == pb.FinishInfo(
            num_output_tokens=1, finish_reason=pb.FinishInfo.STOP, stop_token_id=stop
        )


def test_grpc_rejects_unavailable_rollout_guarantees(grpc_channel):
    stub = inference_pb2_grpc.InferenceStub(grpc_channel)
    request = pb.GenerateRequest(token_ids=pb.TokenIds(ids=[18, 7]), expected_logprob_mode=pb.LOGPROB_MODE_POLICY)
    with pytest.raises(grpc.RpcError) as mismatch:
        stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
    assert mismatch.value.code() == grpc.StatusCode.FAILED_PRECONDITION

    request.ClearField("expected_logprob_mode")
    request.expected_policy_id = "policy-1"
    with pytest.raises(grpc.RpcError) as unsupported:
        stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
    assert unsupported.value.code() == grpc.StatusCode.UNIMPLEMENTED

    request.ClearField("expected_policy_id")
    request.stopping.max_new_tokens = TEST_MAX_SEQ_LEN
    with pytest.raises(grpc.RpcError) as invalid:
        stub.Generate(request, timeout=GRPC_TEST_TIMEOUT)
    assert invalid.value.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.fixture
def greedy_client(inference_server_config, local_gpt2_tokenizer, fixed_token_model):
    tokenizer = local_gpt2_tokenizer.with_chat_template(TEST_CHAT_TEMPLATE)
    token_ids = tokenizer.encode("a", add_special_tokens=False)
    assert len(token_ids) == 1
    model = fixed_token_model(len(tokenizer), token_ids[0])
    service = dataclasses.replace(inference_server_config.service, max_pages=32)
    config = dataclasses.replace(inference_server_config, service=service)
    with config.trainer.use_device_mesh(), hax.axis_mapping(config.trainer.compute_axis_mapping):
        server = InferenceServer.create(config, model, tokenizer)  # type: ignore[arg-type]
    try:
        with TestClient(server.app) as client:
            yield client, server
    finally:
        server.shutdown()


@pytest.mark.parametrize("chat", [False, True])
def test_openai_generation_reports_stop_at_the_token_limit(greedy_client, chat):
    client, _ = greedy_client
    path = "/v1/chat/completions" if chat else "/v1/completions"
    payload = {
        "model": TEST_MODEL_NAME,
        "max_tokens": 1,
        "temperature": 0,
        "seed": 17,
        "n": 2,
    }
    if chat:
        payload["messages"] = [{"role": "user", "content": "Hello, my name is"}]
    else:
        payload["prompt"] = "Hello, my name is"

    response = client.post(path, json=payload)
    assert response.status_code == 200, response.text
    assert [choice["finish_reason"] for choice in response.json()["choices"]] == ["length", "length"]

    stopped = client.post(path, json={**payload, "stop": ["A B", "a"]})
    assert stopped.status_code == 200, stopped.text
    assert [choice["finish_reason"] for choice in stopped.json()["choices"]] == ["stop", "stop"]


def test_grpc_multi_choice_generation_reports_stop_at_the_token_limit(greedy_client):
    _, server = greedy_client
    request = pb.GenerateRequest(
        token_ids=pb.TokenIds(ids=[18, 7, 3, 18]),
        sampling=pb.RandomSampling(seed=17, num_sequences=2),
        stopping=pb.StoppingCriteria(max_new_tokens=1),
        response=pb.ResponseOptions(output_token_ids=True, output_logprobs=True),
    )
    with grpc.insecure_channel(f"{server.config.host}:{server.app.state.grpc_port}") as channel:
        stub = inference_pb2_grpc.InferenceStub(channel)
        limited = [r.outputs for r in stub.GenerateStream(request, timeout=GRPC_TEST_TIMEOUT)]
        token = limited[0].token_ids[0]
        request.stopping.stop_sequences.add(ids=[7, token])
        request.stopping.stop_sequences.add(ids=[18, token])
        stopped = [r.outputs for r in stub.GenerateStream(request, timeout=GRPC_TEST_TIMEOUT)]

    assert len(limited) == len(stopped) == 2
    for by_length, by_stop in zip(limited, stopped, strict=True):
        assert by_length.finish_info == pb.FinishInfo(num_output_tokens=1, finish_reason=pb.FinishInfo.LENGTH)
        assert by_stop.finish_info == pb.FinishInfo(
            num_output_tokens=1, finish_reason=pb.FinishInfo.STOP, stop_sequence=pb.TokenIds(ids=[18, token])
        )
        assert by_stop.token_ids == by_length.token_ids
        assert by_stop.logprobs == by_length.logprobs


def test_chat_generation_reports_stop_on_an_end_of_turn_token(tmp_path, inference_server_config, fixed_token_model):
    llama3_style_chat_tokenizer().save_pretrained(tmp_path)
    tokenizer = load_tokenizer(str(tmp_path))
    model = fixed_token_model(len(tokenizer), tokenizer.get_vocab()["<|eot_id|>"])
    options = dataclasses.replace(
        inference_server_config,
        service=dataclasses.replace(inference_server_config.service, max_pages=32),
    )
    with options.trainer.use_device_mesh(), hax.axis_mapping(options.trainer.compute_axis_mapping):
        server = InferenceServer.create(options, model, tokenizer)  # type: ignore[arg-type]
    try:
        with TestClient(server.app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": TEST_MODEL_NAME,
                    "messages": [{"role": "user", "content": "hello"}],
                    "temperature": 0,
                    "max_tokens": 1,
                },
            )
            with grpc.insecure_channel(f"{server.config.host}:{server.app.state.grpc_port}") as channel:
                stub = inference_pb2_grpc.InferenceStub(channel)
                request = pb.GenerateRequest(text="hello", stopping=pb.StoppingCriteria(max_new_tokens=1))
                output = stub.Generate(request, timeout=GRPC_TEST_TIMEOUT).outputs
        assert output.finish_info == pb.FinishInfo(
            num_output_tokens=1, finish_reason=pb.FinishInfo.STOP, eos_token_id=tokenizer.get_vocab()["<|eot_id|>"]
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["finish_reason"] == "stop"
        assert response.json()["usage"]["completion_tokens"] == 1
    finally:
        server.shutdown()


def test_openai_rejects_stop_sequences_that_exceed_engine_capacity(test_client):
    client, server = test_client
    stops = ["A"] * (server.config.service.max_stop_seqs + 1)
    response = client.post(
        "/v1/completions",
        json={"model": TEST_MODEL_NAME, "prompt": "A", "max_tokens": 1, "stop": stops},
    )
    assert response.status_code == 400


def test_invalid_http_prompt_does_not_fail_grpc_generation(test_client, grpc_channel):
    client, _ = test_client
    stub = inference_pb2_grpc.InferenceStub(grpc_channel)
    pending = stub.Generate.future(
        pb.GenerateRequest(token_ids=pb.TokenIds(ids=[18, 7]), stopping=pb.StoppingCriteria(max_new_tokens=1)),
        timeout=GRPC_TEST_TIMEOUT,
    )
    response = client.post("/v1/completions", json={"model": TEST_MODEL_NAME, "prompt": "", "max_tokens": 1})
    assert response.status_code == 400
    assert pending.result().outputs.num_tokens == 1
