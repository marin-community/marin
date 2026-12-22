"""Pinned vLLM must validate the tokens that SkyRL actually serves."""

from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

pytest.importorskip("vllm")

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.exceptions import VLLMValidationError
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.outputs import LogprobsLists

from skyrl_train.inference_engines.response_topk import CHOICE_TOPK_KEY
from skyrl_train.inference_engines.vllm.compact_chat import CompactChatEngineClient
from skyrl_train.inference_engines.vllm.vllm_engine import (
    SkyRLOpenAIServingChat,
    _exact_chat_prompt_token_ids,
    _MinimalRequest,
    skip_candidate_text,
)

pytestmark = pytest.mark.manual


class RejectingRenderer:
    tokenizer = None

    async def render_chat_async(self, *args, **kwargs):
        raise ValueError("Reconstructed message text exceeds the prompt budget")


class ModelRegistry:
    lora_requests = {}

    def is_base_model(self, model):
        return model == "fixture"

    def model_name(self, lora_request):
        return "fixture"


class Engine:
    errored = False
    input_processor = None
    vllm_config = None

    def __init__(self):
        self.renderer = RejectingRenderer()
        self.model_config = SimpleNamespace(
            model="fixture",
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            max_model_len=65536,
            multimodal_config=None,
            enable_prompt_embeds=False,
            is_encoder_decoder=False,
            generation_config="vllm",
            get_diff_sampling_param=lambda: {},
        )

    def check_admission(self, n):
        pass

    async def is_tracing_enabled(self):
        return False


def serving_chat(engine):
    renderer = OnlineRenderer(
        model_config=engine.model_config,
        renderer=engine.renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="string",
    )
    return SkyRLOpenAIServingChat(
        engine_client=engine,
        models=ModelRegistry(),
        response_role="assistant",
        online_renderer=renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="string",
    )


@pytest.mark.asyncio
async def test_exact_tokens_bypass_invalid_reconstruction_without_disabling_normal_validation():
    engine = Engine()
    serving = serving_chat(engine)
    request = ChatCompletionRequest(
        model="fixture",
        messages=[{"role": "user", "content": "large reconstructed history"}],
        max_completion_tokens=16384,
        kv_transfer_params={"kept": "metadata"},
    )
    with pytest.raises(ValueError, match="Reconstructed message"):
        await serving.render_chat_request(request)
    token = _exact_chat_prompt_token_ids.set([10, 11, 12])
    try:
        conversation, prompts = await serving.render_chat_request(request)
    finally:
        _exact_chat_prompt_token_ids.reset(token)
    assert conversation == []
    assert prompts[0]["prompt_token_ids"] == [10, 11, 12]
    assert request.kv_transfer_params == {"kept": "metadata"}
    token = _exact_chat_prompt_token_ids.set([10] * 49153)
    try:
        with pytest.raises(VLLMValidationError, match="maximum context length"):
            await serving.render_chat_request(request)
    finally:
        _exact_chat_prompt_token_ids.reset(token)


@pytest.mark.asyncio
async def test_captured_chat_returns_sampler_arrays_without_decoding_candidates():
    """The sampled token leads each row. The first one lies outside the top two, the second inside."""
    rows = LogprobsLists(
        np.array([[4, 1, 2], [3, 3, 1]]),
        np.array([[-6.0, -0.5, -1.5], [-0.25, -0.25, -2.0]], dtype=np.float32),
        np.array([5, 1]),
        None,
    )

    class ScriptedEngine(Engine):
        def __init__(self):
            super().__init__()
            vocabulary = models.WordLevel({word: i for i, word in enumerate("abcde")}, unk_token="a")
            self.renderer.tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(vocabulary))

        async def generate(self, prompt, params, request_id, **kwargs):
            processor = OutputProcessor(self.renderer.tokenizer, log_stats=False)
            request = EngineCoreRequest(
                request_id, prompt["prompt_token_ids"], None, params, None, 0.0, None, None, None
            )
            request.external_req_id = request_id
            processor.add_request(request, None)
            skip_candidate_text(processor.request_states[request_id])
            step = EngineCoreOutput(request_id, [4, 3], rows, finish_reason=FinishReason.LENGTH)
            (output,) = processor.process_outputs([step]).request_outputs
            self.candidate_text = output.outputs[0].logprobs.decoded_tokens
            yield output

    engine = ScriptedEngine()
    serving = serving_chat(CompactChatEngineClient(engine))
    request = ChatCompletionRequest(
        model="fixture", messages=[{"role": "user", "content": "hi"}], max_completion_tokens=2, return_token_ids=True
    )
    response = await serving.complete(request, _MinimalRequest({}), [0, 1], 2)

    (choice,) = response["choices"]
    captured = choice[CHOICE_TOPK_KEY]
    assert choice["token_ids"] == [4, 3]
    assert choice["message"]["content"].split() == ["e", "d"]
    assert choice["logprobs"] is None
    assert captured.sampled_logprobs == [-6.0, -0.25]
    np.testing.assert_array_equal(captured.topk_indices, [[1, 2], [3, 1]])
    np.testing.assert_array_equal(captured.topk_logprobs, [[-0.5, -1.5], [-0.25, -2.0]])
    assert set(engine.candidate_text) == {None}
