# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import transformers
from levanter.testing.tokenizer import llama3_style_chat_tokenizer
from marin.inference.config import InferenceModelConfig
from marin.inference.vllm_server import resolve_model_name_or_path

from tests.vllm.tpu_availability import skip_if_no_tpu


@skip_if_no_tpu
def test_local_llm_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "1")
    torch = pytest.importorskip("torch")

    tokenizer = llama3_style_chat_tokenizer()
    tokenizer.save_pretrained(tmp_path)
    config = transformers.LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)

    _check_completion(
        InferenceModelConfig(
            name="tiny-llama", path=str(tmp_path), engine_kwargs={"max_model_len": 128, "dtype": "bfloat16"}
        ),
    )


@skip_if_no_tpu
@pytest.mark.manual
@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true", reason="requires a private GCS checkpoint")
def test_tpu_streaming_checkpoint_inference():
    _check_completion(
        InferenceModelConfig(
            name="test-llama-200m",
            path="gs://marin-us-east5/gcsfuse_mount/perplexity-models/llama-200m",
            engine_kwargs={"max_model_len": 1024},
        ),
    )


def _check_completion(config: InferenceModelConfig):
    vllm = pytest.importorskip("vllm")
    model_path, model = resolve_model_name_or_path(config)
    llm = vllm.LLM(model=model_path, **model.engine_kwargs)
    (result,) = llm.generate("hello", vllm.SamplingParams(max_tokens=4, temperature=0, ignore_eos=True))
    assert result.outputs[0].text.strip()
