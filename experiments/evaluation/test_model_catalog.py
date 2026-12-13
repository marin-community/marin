# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.evaluation.models import model_catalog_paths, models


def test_thinking_catalog_entries_name_a_reasoning_parser_and_a_window():
    """A model released as always thinking needs both, or its thinking is graded as the answer and vLLM sizes its
    KV cache for the native window, which may not fit the declared GPUs."""
    catalog = models()
    thinking = {
        name: catalog[name]
        for name in model_catalog_paths()
        if "thinking" in catalog[name].location.rsplit("/", 1)[-1].lower()
    }
    assert "qwen3-30b-a3b-thinking-2507" in thinking
    incomplete = {
        name: (model.serve.reasoning_parser, model.serve.max_model_len)
        for name, model in thinking.items()
        if model.serve is None or model.serve.reasoning_parser is None or model.serve.max_model_len is None
    }
    assert incomplete == {}
