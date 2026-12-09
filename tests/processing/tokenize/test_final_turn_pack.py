# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

import numpy as np
import pytest
from fray.types import ResourceConfig
from haliax import Axis
from levanter.data.text.datasets import dataset_for_component
from levanter.store.cache import TreeCache
from marin.execution.artifact import read_record
from marin.execution.lazy import OUT, apply, run
from marin.execution.remote import remote
from marin.processing.tokenize.final_turn_pack import (
    FinalTurnCache,
    build_final_turn_cache,
    check_packed_sequence,
    pack_first_fit_decreasing,
    render_final_turn,
)

HEADER, EOT, EOS, SPACE, THINK = 1, 2, 3, 4, 5
ROLES = {"user": 6, "assistant": 7}
SPECIAL = {"<|eot_id|>": EOT, "<|end_of_text|>": EOS, "Ġ": SPACE}


class LlamaLikeTokenizer:
    """Renders ``<header> role content... <eot>`` per message, one token per character."""

    def convert_tokens_to_ids(self, token: str) -> int:
        return SPECIAL[token]

    def apply_chat_template(self, conversation, *, add_generation_prompt, tokenize, return_dict, **kwargs):
        ids = []
        for message in conversation:
            ids += [HEADER, ROLES[message["role"]]]
            if message.get("reasoning_content"):
                ids += [THINK, *self._text(message["reasoning_content"]), THINK]
            ids += [*self._text(message["content"]), EOT]
        if add_generation_prompt:
            ids += [HEADER, ROLES["assistant"]]
        return ids

    @staticmethod
    def _text(text: str) -> list[int]:
        return [100 + ord(c) % 50 for c in text]


def _row(row_id: str, turns: int, reply: str = "ok") -> dict:
    messages = []
    for k in range(turns):
        messages += [{"role": "user", "content": f"q{k}"}, {"role": "assistant", "content": f"a{k}"}]
    messages += [
        {"role": "user", "content": "last"},
        {"role": "assistant", "content": reply, "reasoning_content": "why"},
    ]
    return {"id": row_id, "messages": messages, "supervised_message_index": len(messages) - 1}


def test_render_supervises_only_the_final_reply_and_its_document_end():
    document = render_final_turn(_row("r", turns=2), LlamaLikeTokenizer())
    ids, weights = document.input_ids, document.loss_weights
    assert ids[-3:].tolist() == [EOT, SPACE, EOS]
    # Targets are the tokens after each weighted position: the final reply, then the space and end-of-text.
    targets = ids[1:][weights[:-1] > 0].tolist()
    reply = [THINK, *LlamaLikeTokenizer._text("why"), THINK, *LlamaLikeTokenizer._text("ok"), EOT, SPACE, EOS]
    assert targets == reply
    assert weights[-1] == 0


def test_render_rejects_a_row_whose_supervised_message_is_not_last():
    row = _row("r", turns=1)
    row["supervised_message_index"] = 1
    with pytest.raises(ValueError, match="final assistant"):
        render_final_turn(row, LlamaLikeTokenizer())


def test_first_fit_decreasing_respects_length_and_document_caps():
    bins = pack_first_fit_decreasing([6, 5, 4, 3, 2, 1], seq_len=10, max_docs=2)
    lengths = [6, 5, 4, 3, 2, 1]
    assert sorted(k for members in bins for k in members) == list(range(6))
    assert all(sum(lengths[k] for k in members) <= 10 and len(members) <= 2 for members in bins)
    assert bins == [[0, 2], [1, 3], [4, 5]]


def test_check_rejects_supervision_that_crosses_a_document_boundary():
    input_ids = np.array([10, 11, EOS, 12, 13, EOS, EOS, EOS], dtype=np.int32)
    weights = np.array([0, 1, 1, 0, 1, 0, 0, 0], dtype=np.float32)  # position 2 is an EOS that predicts token 12
    with pytest.raises(ValueError, match="another document"):
        check_packed_sequence(input_ids, weights, eos_id=EOS, document_count=2)


def test_cache_reads_back_through_the_prebuilt_loader(tmp_path):
    rows = [_row(f"r{k}", turns=k, reply="x" * (3 * k + 1)) for k in range(5)]
    tokenizer = LlamaLikeTokenizer()
    seq_len = 96
    data = build_final_turn_cache(
        rows,
        tokenizer=tokenizer,
        tokenizer_name="fixture",
        output_path=str(tmp_path),
        seq_len=seq_len,
        max_docs=3,
    )
    assert data.documents == 5

    exemplar = {"input_ids": np.zeros(0, np.int32), "loss_weights": np.zeros(0, np.float32)}
    dataset = dataset_for_component(
        data.as_component(),
        Axis("position", seq_len),
        TreeCache.load(data.cache_path, exemplar),
        eos_id=EOS,
        block_cross_document_attention=True,
        remainder="drop",
    )
    examples = asyncio.run(dataset.get_batch(list(range(data.packed_sequences))))
    supervised = 0
    for example in examples:
        tokens, weights = np.asarray(example.tokens), np.asarray(example.loss_weight)
        segment_ids = example.attn_mask.segment_ids
        segments = np.asarray(segment_ids[0] if isinstance(segment_ids, tuple) else segment_ids)
        hot = np.flatnonzero(weights > 0)
        assert np.array_equal(segments[hot], segments[hot + 1])
        supervised += int(weights.sum())
        assert tokens[-1] == EOS
    assert supervised == data.supervised_tokens


def _build_fixture_cache(output_path: str, seq_len: int, max_docs: int) -> FinalTurnCache:
    rows = [_row(f"r{k}", turns=k, reply="x" * (3 * k + 1)) for k in range(5)]
    return build_final_turn_cache(
        rows,
        tokenizer=LlamaLikeTokenizer(),
        tokenizer_name="fixture",
        output_path=output_path,
        seq_len=seq_len,
        max_docs=max_docs,
    )


def test_remote_cache_step_records_every_cache_field(tmp_path, monkeypatch):
    """The cache step runs as ``apply(..., remote(fn))``; its record must carry the cache result."""
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    step = apply(
        "sft/fixture",
        remote(_build_fixture_cache, resources=ResourceConfig.with_cpu()),
        version="2026.12.09",
        artifact_type=FinalTurnCache,
        output_path=OUT,
        seq_len=96,
        max_docs=3,
    )
    [built] = run(step)

    record = read_record(built.path)
    assert record is not None and record.result is not None
    fields = set(FinalTurnCache.model_fields) - {"path"}
    assert len(fields) == 8
    assert fields <= set(record.result)
    loaded = FinalTurnCache.raw_load(built.path)
    assert loaded == built
    assert loaded.documents == 5 and loaded.tokenizer == "fixture" and loaded.eos_id == EOS
