# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render kept rows into V10.2-layout SFT cache rows with loss on every assistant turn.

Every assistant turn in a row is newly generated and verified, so each one is supervised: its reasoning,
its answer and its ``<|eot_id|>``. Earlier turns' reasoning stays in the history, as the Marin chat
template renders it and as V10.2 IF-chat v3 multi-turn rows do.

Layout copied from the V10.2 caches (and the MRCR rows): weights are prediction-indexed (weight at i
trains token i+1), and each document ends ``<|eot_id|>``, ``Ġ``, ``<|end_of_text|>`` with weights 1, 1, 0.

Thinking: every row is thinking-on with non-empty native reasoning. Half the rows (chosen by a hash of
the row id) render with ``enable_thinking=True``, which adds the ``Reasoning: /think`` system header
the V10.2 Nemotron leaves carry; the other half render with no header, like the relay-built leaves.
There are no empty-think or ``/nothink`` rows.
"""

import hashlib

import numpy as np

LOSS_MODE = "all_assistant_turns"


def chat_template_kwargs(row_id: str) -> dict:
    return {"enable_thinking": True} if hashlib.sha256(row_id.encode()).digest()[0] % 2 == 0 else {}


def render_all_assistant(row: dict, tokenizer) -> dict:
    """Return ``input_ids`` and prediction-indexed ``loss_weights`` for one kept row."""
    messages = row["messages"]
    if messages[-1]["role"] != "assistant":
        raise ValueError("A row must end with an assistant turn")
    for m in messages:
        if m["role"] == "system":
            raise ValueError("Rows carry no system message")
        if m["role"] == "assistant" and (not m.get("reasoning_content", "").strip() or "<think" in m["content"]):
            raise ValueError("Every assistant turn needs native reasoning_content and no think tags")
    opts = dict(tokenize=True, return_dict=False, **chat_template_kwargs(row["id"]))
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **opts)
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
    if full[-1] != eot or eos in full:
        raise ValueError("Unexpected document-boundary tokens")
    weights = np.zeros(len(full) + 2, dtype=np.float32)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(messages[:i], add_generation_prompt=True, **opts)
        upto = tokenizer.apply_chat_template(messages[: i + 1], add_generation_prompt=False, **opts)
        if full[: len(prefix)] != prefix or full[: len(upto)] != upto or upto[-1] != eot:
            raise ValueError(f"Turn {i} does not render as a prefix of the row")
        weights[len(prefix) - 1 : len(upto) - 1] = 1.0  # predict the turn's first token through its <|eot_id|>
    ids = [*full, tokenizer.convert_tokens_to_ids("Ġ"), eos]
    weights[len(full) - 1 : len(full) + 1] = 1.0  # EOT predicts the space, the space predicts EOS (as V10.2)
    return {"input_ids": np.asarray(ids, dtype=np.int32), "loss_weights": weights}
