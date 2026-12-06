"""Final-assistant-only SFT rendering for real-trace rows.

Mechanism: rows become a Levanter prebuilt cache (`PrebuiltLmDatasetFormat(input_ids_key="input_ids",
loss_weights_key="loss_weights")`), the format of every V10.2 component. The row layout copies the V10.2 caches
(checked on IF v2/v3 chat and four opencode leaves): weights are target-aligned (weight at i trains token i+1), and
each document ends `<|eot_id|>`, `Ġ` (id 220), `<|end_of_text|>` with weights 1, 1, 0. The default chat path (`ChatLmDatasetFormat` ->
`ChatProcessor`) cannot be used: its `{% generation %}` mask gives loss to every assistant turn, and the earlier
assistant turns here are existing SFT data.

Row schema fields used: `messages` (final message is the new assistant reply with `reasoning_content`),
`supervised_message_index` (must equal len(messages) - 1) and `chat_template_kwargs`.
"""
import numpy as np

LOSS_MODE = "final_assistant_only"


def document_tail(tokenizer):
    """Tokens V10.2 caches put after the final <|eot_id|>: a space token, then <|end_of_text|>."""
    return [tokenizer.convert_tokens_to_ids("\u0120"), tokenizer.convert_tokens_to_ids("<|end_of_text|>")]


def render_final_only(row, tokenizer):
    """Return input_ids and loss_weights; weight 1 only where the next token is part of the final reply."""
    messages = row["messages"]
    if row["supervised_message_index"] != len(messages) - 1 or messages[-1]["role"] != "assistant":
        raise ValueError("Only the final assistant message may be supervised")
    if not messages[-1].get("reasoning_content") or "<think>" in messages[-1]["content"]:
        raise ValueError("Final reply must carry native reasoning_content and no think tags")
    opts = dict(tokenize=True, return_dict=False, **row.get("chat_template_kwargs", {}))
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **opts)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **opts)
    if not prefix or full[: len(prefix)] != prefix:
        raise ValueError("Generation prompt is not a prefix of the rendered row")
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    eos = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
    if full[-1] != eot or eos in full:
        raise ValueError("Unexpected document-boundary tokens")
    full = [*full, *document_tail(tokenizer)]
    weights = np.zeros(len(full), dtype=np.float32)
    # The last prefix token predicts the first reply token; EOT predicts the space, the space predicts EOS (as V10.2).
    weights[len(prefix) - 1 : -1] = 1.0
    return {"input_ids": np.asarray(full, dtype=np.int32), "loss_weights": weights}
