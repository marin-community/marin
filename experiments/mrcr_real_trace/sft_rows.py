"""Final-assistant-only SFT rendering for real-trace rows.

Mechanism: rows become a Levanter prebuilt cache (`PrebuiltLmDatasetFormat(input_ids_key="input_ids",
loss_weights_key="loss_weights")`), the same path as the #635 MRCR cache builder (`chat_assistant_only`,
target-aligned prediction weights, document EOS). The default chat path (`ChatLmDatasetFormat` ->
`ChatProcessor`) cannot be used: its `{% generation %}` mask gives loss to every assistant turn, and the earlier
assistant turns here are existing SFT data.

Row schema fields used: `messages` (final message is the new assistant reply with `reasoning_content`),
`supervised_message_index` (must equal len(messages) - 1) and `chat_template_kwargs`.
"""
import numpy as np

LOSS_MODE = "final_assistant_only"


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
    full = [*full, eos]
    weights = np.zeros(len(full), dtype=np.float32)
    # The last prefix token predicts the first reply token; the final EOT predicts EOS; EOS predicts nothing.
    weights[len(prefix) - 1 : -1] = 1.0
    return {"input_ids": np.asarray(full, dtype=np.int32), "loss_weights": weights}
