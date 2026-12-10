---
code_anchors:
- target: experiments/evaluation/serve/models/ibm-granite/granite-4.2-30b.yaml
  sha256: 06f8e4f6f9d946a676ec838420cda5d5b698086eca04d70d872fedad34250097
---
# Granite 4.2 30B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:granite-4.2-30b -->
| Field | Configured value |
| --- | --- |
| Catalog key | `granite-4.2-30b` ([`granite-4.2-30b.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/ibm-granite/granite-4.2-30b.yaml)) |
| Weights | [`ibm-granite/granite-4.2-30b`](https://huggingface.co/ibm-granite/granite-4.2-30b) @ [`9e668ce1c538`](https://huggingface.co/ibm-granite/granite-4.2-30b/tree/9e668ce1c538387ef24d3644e9b0606647762636) |
| Tokenizer | [`ibm-granite/granite-4.2-30b`](https://huggingface.co/ibm-granite/granite-4.2-30b) @ [`9e668ce1c538`](https://huggingface.co/ibm-granite/granite-4.2-30b/tree/9e668ce1c538387ef24d3644e9b0606647762636) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x H100; TP4 |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 131,072 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `nemotron_v3` |
| Tool-call parser | `qwen3_coder` |
| Extra vLLM args | `--enable-prefix-caching` |
| Agent kwargs | `thinking_format=chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}` |
<!-- END GENERATED: model:granite-4.2-30b -->

## Serving Rationale

Granite 4.2 30B is a dense 30B model (59 GB bf16, 128k native context). It uses vLLM's built-in `nemotron_v3` reasoning parser (per the model card, compatible with its `<think>` format) and `qwen3_coder` for tool calls. It serves TP4 on 4x H100 at `max_model_len: 131072` rather than TP2 because every layer attends globally, leaving too little KV cache at TP2 for concurrent 131k sequences.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** thinking on (template default).
- **Thinking-off:** `enable_thinking=false` (honored by the chat template).

## Known Caveats

- Native context is 131,072 tokens ([`granite-4.2-30b.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/ibm-granite/granite-4.2-30b.yaml)), below the 262,144-token window used by longer-context baselines ([Runtime & Error Semantics](../runtime.md)).
