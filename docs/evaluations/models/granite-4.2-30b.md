---
code_anchors:
- target: experiments/evaluation/serve/models/ibm-granite/granite-4.2-30b.yaml
  sha256: 06f8e4f6f9d946a676ec838420cda5d5b698086eca04d70d872fedad34250097
---
# Granite 4.2 30B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** IBM; Apache 2.0 ([model card](https://huggingface.co/ibm-granite/granite-4.2-30b)).
- **Architecture:** 30B dense decoder-only Transformer (`GraniteForCausalLM`) with global Grouped-Query Attention (32 query / 8 KV heads) in every layer, SwiGLU MLP, and RoPE ($\theta = 10^7$).
- **Native context & precision:** 131,072 tokens (128K native); bf16 weights (59 GB).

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

Granite 4.2 30B serves on 4x H100 at TP4 (`max_model_len: 131072`) using Marin's vLLM fork. TP4 is used instead of TP2 because global attention in every layer left TP2 with KV-cache capacity for only about two full-context sequences, causing agent episodes to queue past their package wall-clock limits. Per the model card, vLLM's built-in `nemotron_v3` reasoning parser handles its `<think>...</think>` format without an external plugin, paired with `qwen3_coder` for tool calls.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** Thinking enabled by default. IBM's baseline evaluation examples use `temperature=1.0` and `top_p=0.95`.
- **Thinking-off:** `enable_thinking=false` is honored directly by the chat template.

## Known Caveats

- **Native 128K window:** Native context is 131,072 tokens ([`granite-4.2-30b.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/ibm-granite/granite-4.2-30b.yaml)), below the 262,144-token window used by longer-context baselines ([Runtime & Error Semantics](../runtime.md)).
