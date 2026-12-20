---
code_anchors:
- target: experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml
  sha256: 0d13bbd0e8406c5060a796b4791ac35625d646cd5bfa1a41c1e7a7caf581faeb
---
# Gemma 4 31B-it

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Google; Apache 2.0 ([model card](https://huggingface.co/google/gemma-4-31B-it)).
- **Architecture:** 31B dense multimodal (text + image) decoder with native reasoning and tool-calling support.
- **Native context & precision:** 262,144 tokens (256K); bf16 weights (63 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:gemma-4-31b-it -->
| Field | Configured value |
| --- | --- |
| Catalog key | `gemma-4-31b-it` ([`gemma-4-31B-it.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml)) |
| Weights | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) @ [`842da3794eaa`](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) |
| Tokenizer | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) @ [`842da3794eaa`](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x H100; TP4 |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `gemma4` |
| Tool-call parser | `gemma4` |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--enable-prefix-caching` `--default-chat-template-kwargs` `{"enable_thinking":true}` |
| Agent kwargs | `thinking_format=chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}` |
<!-- END GENERATED: model:gemma-4-31b-it -->

## Serving Rationale

Gemma 4 31B-it serves text-only on 4x H100 at TP4 and its full native `max_model_len: 262144` using Marin's vLLM fork with the `gemma4` reasoning and tool-call parsers. Because the upstream chat template defaults to thinking off, Marin sets `--default-chat-template-kwargs '{"enable_thinking":true}'` at the server so agent harnesses and model-default protocols run with thinking enabled while thinking-off benchmarks override it cleanly.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `enable_thinking: true` via server default (`--default-chat-template-kwargs`).
- **Thinking-off:** `enable_thinking=false` is honored directly by the chat template and overrides the server default.

## Known Caveats

- **Server-side thinking default override:** The upstream Gemma 4 template defaults to thinking off; Marin sets `enable_thinking=true` by default on the server ([`gemma-4-31B-it.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml)) so model-default and agent protocols run with reasoning enabled.
