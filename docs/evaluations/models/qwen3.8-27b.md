---
code_anchors:
- target: experiments/evaluation/serve/models/Qwen/Qwen3.8-27B.yaml
  sha256: 74b19250499ccd89655d8bd9b7f1316972b1df366abbfc026e7e9b214c925c24
---
# Qwen 3.8 27B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Qwen (Alibaba); Apache 2.0 ([model card](https://huggingface.co/Qwen/Qwen3.8-27B)).
- **Architecture:** 27B dense hybrid linear-attention multimodal model (`Qwen3_5ForConditionalGeneration`, text + image + video) pairing linear-attention layers with periodic full-attention layers.
- **Native context & precision:** 262,144 tokens (256K); bf16 weights (56 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:qwen3.8-27b -->
| Field | Configured value |
| --- | --- |
| Catalog key | `qwen3.8-27b` ([`Qwen3.8-27B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/Qwen/Qwen3.8-27B.yaml)) |
| Weights | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) @ [`37561816e66b`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) |
| Tokenizer | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) @ [`37561816e66b`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) |
| Prompt format | `chat` |
| Hardware & parallelism | 2x H100; TP2 |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `qwen3` |
| Tool-call parser | `qwen3_coder` |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--enable-prefix-caching` |
| Agent kwargs | `thinking_format=qwen-chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}` |
<!-- END GENERATED: model:qwen3.8-27b -->

## Serving Rationale

Qwen 3.8 27B serves text-only on 2x H100 at TP2 and its full native `max_model_len: 262144` using Marin's vLLM fork with the vLLM recipe's `qwen3` reasoning parser and `qwen3_coder` tool-call parser.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** Thinking enabled by default at `reasoning_effort: xhigh`. Qwen recommends `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` in thinking mode.
- **Thinking-off:** `enable_thinking=false` is honored directly by the chat template. Qwen recommends `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5` in non-thinking mode (protocols that leave sampling at model defaults use the checkpoint's default sampling config).

## Known Caveats

_No substantiated caveats recorded yet._
