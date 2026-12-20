---
code_anchors:
- target: experiments/evaluation/serve/models/Qwen/Qwen3.8-27B.yaml
  sha256: 68b11f7b01b715ce35cae08549dccbf8763eb970d23d6f4ecc90839f31d4a92d
---
# Qwen 3.8 27B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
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
| Agent kwargs | `thinking_format=qwen-chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}`, `interleaved_thinking=True` |
<!-- END GENERATED: model:qwen3.8-27b -->

## Serving Rationale

Qwen 3.8 27B serves text-only on 2x H100 at TP2 and its full native `max_model_len: 262144` using Marin's vLLM fork with the vLLM recipe's `qwen3` reasoning parser and `qwen3_coder` tool-call parser.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** Thinking enabled by default at `reasoning_effort: xhigh`. Qwen recommends `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` in thinking mode.
- **Thinking-off:** `enable_thinking=false` is honored directly by the chat template. Qwen recommends `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5` in non-thinking mode (protocols that leave sampling at model defaults use the checkpoint's default sampling config).
