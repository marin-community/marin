---
code_anchors:
- target: experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml
  sha256: a27fca1d8056ef5777958e3146d111a79f8d30ac23e86dfa96edba092006d94b
---
# DeepSeek V4.1 Flash (1017)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** DeepSeek; MIT ([model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Architecture:** Natively multimodal Mixture-of-Experts with a ~552B Causal Encoder-Decoder backbone (20 encoder + 20 decoder layers) plus a 196B Engram conditional-memory hash table, activating ~8B parameters per token during prefill and ~16B during decode, with Compressed Sparse Attention 2 (CSA2).
- **Native context & precision:** 1,048,576 tokens (1M); native FP8 weights (510 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:deepseek-v4.1-flash-1017 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `deepseek-v4.1-flash-1017` ([`DeepSeek-V4.1-Flash-1017.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml)) |
| Weights | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ [`08c8657f0229`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) |
| Tokenizer | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ [`08c8657f0229`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) |
| Prompt format | `chat` |
| Hardware & parallelism | 8x H100; TP8; mem `1600g`; disk `700g` |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stage_local` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `deepseek_v41` |
| Tool-call parser | `deepseek_v41` |
| Max batched tokens | 4,096 |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--enable-prefix-caching` `--tokenizer-mode` `deepseek_v41` `--engram-config` `{"cpu_offload":true}` `--default-chat-template-kwargs` `{"reasoning_effort":"max"}` |
| Agent kwargs | `thinking_format=chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true,"drop_thinking":false}}`, `interleaved_thinking=True` |
<!-- END GENERATED: model:deepseek-v4.1-flash-1017 -->

## Serving Rationale

DeepSeek V4.1 Flash (1017) serves text-only on 8x H100 at TP8 and `max_model_len: 262144` per the vLLM recipe, offloading Engram tables to host memory (`--engram-config '{"cpu_offload":true}'`) and bounding `max_num_batched_tokens: 4096`. Weights are staged to local disk (`stage_local`, `700g` disk, `1600g` host memory) because its 98.3 GB Engram tensor exhausts host buffers under object-store streaming and exceeds a single 80 GB GPU during distributed loading. `--tokenizer-mode deepseek_v41` renders DeepSeek's reference prompt encoding; optional DSpark speculative decoding is omitted.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `--default-chat-template-kwargs '{"reasoning_effort":"max"}'` raises the template default from `high` (75/100) to `max` (100/100) to match DeepSeek's reported benchmark settings across both chat and agent runs.
- **Thinking-off:** `enable_thinking=false` is honored directly by the chat template and overrides the server default.

## Known Caveats

- **Server-side reasoning-effort override:** Overrides the template default `reasoning_effort` from `high` to `max` via `--default-chat-template-kwargs` ([`DeepSeek-V4.1-Flash-1017.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml)) to match DeepSeek's reported evaluation settings.
- **Served below native context:** Served at 262,144 tokens rather than its 1M native context window ([`DeepSeek-V4.1-Flash-1017.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml)).
