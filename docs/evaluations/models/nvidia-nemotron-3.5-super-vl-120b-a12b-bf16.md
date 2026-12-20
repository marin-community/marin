---
code_anchors:
- target: experiments/evaluation/serve/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml
  sha256: 03f2db2a677171fabb02819841b31b7b9748af3275e1d84c04f5b6b0abfe2a66
---
# Nemotron 3.5 Super VL (120B-A12B bf16)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** NVIDIA; NVIDIA OpenMDW License ([model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)).
- **Architecture:** ~120.7B total / ~12B active hybrid Mamba-2 / Attention / MoE vision-language model (`NemotronH_Omni_Reasoning_V3`; 88 layers: 40 Mamba-2, 8 Attention, 40 MoE with top-22 routing across 512 routed + 1 shared expert), paired with a RADIO v2.5-H vision encoder and a built-in Multi-Token Prediction (MTP) head.
- **Native context & precision:** 1,048,576 tokens (1M); full bf16 weights (249 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:nvidia-nemotron-3.5-super-vl-120b-a12b-bf16 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `nvidia-nemotron-3.5-super-vl-120b-a12b-bf16` ([`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml)) |
| Weights | [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) @ [`fb0ee0bc6b3f`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/tree/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe) |
| Tokenizer | [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) @ [`fb0ee0bc6b3f`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/tree/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x H100; TP4 |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `nemotron_v3` |
| Tool-call parser | `qwen3_coder` |
| Extra vLLM args | `--enable-prefix-caching` |
| Agent kwargs | `thinking_format=chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}` |
<!-- END GENERATED: model:nvidia-nemotron-3.5-super-vl-120b-a12b-bf16 -->

## Serving Rationale

Nemotron 3.5 Super VL 120B-A12B serves text-only in bf16 on 4x H100 at TP4 and `max_model_len: 262144` using Marin's vLLM fork, following the model card's 4x H100 TP4 recipe and parsers while omitting optional MTP speculative decoding.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** Reasoning enabled by default.
- **Thinking-off:** `enable_thinking=false` is honored directly by the chat template.

## Known Caveats

- **Served below native context:** Served at 262,144 tokens rather than its 1M native context window ([`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml)).
