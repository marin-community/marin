---
code_anchors:
- target: experiments/evaluation/serve/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml
  sha256: 03f2db2a677171fabb02819841b31b7b9748af3275e1d84c04f5b6b0abfe2a66
---
# NVIDIA Nemotron 3.5 Super VL 120B-A12B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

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

Nemotron 3.5 Super VL 120B-A12B is a hybrid Mamba/attention MoE with a vision encoder (249 GB bf16). It follows the model card's 4x H100 TP4 vLLM recipe and parsers at `max_model_len: 262144`, without the card's MTP speculative decoding.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** thinking on (template default).
- **Thinking-off:** `enable_thinking=false` (honored by the chat template).

## Known Caveats

- Served text-only without the model card's MTP speculative decoding ([`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml)).
