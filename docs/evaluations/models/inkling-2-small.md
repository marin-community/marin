---
code_anchors:
- target: experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small.yaml
  sha256: e546713c52c9a4fdc7ae5dfdfdecb29dcad0b4d0c96b0267c57bd749cf116050
---
# Inkling 2 Small

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Thinking Machines Lab; Apache 2.0 with model Acceptable Use Policy ([model card](https://huggingface.co/thinkingmachines/Inkling-2-Small)).
- **Architecture:** 594B total / 17B active multimodal (text + image) Mixture-of-Experts with hybrid attention and short-convolution layers, shipping with an optional bundled DSpark speculator (`mtp.safetensors`).
- **Native context & precision:** 1,048,576 tokens (1M); native NVFP4 checkpoint (393 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:inkling-2-small -->
| Field | Configured value |
| --- | --- |
| Catalog key | `inkling-2-small` ([`Inkling-2-Small.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small.yaml)) |
| Weights | [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) @ [`885d78bfca61`](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) |
| Tokenizer | [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) @ [`885d78bfca61`](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4; disk `600g` |
| vLLM runtime | `upstream` `0.34.1rc1.dev13+g12eb1d4ee` nightly `12eb1d4eec92` (cu132) |
| Max model length | 262,144 tokens |
| Weight loading | `stage_local` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `inkling` |
| Tool-call parser | `inkling` |
| Multimodal limits | `{"image":0}` |
| Extra vLLM args | `--default-chat-template-kwargs` `{"reasoning_effort":"xhigh"}` |
| Thinking-off override | `reasoning_effort=none` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:inkling-2-small -->

## Serving Rationale

Inkling 2 Small serves text-only on one 4x GB200 node at TP4 and `max_model_len: 262144` per the vLLM recipe, omitting the optional DSpark speculative decoder. Because Inkling support is not yet in a released vLLM version (`v0.34.0`), the catalog pins an upstream vLLM nightly commit (`vllm_nightly`, to be replaced once vLLM `0.35.0` ships). Weights use `object_store_load_mode: stage_local` because the repository ships `mtp.safetensors` outside its weight index, which object-store streaming would otherwise load as model weights.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: xhigh` (configured via `--default-chat-template-kwargs`; scale runs from `none` to `max`).
- **Thinking-off:** `reasoning_effort: none` via `thinking_off_template_kwargs` (genuinely disables reasoning).

## Known Caveats

- **Pinned vLLM nightly:** Runs a pinned upstream vLLM nightly commit (`cu132`, [`Inkling-2-Small.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small.yaml)) because Inkling support is not yet in vLLM `0.34.0`.
- **Served below native context:** Served at 262,144 tokens rather than its 1M native context window ([`Inkling-2-Small.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small.yaml)).
