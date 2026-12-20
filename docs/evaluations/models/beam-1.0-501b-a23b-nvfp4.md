---
code_anchors:
- target: experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml
  sha256: ff23bf86c644bc0c575db86cdf45f680ed3b60d0d121a92844fdf29417990818
---
# Beam 1.0 (501B-A23B NVFP4)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Reflection; Apache 2.0 ([model card](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4)).
- **Architecture:** ~501.3B total / ~23.4B active sparse Mixture-of-Experts (`BeamForCausalLM`) with hybrid sliding-window attention and a modified Harmony message format (`<|return|>` / `<|call|>` delimiters and an internal analysis channel).
- **Native context & precision:** 1,048,576 tokens (1M); evaluated in Reflection's ModelOpt NVFP4 checkpoint (NVFP4 on routed experts, bf16 elsewhere; 294 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:beam-1.0-501b-a23b-nvfp4 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `beam-1.0-501b-a23b-nvfp4` ([`Beam-1.0-501B-A23B-NVFP4.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml)) |
| Weights | [`reflection/Beam-1.0-501B-A23B-NVFP4`](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4) @ [`bf06a4cef066`](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4/tree/bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8) |
| Tokenizer | [`reflection/Beam-1.0-501B-A23B-NVFP4`](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4) @ [`bf06a4cef066`](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4/tree/bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4 |
| vLLM runtime | `upstream` `0.34.0` |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `beam` |
| Tool-call parser | `beam` |
| Extra vLLM args | `--enable-prefix-caching` `--kv-cache-dtype` `fp8` |
| Thinking-off override | `reasoning_effort=minimal` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:beam-1.0-501b-a23b-nvfp4 -->

## Serving Rationale

Beam 1.0 501B-A23B NVFP4 serves on a single 4x GB200 node at TP4 with an FP8 KV cache and `max_model_len: 262144`, following vLLM's Blackwell Beam recipe on upstream vLLM `0.34.0` because Marin's vLLM fork does not register `BeamForCausalLM`. Marin omits the optional DFlash2 speculative decoding drafter (`reflection/Beam-1.0-501B-A23B-DFlash2`) recommended in the upstream serving recipe.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: max` (template default).
- **Thinking-off:** `reasoning_effort: minimal` via `thinking_off_template_kwargs`, because the chat template has no non-reasoning mode.
- **Interleaved thinking:** Reflection's evaluation guide requires prior assistant turns to retain their reasoning channel, so `interleaved_thinking: true` is enabled for Terminus.

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=minimal` ([`Beam-1.0-501B-A23B-NVFP4.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml)) and must be labeled accordingly, not as non-thinking ([Policy Governance](../governance.md)).
- **Quantized checkpoint:** Evaluated in Reflection's official NVFP4 routed-expert checkpoint (`reflection/Beam-1.0-501B-A23B-NVFP4`) with an FP8 KV cache rather than bf16 ([`Beam-1.0-501B-A23B-NVFP4.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml)).
- **Served below native context:** Served at 262,144 tokens rather than its 1M native context window ([`Beam-1.0-501B-A23B-NVFP4.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/reflection/Beam-1.0-501B-A23B-NVFP4.yaml)).
