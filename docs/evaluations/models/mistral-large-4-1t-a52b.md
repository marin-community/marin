---
code_anchors:
- target: experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml
  sha256: 476111e76b9ecdb7451d35ef1287def041a5eb337166703d8948c073ff46a466
---
# Mistral Large 4 (1T-A52B)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Mistral AI; modified MIT open-weight license permitting commercial use except competing Model-as-a-Service APIs ([model card](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)).
- **Architecture:** ~1.05T total / ~52B active (~49B non-embedding) natively multimodal Mixture-of-Experts (128 routed experts, 4 active per token + 1 shared expert) with sparse MLA, cross-layer KV sharing, a Pixtral vision encoder, and an embedded DSpark speculative draft head.
- **Native context & precision:** 1,048,576 tokens (1M); native FP8 weights (1,061 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:mistral-large-4-1t-a52b -->
| Field | Configured value |
| --- | --- |
| Catalog key | `mistral-large-4-1t-a52b` ([`Mistral-Large-4-1T-A52B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml)) |
| Weights | [`mistralai/Mistral-Large-4-1T-A52B`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) @ [`6c0166e17ab8`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/tree/6c0166e17ab8a3d504ff1553804abec9fb0993dc) |
| Tokenizer | [`mistralai/Mistral-Large-4-1T-A52B`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) @ [`6c0166e17ab8`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/tree/6c0166e17ab8a3d504ff1553804abec9fb0993dc) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4/PP2; mem `768g`; disk `1400g` |
| vLLM runtime | `upstream` `0.34.0` |
| Max model length | 262,144 tokens |
| Weight loading | `stage_local` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `mistral` |
| Tool-call parser | `mistral` |
| Pipeline layer partition | `[35, 37]` |
| Multimodal limits | `{"image":0}` |
| Extra vLLM args | `--enable-prefix-caching` `--tokenizer-mode` `hf` `--config-format` `mistral` `--load-format` `mistral` |
| Thinking-off override | `reasoning_effort=low` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:mistral-large-4-1t-a52b -->

## Serving Rationale

Mistral Large 4 serves text-only on upstream vLLM `0.34.0` because Marin's vLLM fork does not register its architecture. It runs TP4 across two 4x GB200 pipeline stages (PP2) at `max_model_len: 262144` with `pipeline_layer_partition: [35, 37]` per the vLLM recipe, because layers share KV caches across the default even split. Weights use Mistral's consolidated format, which vLLM loads only from local disk (`stage_local`), so each stage provisions `1400g` disk. Requests pass `chat_template_kwargs`, which vLLM's `mistral` tokenizer mode rejects, so Marin serves the checkpoint's Hugging Face tokenizer and chat template instead and omits DSpark speculative decoding.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: high` (template default).
- **Thinking-off:** `reasoning_effort: low` via `thinking_off_template_kwargs` (lowest available setting; accepted values are `low`, `medium`, `high`).

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=low` ([`Mistral-Large-4-1T-A52B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml)) and must be labeled accordingly, not as non-thinking ([Policy Governance](../governance.md)).
- **HF tokenizer mode instead of `mistral` tokenizer mode:** Uses the repository's HF tokenizer and chat template rather than `--tokenizer-mode mistral` because vLLM's Mistral tokenizer rejects `chat_template_kwargs` ([`Mistral-Large-4-1T-A52B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml)).
- **Served below native context:** Served at 262,144 tokens rather than its 1M native context window ([`Mistral-Large-4-1T-A52B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml)).
