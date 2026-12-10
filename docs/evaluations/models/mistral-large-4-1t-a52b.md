---
code_anchors:
- target: experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml
  sha256: f351bc46960a3805652f47b12ea77bd5079e73a0abef5d3974eebb409c79e01c
---
# Mistral Large 4 (1T-A52B)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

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
| Agent kwargs | `thinking_format=chat-template` |
<!-- END GENERATED: model:mistral-large-4-1t-a52b -->

## Serving Rationale

Mistral Large 4 1T-A52B is a multimodal MoE in its native FP8 release (1,061 GB, 1M native context), served text-only on upstream vLLM `0.34.0` because Marin's vLLM fork does not register its architecture. It runs TP4 across two 4x GB200 pipeline stages (PP2) at `max_model_len: 262144` with `pipeline_layer_partition: [35, 37]` (per the vLLM recipe, because layers share KV caches across the default even split). Weights use Mistral's consolidated format, which vLLM loads only from local disk (`stage_local`), so each stage provisions `1400g` disk.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: high` (template default).
- **Thinking-off:** `reasoning_effort: low` (lowest available setting via `thinking_off_template_kwargs`).
- **HF tokenizer mode:** Served with `--tokenizer-mode hf` because vLLM's `mistral` tokenizer mode rejects request-level `chat_template_kwargs`.

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=low` ([`Mistral-Large-4-1T-A52B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/mistralai/Mistral-Large-4-1T-A52B.yaml)) and must be labeled accordingly ([Policy Governance](../governance.md)).
