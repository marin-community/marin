---
code_anchors:
- target: experiments/evaluation/serve/models/zai-org/GLM-5.3-Flash.yaml
  sha256: 8a802a18015ef40be50666d389aae2986cf6170d23994726d6b3e06d2b07c813
---
# GLM-5.3-Flash

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:glm-5.3-flash -->
| Field | Configured value |
| --- | --- |
| Catalog key | `glm-5.3-flash` ([`GLM-5.3-Flash.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/zai-org/GLM-5.3-Flash.yaml)) |
| Weights | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) @ [`46a050bec130`](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) |
| Tokenizer | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) @ [`46a050bec130`](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4 |
| vLLM runtime | `upstream` `0.34.0` |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `glm47` |
| Tool-call parser | `glm47` |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--tokenizer-mode` `glm5_next` `--kv-cache-dtype` `fp8` |
| Thinking-off override | `reasoning_effort=low` |
| Agent kwargs | `thinking_format=chat-template` |
<!-- END GENERATED: model:glm-5.3-flash -->

## Serving Rationale

GLM-5.3-Flash is a 320B-A18B multimodal MoE with native FP8 weights (328 GB, 1M native context), served text-only on 4x GB200 at TP4 and `max_model_len: 262144` using upstream vLLM `0.34.0` with `--tokenizer-mode glm5_next` and an FP8 KV cache per the vLLM recipe. Upstream vLLM is required because Marin's fork lacks the `glm5_next` tokenizer mode, without which the model misreads prompts.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: max` (template default).
- **Thinking-off:** `reasoning_effort: low` (lowest available setting via `thinking_off_template_kwargs`).

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=low` ([`GLM-5.3-Flash.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/zai-org/GLM-5.3-Flash.yaml)) and must be labeled accordingly ([Policy Governance](../governance.md)).
