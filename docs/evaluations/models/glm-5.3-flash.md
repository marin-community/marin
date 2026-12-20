---
code_anchors:
- target: experiments/evaluation/serve/models/zai-org/GLM-5.3-Flash.yaml
  sha256: 72210006ad99aa5642d609f5a9f5b45bd455d9fc513e2f824f8711bdea0076a9
---
# GLM-5.3-Flash

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Zhipu AI (`Z.ai`); MIT ([model card](https://huggingface.co/zai-org/GLM-5.3-Flash)).
- **Architecture:** ~320B total / 18B active natively multimodal Mixture-of-Experts combining KDA linear attention and NoPE sparse MLA, with a built-in Multi-Token Prediction (MTP) head.
- **Native context & precision:** 1,048,576 tokens (1M); native FP8 weights (328 GB).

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
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:glm-5.3-flash -->

## Serving Rationale

GLM-5.3-Flash serves text-only on 4x GB200 at TP4 and `max_model_len: 262144` using upstream vLLM `0.34.0` with `--tokenizer-mode glm5_next` and an FP8 KV cache per the vLLM recipe. Upstream vLLM is required because Marin's vLLM fork lacks the `glm5_next` tokenizer mode, without which the model misreads prompts. Optional MTP speculative decoding (`num_speculative_tokens: 5`) from the upstream serving recipe is omitted.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: max` (template default). The model card's benchmark baseline uses `temperature=1.0`, `top_p=0.95`, and `reasoning_effort=max`.
- **Thinking-off:** `reasoning_effort: low` via `thinking_off_template_kwargs` (lowest available setting; accepted values are `low`, `high`, `max`).

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=low` ([`GLM-5.3-Flash.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/zai-org/GLM-5.3-Flash.yaml)) and must be labeled accordingly, not as non-thinking ([Policy Governance](../governance.md)).
- **Served below native context:** Served at 262,144 tokens rather than its 1M native context window ([`GLM-5.3-Flash.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/zai-org/GLM-5.3-Flash.yaml)).
- **Self-judged benchmarks:** Where a policy uses `zai-org/GLM-5.3-Flash` as an external judge (as documented for PHYSICS-Verified in [`physics_verified.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/physics_verified.py)), GLM-5.3-Flash grades its own responses.
