---
code_anchors:
- target: experiments/evaluation/serve/models/CohereLabs/command-a-plus-05-2026-bf16.yaml
  sha256: 1193d97f7ac8c5e283f95f90e0088684cf18a69a03b4396e26a8d44ec9c4c7c9
- target: experiments/evaluation/serve/vllm_plugins/cohere_command4_unique_ids.py
  sha256: b99abb402e6b929d31f7e072fdf65e035db35a5ee58cc66ff941ddd78484aca9
---
# Command A+ (05-2026 bf16)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Cohere Labs; Apache 2.0 ([model card](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16)).
- **Architecture:** 218B total / 25B active sparse Mixture-of-Experts multimodal model (`Cohere2VisionForConditionalGeneration`, text + vision, ~48 languages) using `<|START_THINKING|>` / `<|END_THINKING|>` reasoning tags.
- **Native context & precision:** 131,072 tokens (128K; up to 64K output); full bf16 weights (438 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:command-a-plus-05-2026-bf16 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `command-a-plus-05-2026-bf16` ([`command-a-plus-05-2026-bf16.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/CohereLabs/command-a-plus-05-2026-bf16.yaml)) |
| Weights | [`CohereLabs/command-a-plus-05-2026-bf16`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) @ [`5fb6fde5fd12`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/tree/5fb6fde5fd12ff89356aae552e11883bc49f069b) |
| Tokenizer | [`CohereLabs/command-a-plus-05-2026-bf16`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) @ [`5fb6fde5fd12`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/tree/5fb6fde5fd12ff89356aae552e11883bc49f069b) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4 |
| vLLM runtime | `upstream` `0.34.0` plugins: `cohere-melody==0.15.3` |
| Max model length | 131,072 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `cohere_command4` |
| Tool-call parser | `cohere_command4_unique_ids` |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--enable-prefix-caching` `--tool-parser-plugin` `experiments/evaluation/serve/vllm_plugins/cohere_command4_unique_ids.py` |
| Thinking-off override | `reasoning_effort=none` |
| Agent kwargs | `thinking_format=chat-template` |
<!-- END GENERATED: model:command-a-plus-05-2026-bf16 -->

## Serving Rationale

Command A+ serves text-only (`limit_mm_per_prompt: {"image": 0}`) in full bf16 on 4x GB200 at TP4 (`max_model_len: 131072`), matching the model card's 4x Blackwell TP4 layout. vLLM's Command 4 parsers require the `cohere-melody` package (`vllm_plugin_requirements`). Because the model resets tool-call numbering to `0` on every turn, Marin wraps `cohere_command4` with the `cohere_command4_unique_ids` plugin parser to mint unique tool-call IDs across multi-turn agent episodes.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** Reasoning enabled by default.
- **Thinking-off:** `reasoning_effort: none` via `thinking_off_template_kwargs` (the template ignores `enable_thinking=false` and disables reasoning only for `reasoning_effort=none`).

## Known Caveats

- **Unique tool-call ID plugin:** The model numbers tool calls from `0` in every turn; Marin serves [`cohere_command4_unique_ids.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/vllm_plugins/cohere_command4_unique_ids.py) to mint unique IDs across multi-turn agent episodes.
- **Native 128K window:** Native context is 131,072 tokens ([`command-a-plus-05-2026-bf16.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/CohereLabs/command-a-plus-05-2026-bf16.yaml)), below the 262,144-token window used by longer-context baselines ([Runtime & Error Semantics](../runtime.md)).
