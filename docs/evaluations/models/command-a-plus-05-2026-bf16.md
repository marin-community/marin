---
code_anchors:
- target: experiments/evaluation/serve/models/CohereLabs/command-a-plus-05-2026-bf16.yaml
  sha256: 9b6d90046080f65bdc7a6051ceb1ffde11b198f5000a4f325d91f8a7ff2ece5e
- target: experiments/evaluation/serve/vllm_plugins/cohere_command4_unique_ids.py
  sha256: 934e60d670da90ffcbe59044de905145f8e34e4a180bf956ac6a071550609710
---
# Command A+ (05-2026)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:command-a-plus-05-2026-bf16 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `command-a-plus-05-2026-bf16` ([`command-a-plus-05-2026-bf16.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/CohereLabs/command-a-plus-05-2026-bf16.yaml)) |
| Weights | [`CohereLabs/command-a-plus-05-2026-bf16`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) @ [`5fb6fde5fd12`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/tree/5fb6fde5fd12ff89356aae552e11883bc49f069b) |
| Tokenizer | [`CohereLabs/command-a-plus-05-2026-bf16`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) @ [`5fb6fde5fd12`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/tree/5fb6fde5fd12ff89356aae552e11883bc49f069b) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4 |
| vLLM runtime | Marin vLLM fork (default) |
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

Command A+ (05-2026) is a multimodal model (438 GB bf16, 128k input context) served text-only on 4x GB200 at TP4 and `max_model_len: 131072`, matching the model card's 4x B200 TP4 recipe. vLLM's Command 4 parsers require the pinned `cohere-melody==0.15.3` plugin package.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** reasoning on (template default).
- **Thinking-off:** `reasoning_effort: none` via `thinking_off_template_kwargs` (the only setting that disables reasoning in the template).

## Known Caveats

- **Unique tool-call ID plugin:** The model numbers tool calls from `0` in every turn; Marin serves [`cohere_command4_unique_ids.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/vllm_plugins/cohere_command4_unique_ids.py) to mint unique IDs across multi-turn agent episodes.
