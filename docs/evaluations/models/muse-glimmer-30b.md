---
code_anchors:
- target: experiments/evaluation/serve/models/meta-models/Muse-Glimmer-30B.yaml
  sha256: de0ed38210165579056bf661c469b074519cd56eb612202de2c704eeaf592431
---
# Muse Glimmer 30B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:muse-glimmer-30b -->
| Field | Configured value |
| --- | --- |
| Catalog key | `muse-glimmer-30b` ([`Muse-Glimmer-30B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/meta-models/Muse-Glimmer-30B.yaml)) |
| Weights | [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) @ [`cec94fcfd651`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/cec94fcfd6512f2cfe708138c32533b346ea4f69) |
| Tokenizer | [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) @ [`cec94fcfd651`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/cec94fcfd6512f2cfe708138c32533b346ea4f69) |
| Prompt format | `chat` |
| Hardware & parallelism | 2x H100; TP2 |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 131,072 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `muse_glimmer` |
| Tool-call parser | `muse_glimmer` |
| Extra vLLM args | `--enable-prefix-caching` |
| Thinking-off override | `reasoning_strength=low` |
| Agent kwargs | `thinking_format=chat-template` |
<!-- END GENERATED: model:muse-glimmer-30b -->

## Serving Rationale

Muse Glimmer 30B is a dense multimodal model with a perception encoder (60 GB bf16, 131,072 native context). It serves on 2x H100 (`max_model_len: 131072`) using Marin's vLLM fork with the `muse_glimmer` reasoning and tool-call parsers.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_strength: high` (template default).
- **Thinking-off:** `reasoning_strength: low` (lowest available setting via `thinking_off_template_kwargs`).

## Known Caveats

- The chat template cannot disable reasoning and maps thinking-off benchmarks to `reasoning_strength=low` ([`Muse-Glimmer-30B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/meta-models/Muse-Glimmer-30B.yaml)); label thinking-off rows as `reasoning_strength=low`, not non-thinking ([Policy Governance](../governance.md)).
