---
code_anchors:
- target: experiments/evaluation/serve/models/meta-models/Muse-Glimmer-30B.yaml
  sha256: 862a20d5270096d29c4a293a1d52ee6d6fb80218a3f4129d9999bafa4ab33cc3
---
# Muse Glimmer 30B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Meta (Meta Superintelligence Labs); Apache 2.0 ([model card](https://huggingface.co/meta-models/Muse-Glimmer-30B)).
- **Architecture:** ~30B dense multimodal reasoning model (`MuseGlimmerForConditionalGeneration`, distilled from Muse Spark): 52-layer text decoder with 4:1 local/global attention (2,048 sliding window, 32Q / 2KV GQA) paired with a ~1.8B ViT-G/14 perception encoder and ATEM XML tool calling.
- **Native context & precision:** 131,072 tokens (128K); bf16 weights (60 GB).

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
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:muse-glimmer-30b -->

## Serving Rationale

Muse Glimmer 30B serves text-only on 2x H100 at TP2 and its full native `max_model_len: 131072` using Marin's vLLM fork with the `muse_glimmer` reasoning and tool-call parsers.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_strength: high` (template default; accepted values are `low`, `medium`, `high`, `xhigh`). Meta's deployment recipe recommends stochastic sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`) and warns that greedy decoding (`temperature=0`) can cause loops or degraded reasoning.
- **Thinking-off:** `reasoning_strength: low` via `thinking_off_template_kwargs` (lowest available setting).

## Known Caveats

- **Cannot disable reasoning:** The chat template maps thinking-off benchmarks to `reasoning_strength=low` ([`Muse-Glimmer-30B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/meta-models/Muse-Glimmer-30B.yaml)); label thinking-off rows as `reasoning_strength=low`, not non-thinking ([Policy Governance](../governance.md)).
- **Sensitivity to greedy decoding:** Upstream documentation warns against `temperature=0` ([model card](https://huggingface.co/meta-models/Muse-Glimmer-30B)); benchmarks whose protocol fixes greedy decoding (such as SuperGPQA) may understate performance relative to stochastic sampling.
- **Native 128K window:** Native context is 131,072 tokens ([`Muse-Glimmer-30B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/meta-models/Muse-Glimmer-30B.yaml)), below the 262,144-token window used by longer-context baselines ([Runtime & Error Semantics](../runtime.md)).
