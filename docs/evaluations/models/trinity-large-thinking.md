---
code_anchors:
- target: experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml
  sha256: 17d241caa2c6766d73d00756b85653e3a16e6cb376ca9c1aeba300d1e6ffb31f
---
# Trinity Large Thinking

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Arcee AI; Apache 2.0 ([model card](https://huggingface.co/arcee-ai/Trinity-Large-Thinking)).
- **Architecture:** ~399B total / ~13B active sparse Mixture-of-Experts text model (`AfmoeForCausalLM`; 256 routed + 1 shared expert, 4 active per token, 60 hybrid sliding-window / global attention layers) emitting `<think>...</think>` reasoning blocks.
- **Native context & precision:** 524,288 tokens (512K); full bf16 weights (797 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:trinity-large-thinking -->
| Field | Configured value |
| --- | --- |
| Catalog key | `trinity-large-thinking` ([`Trinity-Large-Thinking.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml)) |
| Weights | [`arcee-ai/Trinity-Large-Thinking`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking) @ [`6d0ca02131d1`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking/tree/6d0ca02131d134c9a94d8964ed57b6d088e9e655) |
| Tokenizer | [`arcee-ai/Trinity-Large-Thinking`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking) @ [`6d0ca02131d1`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking/tree/6d0ca02131d134c9a94d8964ed57b6d088e9e655) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4/PP2; mem `768g` |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `deepseek_r1` |
| Tool-call parser | `qwen3_coder` |
| Extra vLLM args | `--enable-prefix-caching` `--enable-expert-parallel` `--override-generation-config` `{"temperature":0.6,"top_p":0.95,"top_k":50}` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:trinity-large-thinking -->

## Serving Rationale

Because the 797 GB bf16 weights exceed one 4x GB200 node, Trinity Large Thinking serves expert-parallel TP4 across two pipeline stages (PP2) at `max_model_len: 262144` with `memory: 768g` per stage (each stage loads half the weights). Parsers (`deepseek_r1` reasoning, `qwen3_coder` tool calls) follow the model card.

## Reasoning & Sampling

- **Server-side sampling override:** The model card recommends `temperature=0.45-0.6`, `top_p=0.95`, `top_k=50`, whereas the checkpoint's `generation_config.json` sets `temperature=0.8`, `top_p=0.8`. Marin passes `--override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":50}'` so protocols that leave sampling unset follow the model card.
- **Thinking-on / thinking-off:** The chat template has no thinking switch; the model always emits `<think>...</think>` reasoning blocks, including on thinking-off benchmarks.
- **Interleaved thinking:** Arcee AI's model card states that agent loops must pass prior `reasoning_content` back to preserve multi-step coherence, so `interleaved_thinking: true` is enabled for Terminus.

## Known Caveats

- **Cannot disable reasoning:** The chat template has no thinking toggle ([`Trinity-Large-Thinking.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml)); thinking-off rows still reason and must be labeled accordingly ([Policy Governance](../governance.md)).
- **Generation config override:** Marin overrides the checkpoint's `generation_config.json` (`0.8`/`0.8`) with the model card's recommended sampling (`temperature=0.6`, `top_p=0.95`, `top_k=50`, [`Trinity-Large-Thinking.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml)).
- **Served below native context:** Served at 262,144 tokens rather than its 512K native context window ([`Trinity-Large-Thinking.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml)).
