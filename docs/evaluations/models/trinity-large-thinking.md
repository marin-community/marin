---
code_anchors:
- target: experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml
  sha256: 17d241caa2c6766d73d00756b85653e3a16e6cb376ca9c1aeba300d1e6ffb31f
---
# Arcee Trinity Large Thinking

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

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

Trinity Large Thinking is a 399B text MoE (`AfmoeForCausalLM`, 797 GB bf16, 512k native context). Because the bf16 weights exceed one 4x GB200 node, it serves expert-parallel TP4 across two pipeline stages (PP2) at `max_model_len: 262144` with `memory: 768g` per stage. Parsers follow the model card.

## Reasoning & Sampling

- **Thinking-on / agent / Pi / thinking-off:** always reasons; the chat template exposes no thinking switch.
- **Card sampling override:** Samples at the model card's `temperature=0.6`, `top_p=0.95`, and `top_k=50`, set in the catalog entry in place of the checkpoint's `generation_config.json`.

## Known Caveats

- **Always reasons:** The chat template exposes no thinking switch ([`Trinity-Large-Thinking.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/arcee-ai/Trinity-Large-Thinking.yaml)), so thinking-off benchmarks run with full reasoning and must be labeled accordingly alongside mean output tokens ([Policy Governance](../governance.md)).
