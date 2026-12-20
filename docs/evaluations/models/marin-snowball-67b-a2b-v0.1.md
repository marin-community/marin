---
code_anchors:
- target: experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml
  sha256: ee961b940adbd995caebb10817a981a7ad733b3fd694492946226d698a821a71
---
# Marin Snowball v0.1

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Open Athena / Marin; fully open weights, training code, and data recipes ([model card](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1)).
- **Architecture:** 67B total / 2B active Grug sparse Mixture-of-Experts (256 experts) pretrained on 10T tokens, with its own tokenizer and chat template (`<|start_think|>...<|end_think|>` reasoning delimiters).
- **Native context & precision:** 262,144 tokens (256K); bf16 weights (134 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:marin-snowball-67b-a2b-v0.1 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `marin-snowball-67b-a2b-v0.1` ([`Marin-Snowball-67B-A2B-v0.1.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml)) |
| Weights | [`open-athena/Marin-Snowball-67B-A2B-v0.1`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1) @ [`adc0078a19a4`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/tree/adc0078a19a4383bc998fcdb43867b3360baf5f3) |
| Tokenizer | [`open-athena/Marin-Snowball-67B-A2B-v0.1`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1) @ [`adc0078a19a4`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/tree/adc0078a19a4383bc998fcdb43867b3360baf5f3) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x H100; TP1/DP4; mem `256g` |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 131,072 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `grug` |
| Tool-call parser | `hermes` |
| Max batched tokens | 7,168 |
| Max sequences | 32 |
| Extra vLLM args | `--enable-expert-parallel` `--model-loader-extra-config` `{"distributed":true}` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:marin-snowball-67b-a2b-v0.1 -->

## Serving Rationale

Marin Snowball v0.1 serves data- and expert-parallel with `tensor_parallel_size: 1` (`DP4`) on 4x H100s at `max_model_len: 131072`, streaming shards distributed across ranks. GPU serving via Marin's vLLM fork is required because the TPU stack lacks the `grug` reasoning parser that splits `<|start_think|>...<|end_think|>` from the final answer; tool calls use the `hermes` parser.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `/think` (template default).
- **Thinking-off:** `enable_thinking=false` maps to `/nothink`.

## Known Caveats

- **Often ignores `/nothink`:** Snowball frequently ignores `/nothink` and continues reasoning on thinking-off benchmarks ([`Marin-Snowball-67B-A2B-v0.1.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml)); report thinking-off rows with mean output tokens ([Policy Governance](../governance.md)).
- **Served at 131K:** Served at 131,072 tokens rather than its 262K native context window ([`Marin-Snowball-67B-A2B-v0.1.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml)).
