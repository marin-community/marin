---
code_anchors:
- target: experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.2.yaml
  sha256: 01742459f0eb55282581c68874c521a46a354514b3f1f3b328b0f64c384764a2
---
# Marin Snowball v0.2

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Open Athena / Marin; OpenMDW 1.1 weights, training code, and data recipes ([model card](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2)).
- **Architecture:** 67B total / 2B active Grug sparse Mixture-of-Experts (256 experts) pretrained on 10T tokens, with its own tokenizer and chat template (`<|start_think|>...<|end_think|>` reasoning delimiters).
- **Post-training lineage:** Packed Snowball Arm A 262K SFT (long-context public-domain book replay swap, step 654) → Dr. Doom FTPO (Stage 2 step 15) → 50-step multi-domain RLVR (step 40 selected by cumulative in-run eval score).
- **Native context & precision:** 262,144 tokens (256K); bf16 weights (134 GB).

## Serving Configuration

<!-- BEGIN GENERATED: model:marin-snowball-67b-a2b-v0.2 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `marin-snowball-67b-a2b-v0.2` ([`Marin-Snowball-67B-A2B-v0.2.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.2.yaml)) |
| Weights | [`open-athena/Marin-Snowball-67B-A2B-v0.2`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2) @ [`a77a78b47c7d`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2/tree/a77a78b47c7d23932a3a042f0535d8bfc5afba19) |
| Tokenizer | [`open-athena/Marin-Snowball-67B-A2B-v0.2`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2) @ [`a77a78b47c7d`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2/tree/a77a78b47c7d23932a3a042f0535d8bfc5afba19) |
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
<!-- END GENERATED: model:marin-snowball-67b-a2b-v0.2 -->

## Serving Rationale

Marin Snowball v0.2 serves data- and expert-parallel with `tensor_parallel_size: 1` (`DP4`) on 4x H100s at `max_model_len: 131072`, streaming shards distributed across ranks. GPU serving via Marin's vLLM fork is required because the TPU stack lacks the `grug` reasoning parser that splits `<|start_think|>...<|end_think|>` from the final answer; tool calls use the `hermes` parser.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `/think` (template default).
- **Thinking-off:** `enable_thinking=false` maps to `/nothink`.

## Known Caveats

- **Often ignores `/nothink`:** Snowball frequently ignores `/nothink` and continues reasoning on thinking-off benchmarks ([`Marin-Snowball-67B-A2B-v0.2.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.2.yaml)); report thinking-off rows with mean output tokens ([Policy Governance](../governance.md)).
- **Served at 131K:** Served at 131,072 tokens rather than its 262K native context window ([`Marin-Snowball-67B-A2B-v0.2.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.2.yaml)).
