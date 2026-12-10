---
code_anchors:
- target: experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml
  sha256: 81d9f0bf3b05e164e17a6996aa4e3223ece83cd85b57320d9e7d4a5c44aaac41
---
# Marin Snowball v0.1

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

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
| Agent kwargs | `thinking_format=chat-template` |
<!-- END GENERATED: model:marin-snowball-67b-a2b-v0.1 -->

## Serving Rationale

Marin Snowball v0.1 is a 67B-A2B Grug MoE (256 experts, 134 GB bf16, 262k native context) with its own tokenizer and chat template. It serves data- and expert-parallel with `tensor_parallel_size: 1` on 4x H100s (`max_model_len: 131072`), streaming shards across ranks. GPU serving is required because the TPU stack lacks the `grug` reasoning parser that splits `<|start_think|>...<|end_think|>` from the answer.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `/think` (template default).
- **Thinking-off:** `enable_thinking=false` maps to `/nothink`.

## Known Caveats

- Snowball frequently ignores `/nothink` and continues reasoning on thinking-off benchmarks ([`Marin-Snowball-67B-A2B-v0.1.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml)); report thinking-off rows with mean output tokens ([Policy Governance](../governance.md)).
