---
code_anchors:
- target: experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml
  sha256: 3748540fa71141bb9f4cbd0d9373f938885796053af55aa6060f9a707d430279
---
# K2 Horizon 375B-A23B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:k2-horizon-375b-a23b -->
| Field | Configured value |
| --- | --- |
| Catalog key | `k2-horizon-375b-a23b` ([`K2-Horizon-375B-A23B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml)) |
| Weights | [`IFM/K2-Horizon-375B-A23B`](https://huggingface.co/IFM/K2-Horizon-375B-A23B) @ [`7a17b47a74b9`](https://huggingface.co/IFM/K2-Horizon-375B-A23B/tree/7a17b47a74b9371e71ed64b4080192e01caa6174) |
| Tokenizer | [`IFM/K2-Horizon-375B-A23B`](https://huggingface.co/IFM/K2-Horizon-375B-A23B) @ [`7a17b47a74b9`](https://huggingface.co/IFM/K2-Horizon-375B-A23B/tree/7a17b47a74b9371e71ed64b4080192e01caa6174) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x GB200; TP4/PP2; mem `768g` |
| vLLM runtime | `upstream` `0.34.0` |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `k2_horizon` |
| Tool-call parser | `k2_horizon` |
| Custom chat template | Yes (inline Jinja override in catalog YAML) |
| Extra vLLM args | `--enable-prefix-caching` `--enable-expert-parallel` `--trust-remote-code` `--chat-template-content-format` `string` |
| Thinking-off override | `reasoning_effort=low` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:k2-horizon-375b-a23b -->

## Serving Rationale

K2 Horizon 375B-A23B is a text MoE (758 GB bf16, 512k native context). Because the bf16 weights exceed a single 4x GB200 node, it serves expert-parallel TP4 across two pipeline stages (PP2) at `max_model_len: 262144` with host memory set to `768g` per stage. Upstream vLLM `0.34.0` is used because Marin's vLLM fork cannot pickle K2's remote-code config across pipeline stages ([#12215](https://github.com/marin-community/marin/issues/12215)).

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: high` (template default and IFM's reported setting).
- **Thinking-off:** `reasoning_effort: low` (lowest available setting via `thinking_off_template_kwargs`).
- **Interleaved thinking:** `interleaved_thinking: true` is set for Terminus because resending content-only turns causes K2 to stop reasoning as its history fills with empty think blocks.

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=low` ([`K2-Horizon-375B-A23B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml)) and must be labeled accordingly ([Policy Governance](../governance.md)).
- **Patched chat template:** Uses an inline copy of the pinned `chat_template.jinja` in [`K2-Horizon-375B-A23B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml) that renders an empty `<ifm|think>\n</ifm|think>` block when an assistant history turn omits a thinking field (where the upstream template raises, [PR #12366](https://github.com/marin-community/marin/pull/12366)).
