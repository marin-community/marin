---
code_anchors:
- target: experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml
  sha256: 3e500b014be5191855d4f379ec737e4b41507d04fc9093dec9e540498a5ffd02
- target: experiments/evaluation/serve/vllm_plugins/k2_horizon_any_think_end.py
  sha256: 03de990d2a9485dc87b2fcbc0aad487b21cb5cc3136ac5c53638cb6f53633b12
---
# K2 Horizon 375B-A23B

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

- **Developer & license:** Institute of Foundation Models (IFM / MBZUAI); Apache 2.0 ([model card](https://huggingface.co/IFM/K2-Horizon-375B-A23B)).
- **Architecture:** ~375B total / ~23B active sparse Mixture-of-Experts text model built for multi-step reasoning, coding, and agentic tool use (`<ifm|think>...</ifm|think>` reasoning tags).
- **Native context & precision:** 524,288 tokens (512K); full bf16 weights (758 GB).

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
| Reasoning parser | `k2_horizon_any_think_end` |
| Tool-call parser | `k2_horizon` |
| Custom chat template | Yes (inline Jinja override in catalog YAML) |
| Extra vLLM args | `--enable-prefix-caching` `--enable-expert-parallel` `--trust-remote-code` `--chat-template-content-format` `string` `--reasoning-parser-plugin` `experiments/evaluation/serve/vllm_plugins/k2_horizon_any_think_end.py` |
| Thinking-off override | `reasoning_effort=low` |
| Agent kwargs | `thinking_format=chat-template`, `interleaved_thinking=True` |
<!-- END GENERATED: model:k2-horizon-375b-a23b -->

## Serving Rationale

Because the 758 GB bf16 weights exceed a single 4x GB200 node, K2 Horizon serves expert-parallel TP4 across two pipeline stages (PP2) at `max_model_len: 262144` with host memory set to `768g` per stage (each stage loads half the weights). Upstream vLLM `0.34.0` is used because Marin's vLLM fork cannot pickle K2's remote-code config across pipeline stages ([#12215](https://github.com/marin-community/marin/issues/12215)).

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: high` (template default and IFM's reported benchmark setting; standard exploration sampling uses `temperature=1.0`, `top_p=0.95`).
- **Thinking-off:** `reasoning_effort: low` via `thinking_off_template_kwargs` (lowest available setting; accepted values are `low`, `medium`, `high`).
- **Interleaved thinking:** `interleaved_thinking: true` is enabled for Terminus because resending content-only turns causes K2 to stop reasoning as its history fills with empty think blocks.

## Known Caveats

- **Cannot disable reasoning:** Thinking-off rows run at `reasoning_effort=low` ([`K2-Horizon-375B-A23B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml)) and must be labeled accordingly, not as non-thinking ([Policy Governance](../governance.md)).
- **Patched chat template:** Uses an inline copy of the pinned `chat_template.jinja` in [`K2-Horizon-375B-A23B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml) that renders an empty `<ifm|think>\n</ifm|think>` block when an assistant history turn omits a thinking field (where the upstream template raises, [PR #12366](https://github.com/marin-community/marin/pull/12366)).
- **Workspace reasoning parser plugin:** Uses `k2_horizon_any_think_end` ([`k2_horizon_any_think_end.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/vllm_plugins/k2_horizon_any_think_end.py)) so low- and medium-effort replies that close with `</ifm|think>` split cleanly into reasoning and content instead of leaking into content ([vllm-project/vllm#62743](https://github.com/vllm-project/vllm/issues/62743)).
- **Served below native context:** Served at 262,144 tokens rather than its 512K native context window ([`K2-Horizon-375B-A23B.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/IFM/K2-Horizon-375B-A23B.yaml)).
