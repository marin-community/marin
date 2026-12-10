---
code_anchors:
- target: experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml
  sha256: 0d13bbd0e8406c5060a796b4791ac35625d646cd5bfa1a41c1e7a7caf581faeb
---
# Gemma 4 31B-it

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:gemma-4-31b-it -->
| Field | Configured value |
| --- | --- |
| Catalog key | `gemma-4-31b-it` ([`gemma-4-31B-it.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml)) |
| Weights | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) @ [`842da3794eaa`](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) |
| Tokenizer | [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) @ [`842da3794eaa`](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) |
| Prompt format | `chat` |
| Hardware & parallelism | 4x H100; TP4 |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stream` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `gemma4` |
| Tool-call parser | `gemma4` |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--enable-prefix-caching` `--default-chat-template-kwargs` `{"enable_thinking":true}` |
| Agent kwargs | `thinking_format=chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}` |
<!-- END GENERATED: model:gemma-4-31b-it -->

## Serving Rationale

Gemma 4 31B-it is a dense multimodal model (63 GB bf16, 262k native context), served text-only on 4x H100 at TP4 and `max_model_len: 262144`.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** thinking on. Because Gemma 4's chat template defaults to thinking off, the server sets `--default-chat-template-kwargs '{"enable_thinking":true}'` so agent harnesses and default chat evaluations run with thinking enabled.
- **Thinking-off:** `enable_thinking=false` (request-level arguments override the server default).

## Known Caveats

- Relies on a server-level default `enable_thinking: true` ([`gemma-4-31B-it.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/google/gemma-4-31B-it.yaml)) so agent harnesses run with thinking enabled despite the upstream template's thinking-off default.
