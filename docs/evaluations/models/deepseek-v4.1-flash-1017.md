---
code_anchors:
- target: experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml
  sha256: c830211a7ed2627fdff9dafb38506b4277e3ddf4b8bbb35793f5e0ae5a267d3d
---
# DeepSeek V4.1 Flash (1017)

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! note "Unreleased draft (`main`)"
    These pages describe the `main` branch prior to the next policy release. At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`.
<!-- END GENERATED: docs:policy-banner -->

## Serving Configuration

<!-- BEGIN GENERATED: model:deepseek-v4.1-flash-1017 -->
| Field | Configured value |
| --- | --- |
| Catalog key | `deepseek-v4.1-flash-1017` ([`DeepSeek-V4.1-Flash-1017.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml)) |
| Weights | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ [`08c8657f0229`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) |
| Tokenizer | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) @ [`08c8657f0229`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) |
| Prompt format | `chat` |
| Hardware & parallelism | 8x H100; TP8; mem `1600g`; disk `700g` |
| vLLM runtime | Marin vLLM fork (default) |
| Max model length | 262,144 tokens |
| Weight loading | `stage_local` |
| Request timeout | 7,200 s (2 h) |
| Reasoning parser | `deepseek_v41` |
| Tool-call parser | `deepseek_v41` |
| Max batched tokens | 4,096 |
| Multimodal limits | `{"image":0,"video":0}` |
| Extra vLLM args | `--enable-prefix-caching` `--tokenizer-mode` `deepseek_v41` `--engram-config` `{"cpu_offload":true}` `--default-chat-template-kwargs` `{"reasoning_effort":"max"}` |
| Agent kwargs | `thinking_format=chat-template`, `extra_body={"chat_template_kwargs":{"enable_thinking":true}}` |
<!-- END GENERATED: model:deepseek-v4.1-flash-1017 -->

## Serving Rationale

DeepSeek V4.1 Flash (1017) is a multimodal MoE with FP8 weights (510 GB) and engram n-gram memory, served text-only on 8x H100 at TP8 and `max_model_len: 262144` per the vLLM recipe, offloading engram tables to host memory (`--engram-config '{"cpu_offload":true}'`) and bounding `max_num_batched_tokens: 4096`. Weights are staged to local disk (`stage_local`, `700g` disk, `1600g` host memory) because its 98.3 GB engram tensor exhausts host buffers under object-store streaming and exceeds a single 80 GB GPU during distributed loading. `--tokenizer-mode deepseek_v41` renders DeepSeek's reference prompt encoding.

## Reasoning & Sampling

- **Thinking-on / agent / Pi:** `reasoning_effort: max` (effort 100), set via `--default-chat-template-kwargs '{"reasoning_effort":"max"}'` to match the setting DeepSeek reports on its benchmarks (the chat template itself defaults to `high` / effort 75). Passing it as a server default ensures agent harnesses inherit it too.
- **Thinking-off:** `enable_thinking=false` (request-level template arguments override the server default).

## Known Caveats

- Overrides the template default `reasoning_effort` from `high` to `max` via `--default-chat-template-kwargs` ([`DeepSeek-V4.1-Flash-1017.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/serve/models/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml), [PR #12366](https://github.com/marin-community/marin/pull/12366)) to match DeepSeek's reported evaluation settings.
