---
benchmarks:
- livecodebench
code_anchors:
- target: experiments/evaluation/benchmarks/livecodebench.py
  sha256: 92726d8f89ef296420a5f8cd5a958447bd14005401f0430b82b1aba78dc1ea57
---
# LiveCodeBench

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

LiveCodeBench (`release_v6`) evaluates competitive code generation using the official OpenAI-chat prompt template from `lcb_runner/prompts/code_generation.py` with thinking enabled.

## Scoring & Protocol

The grader executes each solution against public and private tests together. With one generation per problem, `accuracy` is the fraction passing all tests (pass@1). Compare results on the same `release_v6` problem set and date range. The policy uses the full release, including problems outside recent contest windows.

## Known Limitations

- Total grading time per reply is capped at 480 s (with a 6 s per-test timeout) so the scorer's deadline fires before Marin's 600 s outer grading timeout; replies whose tests collectively exceed 480 s on problems with more than 67 tests fail rather than running longer as in the official harness ([`livecodebench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/livecodebench.py)).
- Single-trial (`trials=1`) evaluation with model-default sampling; no fixed request seed is imposed ([`livecodebench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/livecodebench.py)).

## Implementation

<!-- BEGIN GENERATED: benchmark:livecodebench -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `livecodebench` | Hugging Face dataset | [`livecodebench/code_generation_lite`](https://huggingface.co/datasets/livecodebench/code_generation_lite) @ [`0fe84c3912ea`](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505) (`test.jsonl`, `test2.jsonl`, `test3.jsonl` (+3 more)) | `open` | `1-36ba35f2b0e60d02` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `livecodebench` | `official` | `chat_generation` | - | 1 | think=on | serving window | no | **`accuracy`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`livecodebench`) | [`livecodebench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/livecodebench.py) |
| Converter | [`livecodebench.py#L136-L167`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/livecodebench.py#L136-L167) |
| Item builder | [`livecodebench.py#L170-L174`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/livecodebench.py#L170-L174) |
<!-- END GENERATED: benchmark:livecodebench -->
