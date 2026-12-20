---
benchmarks:
- longbench-v2
code_anchors:
- target: experiments/evaluation/benchmarks/longbench.py
  sha256: d9d30399307e22646564bd5e655e2820cb3a9d7acfe53ba933074684b8cd97d7
---
# LongBench v2

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

LongBench v2 evaluates long-context multiple-choice comprehension on [`zai-org/LongBench-v2`](https://huggingface.co/datasets/zai-org/LongBench-v2) using precompiled middle-truncated prompts sized to each model's context budget.

## Scoring & Protocol

Under `marin-2026-12-10`, LongBench v2 runs the `thinking` protocol (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=42`, `max_tokens=32,768`, `enable_thinking=True`) and reports deterministic `accuracy`.

<!-- BEGIN GENERATED: benchmark:longbench-v2 -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `longbench-v2` | Hugging Face dataset | [`zai-org/LongBench-v2`](https://huggingface.co/datasets/zai-org/LongBench-v2) @ [`2b48e494f2c7`](https://huggingface.co/datasets/zai-org/LongBench-v2/tree/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9) (`data.json`) | `open` | `source-script-v1-078011f6f5ccf5d3` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `longbench-v2` | `no-thinking` | `chat_generation` | - | 1 | temp=0.0, cap=4,096, think=off | cohort=`round_robin`/`candidates` (3 groups) | no | **`accuracy`** (`mean`) |
| `longbench-v2` | `thinking` | `chat_generation` | - | 1 (seed 42) | temp=1.0, top_p=0.95, top_k=20, cap=32,768, think=on | cohort=`round_robin`/`candidates` (3 groups) | no | **`accuracy`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`longbench`) | [`longbench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/longbench.py) |
| Converter | [`longbench_v2.py#L69-L91`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/longbench_v2.py#L69-L91) |
| Item builder | [`longbench_v2.py#L94-L127`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/longbench_v2.py#L94-L127) |
<!-- END GENERATED: benchmark:longbench-v2 -->

## Known Limitations

- Middle truncation adapts to each model's served context window, so 262K-window baselines retain more source text on ultra-long documents than 131K-window models ([`longbench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/longbench.py)).
- The `thinking` sampling preset omits `presence_penalty` because `Sampling` does not express it ([`longbench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/longbench.py)).
