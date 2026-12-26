---
benchmarks:
- physics-verified
code_anchors:
- target: experiments/evaluation/benchmarks/physics_verified.py
  sha256: d4f09bddb6454e1448a39526406f24711c27e4c3c1cc17ef4dc3d270def68ed9
---
# PHYSICS-Verified

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

PHYSICS-Verified ([arXiv:2503.21821](https://arxiv.org/abs/2503.21821)) evaluates PhD-qualifying-exam physics problem solving on the 602 figure-free audited problems in [`yale-nlp/physics-verified`](https://huggingface.co/datasets/yale-nlp/physics-verified) (MIT).

## Scoring & Protocol

Marin follows the authors’ Explanation/Answers/Confidence format on the text-only subset. One judge call grades all labelled answers. A problem earns `accuracy=1` only if every answer is correct. The per-problem `partial_credit` records the fraction correct and does not affect headline accuracy.

## Known Limitations

- The benchmark authors' reference judge is GLM-5.3-Flash, whereas `marin-2026-12-10` runs its shared OpenRouter `deepseek/deepseek-v4.1-flash-1017` judge across this policy's judged benchmarks ([`evaluations.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml)).

## Implementation

<!-- BEGIN GENERATED: benchmark:physics-verified -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `physics-verified` | Hugging Face dataset | [`yale-nlp/physics-verified`](https://huggingface.co/datasets/yale-nlp/physics-verified) @ [`724170025e35`](https://huggingface.co/datasets/yale-nlp/physics-verified/tree/724170025e3541c9b877285b2d577a1257796f0b) (`data/test.jsonl`) | `open` | `2026.11.20` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `physics-verified` | `evalchemy` | `chat_generation` | - | 1 | think=on | serving window | yes | **`accuracy`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`physics_verified`) | [`physics_verified.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/physics_verified.py) |
| Converter | [`physics_verified.py#L59-L69`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/physics_verified.py#L59-L69) |
| Item builder | [`physics_verified.py#L72-L76`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/physics_verified.py#L72-L76) |
<!-- END GENERATED: benchmark:physics-verified -->
