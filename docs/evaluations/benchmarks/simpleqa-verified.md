---
benchmarks:
- simpleqa-verified
code_anchors:
- target: experiments/evaluation/benchmarks/simpleqa.py
  sha256: 5872b8b5189ab5b70791601a75e273702ba56d31b03e57f032cdf3d300bc2d92
---
# SimpleQA Verified

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

Google DeepMind's SimpleQA Verified ([arXiv:2509.07968](https://arxiv.org/abs/2509.07968)) evaluates parametric factual recall on 1,000 cleaned questions from [`google/simpleqa-verified`](https://huggingface.co/datasets/google/simpleqa-verified) (including the publisher's 2026-03-09 Lilongwe latitude/longitude fix).

## Scoring & Protocol

The judge classifies each final answer as correct, incorrect or not attempted. Marin’s primary metric is `accuracy`, the fraction correct across all questions. The leaderboard uses `f1`, which also accounts for precision among attempted answers. Marin computes `f1` in the [aggregate classification summary](https://github.com/marin-community/marin/blob/main/lib/evalrecords/src/evalrecords/rollout_results.py) from the per-item metrics listed below.

## Known Limitations

- The upstream leaderboard judges with `gpt-4.1-2025-04-14`; Marin uses the policy's configured judge and keeps a 16,384-token reply cap with `enable_thinking=False` so models that only support `low` or `minimal` effort still have room to finish ([`simpleqa.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/simpleqa.py)).

## Implementation

<!-- BEGIN GENERATED: benchmark:simpleqa-verified -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `simpleqa-verified` | Hugging Face dataset | [`google/simpleqa-verified`](https://huggingface.co/datasets/google/simpleqa-verified) @ [`0dc97e0d28d8`](https://huggingface.co/datasets/google/simpleqa-verified/tree/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc) (`simpleqa_verified.csv`) | `open` | `2026.11.13` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `simpleqa-verified` | `evalchemy` | `chat_generation` | - | 1 | cap=16,384, think=off | serving window | yes | **`accuracy`**, `incorrect`, `not_attempted`, `judge_failed` (`classification`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`simpleqa`) | [`simpleqa.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/simpleqa.py) |
| Converter | [`simpleqa.py#L67-L68`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/simpleqa.py#L67-L68) |
| Item builder | [`simpleqa.py#L87-L91`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/simpleqa.py#L87-L91) |
<!-- END GENERATED: benchmark:simpleqa-verified -->
