---
benchmarks:
- arc-agi-2
code_anchors:
- target: experiments/evaluation/benchmarks/arc_agi.py
  sha256: 85d71a61cc9de9850605176e7ab7a04a1ab27d5ab757ea455df2579a8427cc08
---
# ARC-AGI-2

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

ARC-AGI-2 evaluates abstract visual-grid reasoning on the 120 tasks (167 test inputs) in `data/evaluation` of [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) (Apache 2.0). The prompt follows ARC Prize's [`arc-agi-benchmarking`](https://github.com/arcprize/arc-agi-benchmarking) runner (MIT) using each model's default sampling parameters.

## Scoring & Protocol

Marin takes the better of two guesses per test input. Either guess earns full credit for an exact grid match. The [aggregator](https://github.com/marin-community/marin/blob/main/lib/evalrecords/src/evalrecords/rollout_results.py) drops the input if either trial lacks a score, even when the other guess is correct. Each input carries the reciprocal of its task’s input count, so tasks have equal weight when coverage is complete.

## Known Limitations

- Marin scores the public evaluation split. ARC Prize leaderboard scores use held-out tasks ([`arc_agi.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/arc_agi.py)).
- Marin uses ARC Prize’s deterministic [grid parser](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/scorers/arc_agi.py) and skips the runner’s fallback LLM extraction. A guess scores zero if the parser cannot recover a grid.

## Implementation

<!-- BEGIN GENERATED: benchmark:arc-agi-2 -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `arc-agi-2` | Pinned URL | [arc-agi-2.tar.gz](https://codeload.github.com/arcprize/ARC-AGI-2/tar.gz/f3283f727488ad98fe575ea6a5ac981e4a188e49) (sha256 `179681bc01d5`) | `open` | `2026.11.19-source-script-v1-460e1e01aa9b059c` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arc-agi-2` | `chat` | `chat_generation` | - | 2 | model defaults | serving window | no | **`accuracy`** (best-of-trials) (`weighted_mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`arc_agi`) | [`arc_agi.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/arc_agi.py) |
| Converter | [`arc_agi.py#L82-L97`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/arc_agi.py#L82-L97) |
| Item builder | [`arc_agi.py#L100-L101`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/arc_agi.py#L100-L101) |
<!-- END GENERATED: benchmark:arc-agi-2 -->
