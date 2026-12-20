---
benchmarks:
- arc-agi-2
code_anchors:
- target: experiments/evaluation/benchmarks/arc_agi.py
  sha256: 85d71a61cc9de9850605176e7ab7a04a1ab27d5ab757ea455df2579a8427cc08
---
# ARC-AGI-2

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

ARC-AGI-2 evaluates abstract visual-grid reasoning on the 120 tasks (167 test inputs) in `data/evaluation` of [`arcprize/ARC-AGI-2`](https://github.com/arcprize/ARC-AGI-2) (Apache 2.0). Prompting and grid extraction follow ARC Prize's [`arc-agi-benchmarking`](https://github.com/arcprize/arc-agi-benchmarking) runner (MIT) using each model's default sampling parameters.

## Scoring & Protocol

Each test input is weighted by `1 / num_test_inputs` for its parent task, and `accuracy` takes the best of two sampled attempts (`pass@2`), matching ARC Prize's headline metric.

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

## Known Limitations

- Uses the public evaluation split rather than the hidden semi-private/private ARC Prize splits ([`arc_agi.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/arc_agi.py)).
