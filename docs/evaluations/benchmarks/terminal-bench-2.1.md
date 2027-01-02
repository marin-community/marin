---
benchmarks:
- terminal-bench-2.1
code_anchors:
- target: experiments/evaluation/benchmarks/agentic.py
  sha256: 8ce6e077643ef72814eda3f35f262ad0eff04af9f3b754f6ad1dfbe3aa6d33fe
---
# Terminal-Bench 2.1

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

Terminal-Bench 2.1 evaluates end-to-end command-line engineering, debugging, and systems tasks from Harbor Hub (`terminal-bench/terminal-bench-2-1`, ref 6), run with `terminus-2` over 3 trials per task under the `full-context` protocol.

## Scoring & Protocol

The [Terminal-Bench 2.1 leaderboard instructions](https://github.com/harbor-framework/terminal-bench-2-1#submitting-to-the-leaderboard) specify at least five trials per task. Marin schedules three trials per task and averages the verifier’s `reward` across scored trials. This measures the performance of the model with Marin’s [Terminus 2 implementation](../runtime.md). Compare runs with matching agent, trial count and time limits.

The `full-context` protocol keeps each package’s agent and verifier time limits. The eight-hour limit applies to the whole attempt. It accommodates tasks such as `build-pov-ray`, which allows 12,000 seconds each for solving and verification.

## Known Limitations

- The `full-context` protocol sets `max_input_tokens` to each model's served context window (131K or 262K) with a 32,768-token per-turn reply cap, differing from the older fixed-65K campaign protocol ([`agentic.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/agentic.py)).

## Implementation

<!-- BEGIN GENERATED: benchmark:terminal-bench-2.1 -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `terminal-bench-2.1` | Harbor Hub | [`terminal-bench/terminal-bench-2-1`](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1) (`sha256:7d7bdc1cbeda`) | `open` | `2026.11.17.2` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `terminal-bench-2.1` | `terminus-2` | `terminus-2`, max_input=65,536, backstop=28,800 s (8 h) | - | 1 | cap=16,384 | serving window | no | **`reward`** (`mean`) |
| `terminal-bench-2.1` | `campaign-2026-09-25` | `terminus-2`, max_input=65,536, backstop=28,800 s (8 h) | - | 3 | cap=16,384 | serving window | no | **`reward`** (`mean`) |
| `terminal-bench-2.1` | `package-timeouts` | `terminus-2`, max_input=65,536, backstop=28,800 s (8 h) | - | 3 | cap=16,384 | serving window | no | **`reward`** (`mean`) |
| `terminal-bench-2.1` | `full-context` | `terminus-2`, backstop=28,800 s (8 h) | - | 3 | cap=32,768 | serving window | no | **`reward`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`agentic`) | [`agentic.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/agentic.py) |
| Converter | [`harbor.py#L157-L188`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L157-L188) |
| Item builder | [`harbor.py#L191-L194`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L191-L194) |
| Harbor grading rule | [`harbor.py#L152-L154`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L152-L154) |
<!-- END GENERATED: benchmark:terminal-bench-2.1 -->
