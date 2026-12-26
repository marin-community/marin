---
benchmarks:
- swebench-pro-hard
code_anchors:
- target: experiments/evaluation/benchmarks/swebench_pro.py
  sha256: bbf8a2f62179d62ce61cdd6327d687ee7aa668298715326bbab616e8ba17f7f6
---
# SWE-bench Pro HARD

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

SWE-bench Pro HARD (`HARD-51`) is the 51-task hard subset of Scale AI's [`SWE-bench_Pro-os`](https://github.com/scaleapi/SWE-bench_Pro-os) v2.0.0 public release—tasks failed by at least two of five frontier model families—run with `mini-swe-agent` under the `full-context` protocol.

## Scoring & Protocol

[Scale’s V2 release](https://github.com/scaleapi/SWE-bench_Pro-os/blob/main/v2/README.md) contains 642 tasks. Marin reports mean `reward` from one attempt on each HARD-51 task. This selection concentrates failures of the models used to define it, so its score cannot estimate the full V2 resolution rate.

Scale’s [locked mini-swe-agent runner](https://github.com/scaleapi/SWE-bench_Pro-os/blob/main/v2/README.md) uses `mini_toolcall.yaml`. Marin uses its [adaptation of Harbor’s mini-swe-agent](https://github.com/marin-community/marin/blob/main/lib/rolloutengine/src/rolloutengine/agents/mini_swe/agent.py) with the `mini.yaml` prompts and retains Scale’s patch replay procedure. The agent works offline with only the starting commit. A fresh verifier applies its patch, resets test files and applies the gold test patch.

## Known Limitations

- Marin edits Scale's upstream task definitions to run verification in a separate container so the solving agent remains offline while tests retain the network access they require ([`swebench_pro.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/swebench_pro.py)).

## Implementation

<!-- BEGIN GENERATED: benchmark:swebench-pro-hard -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `swebench-pro-hard` | Harbor archive | [archive](https://codeload.github.com/scaleapi/SWE-bench_Pro-os/tar.gz/66f92766bba642462d4bbe5479e83f91f9211862) (sha256 `a459a929729c`), root `v2/tasks`, 51 pinned packages | `open` | `2026.12.01` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `swebench-pro-hard` | `mini-swe-agent` | `mini-swe-agent`, max_input=131,072, backstop=14,400 s (4 h) | - | 1 | cap=16,384 | serving window | no | **`reward`** (`mean`) |
| `swebench-pro-hard` | `full-context` | `mini-swe-agent`, backstop=14,400 s (4 h) | - | 1 | cap=32,768 | serving window | no | **`reward`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`swebench_pro`) | [`swebench_pro.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/swebench_pro.py) |
| Converter | [`harbor.py#L157-L188`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L157-L188) |
| Item builder | [`harbor.py#L191-L194`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L191-L194) |
| Harbor grading rule | [`harbor.py#L152-L154`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L152-L154) |
| Harbor package edits (`swebench-pro-hard/mini-swe-agent`) | 3 edits (`task.toml`, `tests/test.sh`) |
| Harbor package edits (`swebench-pro-hard/full-context`) | 3 edits (`task.toml`, `tests/test.sh`) |
<!-- END GENERATED: benchmark:swebench-pro-hard -->
