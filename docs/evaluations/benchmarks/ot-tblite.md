---
benchmarks:
- ot-tblite
code_anchors:
- target: experiments/evaluation/benchmarks/agentic.py
  sha256: 8ce6e077643ef72814eda3f35f262ad0eff04af9f3b754f6ad1dfbe3aa6d33fe
---
# OpenThoughts-TBLite

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

OpenThoughts-TBLite evaluates terminal-based software engineering and systems tasks packaged from [`open-thoughts/OpenThoughts-TBLite`](https://github.com/open-thoughts/OpenThoughts-TBLite) (v2.0) and run with `terminus-2` over 3 trials per task under the `full-context` protocol.

## Scoring & Protocol

Marin schedules three trials for each of the 100 [OpenThoughts tasks](https://huggingface.co/datasets/open-thoughts/OpenThoughts-TBLite) with a 32,768-token reply cap per turn. The [mean reward](https://github.com/marin-community/marin/blob/main/lib/evalrecords/src/evalrecords/rollout_results.py) pools scored trials. A task with one unresolved infrastructure error contributes two observations instead of three.

## Known Limitations

- Marin patches the `sympy-bug-fix` Dockerfile to pin the SymPy clone to the release-date commit `5a4a2cff21b7` because upstream SymPy later migrated to `setuptools-scm`, breaking builds after `.git` removal ([`agentic.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/agentic.py)).

## Implementation

<!-- BEGIN GENERATED: benchmark:ot-tblite -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `ot-tblite` | Harbor HF packages | [`DCAgent/dev_set_v2`](https://huggingface.co/datasets/DCAgent/dev_set_v2) @ [`377118ff3031`](https://huggingface.co/datasets/DCAgent/dev_set_v2/tree/377118ff3031c934f5a647ae2c425eb74eef3b21) | `open` | `2026.12.14` |
| `ot-tblite` | Harbor archive | [archive](https://codeload.github.com/open-thoughts/OpenThoughts-TBLite/tar.gz/f075e463472c7790b85793b392dff1fff20cc0e3) (sha256 `f0bb3760be90`) | `open` | `2026.12.14` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ot-tblite` | `terminus-2` | `terminus-2`, backstop=14,400 s (4 h) | - | 1 | cap=8,192 | serving window | no | **`reward`** (`mean`) |
| `ot-tblite` | `campaign-2026-09-25` | `terminus-2`, max_input=32,768, backstop=14,400 s (4 h) | - | 3 | cap=8,192 | serving window | no | **`reward`** (`mean`) |
| `ot-tblite` | `package-timeouts` | `terminus-2`, max_input=32,768, backstop=14,400 s (4 h) | - | 3 | cap=8,192 | serving window | no | **`reward`** (`mean`) |
| `ot-tblite` | `full-context` | `terminus-2`, backstop=14,400 s (4 h) | - | 3 | cap=32,768 | serving window | no | **`reward`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`agentic`) | [`agentic.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/agentic.py) |
| Converter | [`harbor.py#L157-L188`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L157-L188) |
| Item builder | [`harbor.py#L191-L194`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L191-L194) |
| Harbor grading rule | [`harbor.py#L152-L154`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L152-L154) |
| Harbor package edits (`ot-tblite/terminus-2`) | 1 edits (`environment/Dockerfile`) |
| Harbor package edits (`ot-tblite/campaign-2026-09-25`) | 1 edits (`environment/Dockerfile`) |
| Harbor package edits (`ot-tblite/package-timeouts`) | 1 edits (`environment/Dockerfile`) |
| Harbor package edits (`ot-tblite/full-context`) | 1 edits (`environment/Dockerfile`) |
<!-- END GENERATED: benchmark:ot-tblite -->
