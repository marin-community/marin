---
benchmarks:
- pdbthink
code_anchors:
- target: experiments/evaluation/benchmarks/pdbthink.py
  sha256: 117e54240b7ca91025edf7dcda8baf1d82b300269bcb17759c570ce57240cde2
---
# PDBThink

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

PDBThink evaluates protein-structure coordinate reasoning over a pinned, checksum-verified evaluation panel with deterministic scoring across 3 trials (`temperature=0.7`, `top_p=1.0`, `top_k=-1`).

## Scoring & Protocol

Deterministic grading reports `macro_accuracy` (weighted mean across task groups, primary), `micro_accuracy`, and continuous `score`.

<!-- BEGIN GENERATED: benchmark:pdbthink -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `pdbthink` | Pinned URL | [evaluation.json.gz](mirror://evaluation/datasets/Open-Athena/pdbthink/1bf06a464b2eab2f1e16c4dd16714314f225e196/evaluation.json.gz) (sha256 `3ffea7e1674e`) | `open` | `2026.11.23.1-source-script-v1-a7908aecd55b1754` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pdbthink` | `chat` | `chat_generation` | - | 3 | temp=0.7, top_p=1.0, top_k=-1 | fit=`shrink`; overflow=`error`; reserve=64 | no | **`macro_accuracy`**, `micro_accuracy`, `score` (`weighted_mean`) |
| `pdbthink` | `chat` | `chat_generation` | - | 1 | temp=0.7, top_p=1.0, top_k=-1 | fit=`shrink`; overflow=`error`; reserve=64 | no | **`macro_accuracy`**, `micro_accuracy`, `score` (`weighted_mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`pdbthink`) | [`pdbthink.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/pdbthink.py) |
| Converter | [`pdbthink.py#L47-L68`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/pdbthink.py#L47-L68) |
| Item builder | [`pdbthink.py#L71-L81`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/pdbthink.py#L71-L81) |
<!-- END GENERATED: benchmark:pdbthink -->

## Known Limitations

- Enforces `overflow='error'` with a 64-token context reserve so prompts exceeding a model's context window fail loudly instead of silently truncating ([`pdbthink.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/pdbthink.py)).
