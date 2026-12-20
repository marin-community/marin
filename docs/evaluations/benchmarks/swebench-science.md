---
benchmarks:
- swebench-science
code_anchors:
- target: experiments/evaluation/benchmarks/swebench_science.py
  sha256: 41691c23f5ff91f0f172acfa03aafab4b6446606aa21641d0bf4dcaaef88dbc1
---
# SWE-bench Science

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

SWE-bench Science evaluates scientific-software engineering tasks from [`OpenMOSS-Team/SWE-bench-Science`](https://huggingface.co/datasets/OpenMOSS-Team/SWE-bench-Science) using the `pi` coding agent (`v0.87.0`, `thinking=xhigh`) under the `full-context` protocol.

## Scoring & Protocol

Both solver and verifier run strictly offline on digest-pinned Linux images; the solver exports `/logs/artifacts/model.patch`, which a separate verifier container grades (`reward`).

<!-- BEGIN GENERATED: benchmark:swebench-science -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `swebench-science` | Harbor HF packages | [`OpenMOSS-Team/SWE-bench-Science`](https://huggingface.co/datasets/OpenMOSS-Team/SWE-bench-Science) @ [`997408298e8e`](https://huggingface.co/datasets/OpenMOSS-Team/SWE-bench-Science/tree/997408298e8e4d09978b1120b95c4540d1a71bcb) under `tasks` | `open` | `2026.11.25.1` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `swebench-science` | `pi-xhigh` | `pi`, v0.87.0, thinking=`xhigh`, max_input=65,536, backstop=10,800 s (3 h) | - | 1 | cap=16,384 | serving window | no | **`reward`** (`mean`) |
| `swebench-science` | `full-context` | `pi`, v0.87.0, thinking=`xhigh`, backstop=10,800 s (3 h) | - | 1 | cap=32,768 | serving window | no | **`reward`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`swebench_science`) | [`swebench_science.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/swebench_science.py) |
| Converter | [`swebench_science.py#L171-L175`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/swebench_science.py#L171-L175) |
| Item builder | [`harbor.py#L191-L194`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L191-L194) |
<!-- END GENERATED: benchmark:swebench-science -->

## Known Limitations

- `task_019` is excluded from the corpus because pycisTopic's license (clause 10(i)) requires permission to modify the software ([`swebench_science.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/swebench_science.py)).
- Solver storage is sized to 10 GiB per container to fit validation workspace limits ([#12108](https://github.com/marin-community/marin/issues/12108)).
