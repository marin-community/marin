---
benchmarks:
- supergpqa-2500
code_anchors:
- target: experiments/evaluation/benchmarks/supergpqa.py
  sha256: 0a0d90763bfb98304c8774e55b1d2a8a66e4ceb8f0450f49fe87f6b6bad953d9
---
# SuperGPQA-2500

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

SuperGPQA-2500 is a fixed uniform 2,500-question sample (smallest SHA-256 of `uuid`) from the 26,529 graduate-level multiple-choice questions across 13 disciplines in [`m-a-p/SuperGPQA`](https://huggingface.co/datasets/m-a-p/SuperGPQA) (ODC-By).

## Scoring & Protocol

Marin keeps the [authors’ zero-shot prompt, greedy decoding and letter extraction](https://github.com/SuperGPQA/SuperGPQA/tree/e31e8bf3e7089aef808be5ddecafd4538dee6e41). `accuracy` is the fraction correct on the fixed sample. The sample does not enforce equal representation across disciplines.

## Known Limitations

- Unlike the upstream runner's 4,096-token cap, `marin-2026-12-10` allows up to 131,072 output tokens (clamped to the served window) so reasoning models are not truncated before emitting a final choice ([`supergpqa.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/supergpqa.py)).

## Implementation

<!-- BEGIN GENERATED: benchmark:supergpqa-2500 -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `supergpqa-2500` | Hugging Face dataset | [`m-a-p/SuperGPQA`](https://huggingface.co/datasets/m-a-p/SuperGPQA) @ [`4430d4458112`](https://huggingface.co/datasets/m-a-p/SuperGPQA/tree/4430d4458112c7d4497fdcf94d7cc223313d6acf) (`SuperGPQA-all.jsonl`) | `open` | `2026.11.19` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `supergpqa-2500` | `chat` | `chat_generation` | - | 1 | temp=0.0 | cohort=`shuffled`/`candidates` (0 groups) | no | **`accuracy`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`supergpqa`) | [`supergpqa.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/supergpqa.py) |
| Converter | [`supergpqa.py#L38-L54`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/supergpqa.py#L38-L54) |
| Item builder | [`supergpqa.py#L57-L61`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/supergpqa.py#L57-L61) |
<!-- END GENERATED: benchmark:supergpqa-2500 -->
