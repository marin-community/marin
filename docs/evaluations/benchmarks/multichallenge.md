---
benchmarks:
- multichallenge
code_anchors:
- target: experiments/evaluation/benchmarks/multichallenge.py
  sha256: 46de174c9c7e2793448c30f631b4f226f5ef105262f31dfa916cb00f32c9965f
---
# MultiChallenge

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

Scale AI's MultiChallenge ([arXiv:2501.17399](https://arxiv.org/abs/2501.17399)) evaluates multi-turn conversational instruction retention, inference memory, versioned editing, and self-coherence on the 266-row public release (CC-BY-4.0).

## Scoring & Protocol

Each conversation is replayed up to the target turn and graded YES/NO by the configured LLM judge (`accuracy`, overall item mean, with each of the four axes reported as a group).

<!-- BEGIN GENERATED: benchmark:multichallenge -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `multichallenge` | Hugging Face dataset | [`ScaleAI/MultiChallenge`](https://huggingface.co/datasets/ScaleAI/MultiChallenge) @ [`670fd81f2703`](https://huggingface.co/datasets/ScaleAI/MultiChallenge/tree/670fd81f270314d0f8f82b34fcfe2187fd28f699) (`data/test-00000-of-00001.parquet`) | `open` | `2026.11.20` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `multichallenge` | `evalchemy` | `chat_generation` | - | 1 | model defaults | serving window | yes | **`accuracy`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`multichallenge`) | [`multichallenge.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/multichallenge.py) |
| Converter | [`multichallenge.py#L69-L83`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/multichallenge.py#L69-L83) |
| Item builder | [`multichallenge.py#L86-L90`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/multichallenge.py#L86-L90) |
<!-- END GENERATED: benchmark:multichallenge -->

## Known Limitations

- Because the upstream runner's judge prompt carries no license, Marin uses its own judge prompt written from the paper's description and evaluates with the policy's judge rather than `gpt-4o-2024-08-06`; headline `accuracy` is the item mean rather than the unweighted mean of the four axis accuracies ([`multichallenge.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/multichallenge.py)).
