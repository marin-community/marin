---
benchmarks:
- gpqa-diamond
code_anchors:
- target: experiments/evaluation/benchmarks/reasoning.py
  sha256: 5e3536eaaf34ebe8c493854626528a2aeb718d6efaf145a676b7ef39e17ed682
---
# GPQA Diamond

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

GPQA Diamond evaluates PhD-level science multiple-choice reasoning on the 198-question Diamond subset of [`Idavidrein/gpqa`](https://huggingface.co/datasets/Idavidrein/gpqa) with thinking enabled.

## Scoring & Protocol

Deterministic answer extraction grades each response against the gold choice across 3 sampled trials (`accuracy`, mean over all scored trials).

<!-- BEGIN GENERATED: benchmark:gpqa-diamond -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `gpqa-diamond` | Hugging Face dataset | [`Idavidrein/gpqa`](https://huggingface.co/datasets/Idavidrein/gpqa) @ [`83022cefff93`](https://huggingface.co/datasets/Idavidrein/gpqa/tree/83022cefff930aea54f654c0b282e74b9eeda5c6) (`gpqa_diamond.csv`) | `open` | `source-script-v1-cb67ede1ebc0a068` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gpqa-diamond` | `evalchemy` | `chat_generation` | - | 3 | think=on | serving window | no | **`accuracy`** (`mean`) |
| `gpqa-diamond` | `evalchemy` | `chat_generation` | - | 1 | think=on | serving window | no | **`accuracy`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`reasoning`) | [`reasoning.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/reasoning.py) |
| Converter | [`reasoning.py#L170-L178`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/reasoning.py#L170-L178) |
| Item builder | [`reasoning.py#L227-L251`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/reasoning.py#L227-L251) |
<!-- END GENERATED: benchmark:gpqa-diamond -->

## Known Limitations

- Leaves sampling temperature and top-p at each model's serving defaults rather than enforcing a single decoding schedule across models ([`reasoning.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/reasoning.py)).
