---
benchmarks:
- facts-grounding-v2
code_anchors:
- target: experiments/evaluation/benchmarks/facts_grounding.py
  sha256: 08fda62e0c1f5b9baa3e98b245d874a7a412577c19394efe278a333522747d25
---
# FACTS Grounding v2

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

FACTS Grounding v2 ([arXiv:2512.10791](https://arxiv.org/abs/2512.10791), Section 6) evaluates long-form document-grounded generation across the 856 public examples in Kaggle dataset `deepmind/FACTS-grounding-examples` (v17, CC-BY-4.0), which drops four rows from the earlier 860-row v1 Hugging Face mirror.

## Scoring & Protocol

Grading follows the v2 starter notebook workflow: the configured LLM judge drafts a reference answer, checks instruction following for eligibility, and labels every sentence of eligible responses as grounded or unsupported. `factuality` is binary per response: ineligible responses score `0`, and eligible responses pass (`1`) only when they satisfy the grounding verdict.

<!-- BEGIN GENERATED: benchmark:facts-grounding-v2 -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `facts-grounding-v2` | Pinned URL | [examples.csv](https://www.kaggle.com/api/v1/datasets/download/deepmind/FACTS-grounding-examples/examples.csv?datasetVersionNumber=17) (sha256 `66990aea86a9`) | `open` | `2026.12.14-source-script-v1-eafa9e7463832e2f` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `facts-grounding-v2` | `chat` | `chat_generation` | - | 1 | cap=16,384, think=on | serving window | yes | **`factuality`**, `eligible` (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`facts_grounding`) | [`facts_grounding.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/facts_grounding.py) |
| Converter | [`facts_grounding.py#L51-L78`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/facts_grounding.py#L51-L78) |
| Item builder | [`facts_grounding.py#L81-L85`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/facts_grounding.py#L81-L85) |
<!-- END GENERATED: benchmark:facts-grounding-v2 -->

## Known Limitations

- The upstream Kaggle leaderboard averages Gemini 2.5 Flash and GPT-5 verdicts and includes a private split; Marin uses the policy's single configured judge on the 856 public rows, so scores are comparable only within the same judge and split ([`facts_grounding.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/facts_grounding.py)).
