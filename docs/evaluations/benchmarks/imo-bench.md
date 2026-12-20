---
benchmarks:
- imo-answerbench
- imo-proofbench
code_anchors:
- target: experiments/evaluation/benchmarks/imobench.py
  sha256: 411c5d5f83c26b52b9183acec5795769c094cf7a8468df47ac950a5b89f3b956
---
# IMO-Bench

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

[IMO-Bench](https://imobench.github.io) evaluates competition-level mathematical reasoning across two benchmarks: `imo-answerbench` (399 short-answer olympiad problems, excluding the malformed `algebra-036`) and `imo-proofbench` (60 full mathematical proof problems: 30 Basic, 30 Advanced). Both run 4 sampled trials per problem with thinking enabled.

## Scoring & Protocol

Both benchmarks use the paper's autograder prompts with the policy's configured LLM judge, reporting mean `accuracy` on `imo-answerbench` (with an added "Hedged Answers" rule marking multi-candidate final answers incorrect) and continuous rubric `score` (points out of 7) on `imo-proofbench`.

<!-- BEGIN GENERATED: benchmark:imo-bench -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `imo-answerbench` | Pinned URL | [answerbench_v2.csv](https://raw.githubusercontent.com/google-deepmind/superhuman/9b620a92886b3a7655b30ddcfe36e725e9596509/imobench/answerbench_v2.csv) (sha256 `275877a9d988`) | `open` | `2026.11.24` |
| `imo-proofbench` | Pinned URL | [proofbench_v2.csv](https://raw.githubusercontent.com/google-deepmind/superhuman/9b620a92886b3a7655b30ddcfe36e725e9596509/imobench/proofbench_v2.csv) (sha256 `aa8b813dbd40`) | `open` | `2026.12.14.1` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `imo-answerbench` | `evalchemy` | `chat_generation` | - | 4 | think=on | serving window | yes | **`accuracy`** (`mean`) |
| `imo-answerbench` | `evalchemy` | `chat_generation` | - | 1 | think=on | serving window | yes | **`accuracy`** (`mean`) |
| `imo-proofbench` | `evalchemy` | `chat_generation` | - | 4 | think=on | serving window | yes | **`score`** (`mean`) |
| `imo-proofbench` | `evalchemy` | `chat_generation` | - | 1 | think=on | serving window | yes | **`score`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`imobench`) | [`imobench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/imobench.py) |
| Converter | [`imobench.py#L199-L204`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/imobench.py#L199-L204) |
| Item builder | [`imobench.py#L219-L224`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/imobench.py#L219-L224) |
<!-- END GENERATED: benchmark:imo-bench -->

## Known Limitations

- The upstream paper graded with Gemini 2.5 Pro; Marin runs the policy's single configured judge, so scores are comparable only under the same judge ([`imobench.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/imobench.py)).
- `imo-proofbench` verdict parsing was updated to handle tag mentions and blank lines in judge outputs ([PR #13474](https://github.com/marin-community/marin/pull/13474)).
