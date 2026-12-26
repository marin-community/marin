---
benchmarks:
- frontierscience-olympiad
- frontierscience-research
code_anchors:
- target: experiments/evaluation/benchmarks/frontierscience.py
  sha256: 4670d7b983f4e213aeb5a16c2702c2d53e2ad98d8e8b3135f157f9b88929a30f
---
# FrontierScience

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

FrontierScience evaluates expert-level scientific reasoning from [`openai/frontierscience`](https://huggingface.co/datasets/openai/frontierscience) across two public tracks: `frontierscience-olympiad` (olympiad-style short problems) and `frontierscience-research` (open-ended research tasks graded against item rubrics).

## Scoring & Protocol

Olympiad reports binary `accuracy` against a short reference answer. Research reports mean `rubric_points` and the fraction earning at least 7 of 10 points (`pass_rate`, primary).

The [paper](https://cdn.openai.com/pdf/2fcd284c-b468-4c21-8ee0-7a783933efcc/frontierscience-paper.pdf#page=6) asks for a single Research total. Marin also requests itemized points. If the total disagrees with their sum, the [scorer](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/scorers/frontierscience.py) uses the sum, which can change whether an answer passes.

## Known Limitations

- [OpenAI](https://openai.com/index/frontierscience/) used GPT-5 at high reasoning effort for both tracks. Marin uses `deepseek/deepseek-v4.1-flash-1017` at low effort ([`evaluations.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml)).
- For Olympiad, [PR #13609](https://github.com/marin-community/marin/pull/13609) raised the judge’s completion limit from 8,192 to 32,768 tokens. Earlier runs could lose scores when the judge ran out of tokens before returning a verdict.

## Implementation

<!-- BEGIN GENERATED: benchmark:frontierscience -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `frontierscience-olympiad` | Hugging Face dataset | [`openai/frontierscience`](https://huggingface.co/datasets/openai/frontierscience) @ [`25ed67db7da8`](https://huggingface.co/datasets/openai/frontierscience/tree/25ed67db7da8f4591484e764008ff585544f5a30) (`olympiad/test.jsonl`) | `open` | `2026.12.17` |
| `frontierscience-research` | Hugging Face dataset | [`openai/frontierscience`](https://huggingface.co/datasets/openai/frontierscience) @ [`25ed67db7da8`](https://huggingface.co/datasets/openai/frontierscience/tree/25ed67db7da8f4591484e764008ff585544f5a30) (`research/test.jsonl`) | `open` | `2026.12.06-fc32784de720d325` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `frontierscience-olympiad` | `evalchemy` | `chat_generation` | - | 1 | model defaults | serving window | yes | **`accuracy`** (`mean`) |
| `frontierscience-research` | `evalchemy` | `chat_generation` | - | 1 | model defaults | serving window | yes | **`pass_rate`**, `rubric_points` (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`frontierscience`) | [`frontierscience.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/frontierscience.py) |
| Converter | [`frontierscience.py#L46-L62`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/frontierscience.py#L46-L62) |
| Item builder | [`frontierscience.py#L96-L100`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/frontierscience.py#L96-L100) |
<!-- END GENERATED: benchmark:frontierscience -->
