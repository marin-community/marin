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
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

FrontierScience evaluates expert-level scientific reasoning from [`openai/frontierscience`](https://huggingface.co/datasets/openai/frontierscience) across two public tracks: `frontierscience-olympiad` (olympiad-style short problems) and `frontierscience-research` (open-ended research tasks graded against item rubrics).

## Scoring & Protocol

Both tracks are LLM-judged: `frontierscience-olympiad` reports binary `accuracy`, while `frontierscience-research` reports rubric `pass_rate` (primary; passing requires at least 7 of 10 itemized rubric points) alongside continuous `rubric_points`.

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

## Known Limitations

- Under `marin-2026-12-10`, the shared OpenRouter `deepseek/deepseek-v4.1-flash-1017` judge explicitly overrides FrontierScience's default `high` judge reasoning effort to `low` ([`evaluations.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml)).
- Scores are comparable only under the same judge model and completion token budget ([PR #13609](https://github.com/marin-community/marin/pull/13609)).
