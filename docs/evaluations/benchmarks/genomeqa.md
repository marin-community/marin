---
benchmarks:
- genomeqa
code_anchors:
- target: experiments/evaluation/benchmarks/genomeqa.py
  sha256: e304f943ccfbe22d0ab9e013ce02136c459bdcfdf921b24d170b376aff2071da
- target: lib/taskcompendium/src/taskcompendium/importers/evalchemy/scorers/genomeqa.py
  sha256: d3ac0c6f74a875ca857f3b9abc2f7f8734d69ce721f31c69034e26b3c7c8c819
---
# GenomeQA

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

GenomeQA evaluates genomics reasoning across its pinned binary and multiple-choice splits using the upstream prompt template from [`ai4nucleome/GenomeQA`](https://github.com/ai4nucleome/GenomeQA).

## Scoring & Protocol

Marin uses the [authors’ system prompt and option parser](https://github.com/ai4nucleome/GenomeQA/blob/7ccc230e734fc11a365fd1963b593b5fd11e834d/run.py) with one response per question and model-default sampling. Several upstream model adapters set temperature to 0.7.

`genomeqa_macro` gives equal weight to each combination of subtask and question format. Each motif question therefore [counts five times](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/genomeqa.py) as much as another question (100 versus 500 questions per group). `accuracy` weights questions equally. Unparsed answers count as incorrect and contribute to `unanswered`.

## Known Limitations

- Because GenomeQA declares `OutputFit.REQUIRE`, `marin-2026-12-10` caps replies at `65,536` tokens so prompts fit inside 131K-window baselines ([`evaluations.yaml`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml)).
- Scores are not directly comparable to runs prior to [PR #13299](https://github.com/marin-community/marin/pull/13299), which ported upstream `extract_final_option` from [`ai4nucleome/GenomeQA`](https://github.com/ai4nucleome/GenomeQA/blob/7ccc230e734fc11a365fd1963b593b5fd11e834d/run.py) (`<answer>` extraction, case-insensitive `Answer:` matching, and standalone `A`–`D` fallback after `### Answer`).

## Implementation

<!-- BEGIN GENERATED: benchmark:genomeqa -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `genomeqa` | Hugging Face dataset | [`HuggingFaceBio/genomeqa`](https://huggingface.co/datasets/HuggingFaceBio/genomeqa) @ [`e655e415fa30`](https://huggingface.co/datasets/HuggingFaceBio/genomeqa/tree/e655e415fa30681dddbaf4acc182bcbd8ac41943) (`binary/train-00000-of-00001.parquet`, `mcq/train-00000-of-00001.parquet`) | `open` | `2026.11.20.1-source-script-v1-a2cc8572153c5901` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `genomeqa` | `chat` | `chat_generation` | - | 1 | model defaults | fit=`require`; overflow=`exclude`; reserve=0 | no | **`genomeqa_macro`**, `accuracy`, `unanswered` (`weighted_mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`genomeqa`) | [`genomeqa.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/genomeqa.py) |
| Converter | [`genomeqa.py#L61-L82`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/genomeqa.py#L61-L82) |
| Item builder | [`genomeqa.py#L85-L96`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/genomeqa.py#L85-L96) |
<!-- END GENERATED: benchmark:genomeqa -->
