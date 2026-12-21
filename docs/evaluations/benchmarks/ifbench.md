---
benchmarks:
- ifbench
code_anchors:
- target: experiments/evaluation/benchmarks/instruction_following.py
  sha256: 783bb597ba4facd794ba868dac97637decee1667539be7984ffb517cbb0a1ec3
---
# IFBench

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Pending release: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md). Code links point to `main`.
<!-- END GENERATED: docs:policy-banner -->

## Overview

IFBench evaluates verifiable out-of-distribution instruction following across its full pinned prompt population with thinking enabled.

## Scoring & Protocol

The [IFBench authors](https://github.com/allenai/IFBench) generally report loose prompt accuracy at temperature zero. Marin uses each model’s sampling defaults and reports `strict_prompt_accuracy` as its primary metric. This requires every constraint to pass on the final answer. Use the secondary `loose_prompt_accuracy` to compare the same metric, accounting for the checker changes below.

## Known Limitations

- Final-answer-only extraction (`response_selection=final_only`) strips reasoning traces before checking word/format constraints, so models with unclosed reasoning tags score empty on those items ([`runtime.md`](../runtime.md)).
- Marin's vendored IFBench checkers modify four checks relative to `allenai/IFBench@36e538d` (`custom:csv_quotes` fails an empty field instead of raising, `format:no_bullets_bullets` skips blank lines, `format:emoji` ignores line-initial list numbers, and `custom:mcq_count_length` accepts an unnumbered `Question` label and ignores leading whitespace; see [`VENDORED.md`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/scorers/ifbench/VENDORED.md)).

## Implementation

<!-- BEGIN GENERATED: benchmark:ifbench -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `ifbench` | Hugging Face dataset | [`allenai/IFBench_test`](https://huggingface.co/datasets/allenai/IFBench_test) @ [`2e8a48de45ff`](https://huggingface.co/datasets/allenai/IFBench_test/tree/2e8a48de45ff3bf41242f927254ca81b59ca3ae2) (`data/train-00000-of-00001.parquet`) | `open` | `source-script-v1-7457d0dc52c8eee5` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ifbench` | `evalchemy` | `chat_generation` | - | 1 | think=on | serving window | no | **`strict_prompt_accuracy`**, `strict_instruction_accuracy`, `loose_prompt_accuracy`, `loose_instruction_accuracy` (`weighted_mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`instruction_following`) | [`instruction_following.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/instruction_following.py) |
| Converter | [`instructions.py#L15-L32`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/instructions.py#L15-L32) |
| Item builder | [`instructions.py#L35-L39`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/instructions.py#L35-L39) |
<!-- END GENERATED: benchmark:ifbench -->
