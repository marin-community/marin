---
benchmarks:
- mrcr
code_anchors:
- target: experiments/evaluation/benchmarks/long_context.py
  sha256: 7f9c0e42f47780559cbf7788cbe5fd08c89811f3ca155fb0bcf58caf5d137ccb
---
# MRCR

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

OpenAI's Multi-Round Coreference Resolution ([`openai/mrcr`](https://huggingface.co/datasets/openai/mrcr)) evaluates long-context multi-needle retrieval across 2-, 4-, and 8-needle conversations.

## Scoring & Protocol

Deterministic grading measures sequence-similarity `accuracy` (primary) and `prefix_hit_rate` under a 73,728-token protocol context window, 4,096-token reply cap, and thinking-off chat template settings. Responses that omit the required nonce prefix score `0.0` accuracy regardless of trailing text similarity. Although the cohort policy declares 24 `(bin, needles)` groups up to 1M tokens, the 73,728-token protocol window admits only length bins through 65,536 tokens.

<!-- BEGIN GENERATED: benchmark:mrcr -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `mrcr` | Hugging Face dataset | [`openai/mrcr`](https://huggingface.co/datasets/openai/mrcr) @ [`f4c69fae7cf8`](https://huggingface.co/datasets/openai/mrcr/tree/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d) (`2needle/2needle_0.parquet`, `2needle/2needle_1.parquet`, `4needle/4needle_0.parquet` (+3 more)) | `open` | `source-script-v1-ffa857a67a78e5e1` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mrcr` | `evalchemy` | `chat_generation` | - | 1 | cap=4,096, think=off | window=73,728; cohort=`round_robin`/`eligible` (24 groups) | no | **`accuracy`**, `prefix_hit_rate` (`mean`) |
| `mrcr` | `32k` | `chat_generation` | - | 1 | cap=4,096, think=off | window=32,704; cohort=`round_robin`/`eligible` (24 groups) | no | **`accuracy`**, `prefix_hit_rate` (`mean`) |
| `mrcr` | `65k` | `chat_generation` | - | 1 | cap=4,096, think=off | window=65,472; cohort=`round_robin`/`eligible` (24 groups) | no | **`accuracy`**, `prefix_hit_rate` (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`long_context`) | [`long_context.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/long_context.py) |
| Converter | [`long_context.py#L55-L79`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/long_context.py#L55-L79) |
| Item builder | [`long_context.py#L82-L89`](https://github.com/marin-community/marin/blob/main/lib/taskcompendium/src/taskcompendium/importers/evalchemy/long_context.py#L82-L89) |
<!-- END GENERATED: benchmark:mrcr -->

## Known Limitations

- Baselines whose templates cannot fully disable reasoning run at their lowest supported reasoning effort (`low` or `minimal`) on thinking-off evaluations; check each model card's effective thinking-off request before comparing scores ([`models/index.md`](../models/index.md)).
