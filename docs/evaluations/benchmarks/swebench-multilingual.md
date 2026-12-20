---
benchmarks:
- swebench-multilingual-100
code_anchors:
- target: experiments/evaluation/benchmarks/agentic.py
  sha256: 8ce6e077643ef72814eda3f35f262ad0eff04af9f3b754f6ad1dfbe3aa6d33fe
---
# SWE-bench Multilingual

<!-- BEGIN GENERATED: docs:policy-banner -->
!!! info "Policy snapshot: `marin-2026-12-10`"
    This documentation describes evaluation policy [`marin-2026-12-10`](../policies/marin-2026-12-10.md) (git tag [`eval-policy-marin-2026-12-10`](https://github.com/marin-community/marin/tree/eval-policy-marin-2026-12-10)). Code links point to `main`; development on `main` may differ until the next policy release.
<!-- END GENERATED: docs:policy-banner -->

## Overview

SWE-bench Multilingual evaluates repository-level bug fixing across multiple programming languages on a pinned 100-task subset (`swebench-multilingual-100`) lowered from Harbor packages.

## Scoring & Protocol

Under `marin-2026-12-10`, tasks run with `mini-swe-agent` under the `mini-swe-agent-full-context` protocol (32,768-token per-turn reply cap). The agent works offline; its workspace patch is collected and replayed in a separate network-enabled verifier container to run the repository test suite (`reward`).

<!-- BEGIN GENERATED: benchmark:swebench-multilingual -->
### Pinned Sources

| Benchmark | Source kind | Upstream pin | Data restriction | Recipe version |
| --- | --- | --- | --- | --- |
| `swebench-multilingual-100` | Harbor archive | [archive](https://codeload.github.com/laude-institute/harbor-datasets/tar.gz/19fb29e2b4d1e24615f620541b1a91461c00f5c5) (sha256 `acf34269d8d2`), root `datasets/swebench_multilingual`, 100 pinned packages | `open` | `2026.11.26` |

### Declared Protocol Variants

| Benchmark | Protocol | Operation / harness | Shots | Trials | Sampling | Context & cohort | Judge | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `swebench-multilingual-100` | `terminus-2` | `terminus-2`, backstop=14,400 s (4 h) | - | 1 | cap=16,384 | serving window | no | **`reward`** (`mean`) |
| `swebench-multilingual-100` | `full-context` | `terminus-2`, backstop=14,400 s (4 h) | - | 1 | cap=32,768 | serving window | no | **`reward`** (`mean`) |
| `swebench-multilingual-100` | `mini-swe-agent-full-context` | `mini-swe-agent`, backstop=14,400 s (4 h) | - | 1 | cap=32,768 | serving window | no | **`reward`** (`mean`) |

### Code Provenance

| Component | Code reference |
| --- | --- |
| Benchmark module (`agentic`) | [`agentic.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/agentic.py) |
| Converter | [`harbor.py#L157-L188`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L157-L188) |
| Item builder | [`harbor.py#L191-L194`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L191-L194) |
| Harbor grading rule | [`harbor.py#L152-L154`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/harbor.py#L152-L154) |
| Harbor package edits (`swebench-multilingual-100/terminus-2`) | 4 edits (`environment/Dockerfile`, `task.toml`, `tests/Dockerfile`, `tests/test.sh`) |
| Harbor package edits (`swebench-multilingual-100/full-context`) | 4 edits (`environment/Dockerfile`, `task.toml`, `tests/Dockerfile`, `tests/test.sh`) |
| Harbor package edits (`swebench-multilingual-100/mini-swe-agent-full-context`) | 4 edits (`environment/Dockerfile`, `task.toml`, `tests/Dockerfile`, `tests/test.sh`) |
<!-- END GENERATED: benchmark:swebench-multilingual -->

## Known Limitations

- Scores are not directly comparable to earlier Terminus 2 policies or `mini_2026_11_30` because `marin-2026-12-10` switches the harness to `mini-swe-agent` ([`marin_2026_12_10/README.md`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/policy/versions/marin_2026_12_10/README.md)).
- Marin edits the upstream Harbor packages to disable agent internet access and split test execution into a clean separate verifier container ([`agentic.py`](https://github.com/marin-community/marin/blob/main/experiments/evaluation/benchmarks/agentic.py)).
