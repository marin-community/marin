# Eval policy `marin-2026-11-20-trial`

A trial policy for exercising the policy launcher, not a released policy. It approximates the October 2026 eval policy ([#10197](https://github.com/marin-community/marin/issues/10197)) on Marin's curated TaskSpec benchmarks. [`policy.py`](policy.py) declares it and [`evaluations.yaml`](evaluations.yaml) lists its evaluations; see the [policy README](../../README.md) for the schema and CLI.

## Baselines

| Model | Revision | Served window | Native window |
| --- | --- | --- | --- |
| Muse Glimmer 30B | `cec94fc` | 73,728 | 131,072 |
| Nemotron 3.5 Super VL 120B-A12B | `fb0ee0b` | 73,728 | 1,048,576 |
| Qwen3.6-35B-A3B | `995ad96` | 73,728 | 262,144 |

Qwen3.6 is served as October served it: 4×H100 (TP2×DP2), 320 GB host memory, and the `qwen3` reasoning and `qwen3_coder` tool parsers.

## Evaluations

Every baseline runs every evaluation. `show` prints each one's context, seed, protocol, trials, output cap, judge and metric.

| Kind | Evaluations |
| --- | --- |
| Knowledge and reasoning | GPQA Diamond, MMLU-Pro, TriviaQA, TruthfulQA, BoolQ, PIQA, WinoGrande |
| Math | AIME24, MATH-500, OlympiadBench, GSM8K (0-shot), NUPA |
| Code | HumanEval+, MBPP+, CruxEval |
| Long context | MRCR (default, 32k and 65k) |
| Instruction following and finance | IFBench, FinanceBench |
| Agentic | Terminal-Bench 2.1, OT-TBLite, SWE-bench Verified (mini-SWE-agent), DS-1000, BFCL (Pi) |

## Differences from October

Not run:

| Benchmark | Reason |
| --- | --- |
| τ³-bench, SOTOPIA-hard | [#11080](https://github.com/marin-community/marin/pull/11080) removed their Harbor agents (ACP relay, SOTOPIA agent). |
| BixBench (Pi) | Its package grader asks a MiniMax-M3 judge served beside the model, which this policy does not declare yet. |

Run, with a known difference:

| Benchmark | October | This policy |
| --- | --- | --- |
| CruxEval | no output cap; published accuracy on the output-direction items | protocol cap 2,048 tokens; primary metric is accuracy over both directions |
| FinanceBench | no output cap | protocol cap 4,096 tokens |
| NUPA | no output cap | protocol cap 256 tokens |
| OlympiadBench | no output cap | protocol cap 32,768 tokens |
| FinanceBench, OlympiadBench judge | `MiniMaxAI/MiniMax-M3-MXFP8` (`c5454eb`) on 8×H100 with a 262,144-token window, in offline regrades of the sealed replies | Together `openai/gpt-oss-120b`, during the run |
| Agentic benchmarks | external Harbor fork | curated TaskSpec corpora, with prebuilt and Dockerfile base images pinned by digest, run by Marin's rollout engine ([#11664](https://github.com/marin-community/marin/pull/11664)) |
| TB2, OT-TBLite, SWE-bench Verified | Daytona snapshots | declarative Daytona image builds, which create no snapshots |
