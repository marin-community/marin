---
license: openmdw-1.1
library_name: transformers
pipeline_tag: text-generation
tags:
  - reinforcement-learning
  - rlvr
  - ftpo
  - mixture-of-experts
  - snowball
---

# Marin Snowball 67B-A2B v0.2

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

Marin Snowball 67B-A2B v0.2 is the selected checkpoint (**global step 40**) from the Packed Snowball Arm A Dr. Doom FTPO + 50-step multi-domain RLVR campaign ([`marin-community/marin-logbooks#134`](https://github.com/marin-community/marin-logbooks/issues/134)). Across all **23 / 23** December-policy (`marin-2026-12-10` / `marin-2026-12-10-together`) benchmarks, Snowball v0.2 achieves a **34.88%** mean score — beating [Marin Snowball 67B-A2B v0.1](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1) (**30.53%**) by **+4.35 pp** (16 wins, 2 ties, 5 losses; **6/6 clean sweep on agent benchmarks**, **+5.43 pp** agent mean) and beating its Arm A SFT starting checkpoint (**26.84%**) by **+8.04 pp** (17 wins, 1 tie, 5 losses; **+10.51 pp** chat mean).

## Lineage

| Stage | Checkpoint / Run | Summary |
| --- | --- | --- |
| Base pretrain + 10/05 SFT | Marin Snowball 67B-A2B (10T cooldown → 10/05 SFT) | 67B total / 2B active Grug MoE (256 experts), 262,144 native context, bf16 (134 GB). |
| Arm A SFT (`#134`) | `packed-longctx-swap-262k-16node/2026.12.19.1` (`step-654`) | 16-node (128 H100) 262K packed SFT replacing noisy web replay with decontaminated Common Pile pre-1929 US Books + Library of Congress whole books (12.17B clean tokens; 2.23B realized replay positions; 655 updates). |
| Dr. Doom FTPO (`#134` Step 4) | Stage 1 `doom-math-16k` → Stage 2 `doom-mixed-16k` (`step 15`) | Online FTPO following [`marin#9691`](https://github.com/marin-community/marin/issues/9691) targeting Arm A's looping domains (math, science QA, instruction following). Reduced `math16k` exact tail-loop rate from **20.12% → 0.59%** (-97.1%) and `panel32k` from **25.00% → 5.73%** (-77.1%). |
| Multi-Domain RLVR (`#134` Step 5) | `rlvr-long` Steps 1–50 (**Step 40 selected**) | 50-step multi-domain RLVR on 256 H100s (`arm-a-rlvr@2026.12.22.1`: POLARIS-53K, Nemotron Reasoning Gym v11, `#13485`-fixed Dolci Precise IF, SWE-Smith base-only) with the `#115` structure-closure sidecar (`reasoning_span.penalty=0.0`). |

## Training Summary & Checkpoint Selection

- **RLVR selection rule:** Highest cumulative in-run evaluation score (sum across all 12 `eval/*` tasks) over all 24 evaluated checkpoints (Steps 2–50; ties go to the later step).
- **Step 40 in-run metrics:** Cumulative sum **7.9655** (+1.8928 vs. Step 2 `6.0727`), `eval/all` **0.780** (+9.0 pp), length-stop rate **10.0%**, `MATH-500` **97.1%**, `AIME24` **100.0%**, `HumanEval+` **91.7%**, `BFCL-Parity` **80.0%**, `SWE-bench Verified` **33.3%**, `OpenThoughts-TBLite` **22.1%**, `IFBench` **50.0%**, `IFEval` **66.7%**.

### Public W&B Reports & Runs

- **Arm A SFT public W&B report:** [Marin Snowball 67B-A2B v0.2 — Arm A SFT (Packed Long-Context Replay Swap, 262K)](https://wandb.ai/nyu-dice-lab/snowball-sft-scaling/reports/Marin-Snowball-67B-A2B-v0.2-%E2%80%94-Arm-A-SFT-(Packed-Long-Context-Replay-Swap,-262K)--VmlldzoxODQ3NDEwNA==) (run [`packed-longctx-swap-262k-16node-2026.12.19.1-50aec3b7f0ee`](https://wandb.ai/nyu-dice-lab/snowball-sft-scaling/runs/packed-longctx-swap-262k-16node-2026.12.19.1-50aec3b7f0ee))
- **Multi-Domain RLVR public W&B report:** [Marin Snowball 67B-A2B v0.2 — Multi-Domain RLVR (Steps 1–50, Step 40 Selected)](https://wandb.ai/marin-community/snowball-arm-a-rlvr/reports/Marin-Snowball-67B-A2B-v0.2-%E2%80%94-Multi-Domain-RLVR-(Steps-1%E2%80%9350,-Step-40-Selected)--VmlldzoxODQ3NDEwMw==) (lineage [`aba66e6ae6bf`](https://wandb.ai/marin-community/snowball-arm-a-rlvr/runs/aba66e6ae6bf) → [`a3d88bed7963`](https://wandb.ai/marin-community/snowball-arm-a-rlvr/runs/a3d88bed7963) → [`af0807a8c045`](https://wandb.ai/marin-community/snowball-arm-a-rlvr/runs/af0807a8c045))
- **Dr. Doom FTPO W&B runs:** Stage 1 math-16k [`a55d38ddaf52`](https://wandb.ai/marin-community/snowball-doom-ftpo/runs/a55d38ddaf52) → Stage 2 mixed-16k [`aaccc0b2fc38`](https://wandb.ai/marin-community/snowball-doom-ftpo/runs/aaccc0b2fc38)

### Repository Presets

- **SFT base preset (`main`):** [`experiments/post_training/snowball_sft.py`](https://github.com/marin-community/marin/blob/4700d71f9d9297d1847fd096f8235e7ca9757c15/experiments/post_training/snowball_sft.py) (`packed-snowball-262k-16node`, with Arm A replay-swap manifest override on [`benfeuer/packed-longctx-swap@17dfba6f486`](https://github.com/marin-community/marin/tree/17dfba6f486))
- **Dr. Doom FTPO & Multi-Domain RLVR presets:** [`experiments/post_training/snowball_doom_ftpo.py`](https://github.com/marin-community/marin/blob/ba65601151a/experiments/post_training/snowball_doom_ftpo.py), [`experiments/post_training/snowball_rlvr.py`](https://github.com/marin-community/marin/blob/ba65601151a/experiments/post_training/snowball_rlvr.py), and [`experiments/post_training/snowball_rlvr_tasks.py`](https://github.com/marin-community/marin/blob/ba65601151a/experiments/post_training/snowball_rlvr_tasks.py) (staged for `main` in draft PR [`marin#13849`](https://github.com/marin-community/marin/pull/13849))
- **Evaluation catalog, docs & family tree:** staged for `main` in draft PR [`marin#13848`](https://github.com/marin-community/marin/pull/13848)

## December-Policy Evaluation (23 / 23 Complete)

Evaluated under Marin's full 23-benchmark December policy (`marin-2026-12-10` for unjudged chat & agent benchmarks; user-approved `marin-2026-12-10-together` DeepSeek-V4.1-Flash-1017 judge for the 8 judged benchmarks), served at `max_model_len=131072` on 4x H100 (`TP1/DP4`, `--enable-expert-parallel`).

| Benchmark | Snowball v0.2 (Step 40) | Snowball v0.1 | Arm A Start | Δ vs v0.1 | Δ vs Arm A | n/N (v0.2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `arc-agi-2` | 2.08% | 0.00% | 0.00% | +2.08 pp | +2.08 pp | 334/334 |
| `facts-grounding-v2` | 23.71% | 18.11% | 20.21% | +5.61 pp | +3.50 pp | 856/856 |
| `frontierscience-olympiad` | 36.00% | 36.00% | 23.00% | +0.00 pp | +13.00 pp | 100/100 |
| `frontierscience-research` | 1.67% | 1.67% | 6.67% | +0.00 pp | -5.00 pp | 60/60 |
| `genomeqa` | 29.08% | 39.81% | 11.15% | -10.73 pp | +17.92 pp | 5200/5200 |
| `gpqa-diamond` | 70.20% | 60.27% | 58.75% | +9.93 pp | +11.45 pp | 594/594 |
| `ifbench` | 52.33% | 68.00% | 31.33% | -15.67 pp | +21.00 pp | 300/300 |
| `imo-answerbench` | 78.88% | 50.81% | 43.17% | +28.07 pp | +35.71 pp | 1596/1596 |
| `imo-proofbench` | 43.45% | 11.79% | 24.35% | +31.67 pp | +19.11 pp | 240/240 |
| `livecodebench` | 80.57% | 68.34% | 53.36% | +12.23 pp | +27.20 pp | 1055/1055 |
| `longbench-v2` | 43.14% | 40.76% | 36.18% | +2.39 pp | +6.96 pp | 503/503 |
| `mrcr` (131K window) | 28.42% | 21.35% | 27.58% | +7.07 pp | +0.84 pp | 1196/2400 |
| `multichallenge` | 38.72% | 46.99% | 26.32% | -8.27 pp | +12.41 pp | 266/266 |
| `pdbthink` | 26.97% | 29.38% | 23.95% | -2.41 pp | +3.02 pp | 264/264 |
| `physics-verified` | 57.97% | 50.17% | 48.01% | +7.81 pp | +9.97 pp | 602/602 |
| `simpleqa-verified` | 8.40% | 6.70% | 7.80% | +1.70 pp | +0.60 pp | 1000/1000 |
| `supergpqa-2500` | 42.80% | 46.88% | 43.88% | -4.08 pp | -1.08 pp | 2500/2500 |
| `ds-1000` | 44.50% | 43.00% | 50.50% | +1.50 pp | -6.00 pp | 200/200 |
| `ot-tblite` | 30.55% | 26.78% | 33.32% | +3.76 pp | -2.78 pp | 300/300 |
| `swebench-multilingual` | 33.00% | 19.00% | 16.00% | +14.00 pp | +17.00 pp | 100/100 |
| `swebench-pro-hard` | 7.84% | 3.92% | 7.84% | +3.92 pp | +0.00 pp | 51/51 |
| `swebench-science` | 7.63% | 1.69% | 5.93% | +5.93 pp | +1.69 pp | 118/118 |
| `tb2` | 14.34% | 10.86% | 17.98% | +3.48 pp | -3.64 pp | 265/267 |
| **Mean (Chat 17)** | **39.08%** | **35.12%** | **28.57%** | **+3.96 pp** | **+10.51 pp** | — |
| **Mean (Agent 6)** | **22.98%** | **17.54%** | **21.93%** | **+5.43 pp** | **+1.05 pp** | — |
| **Mean (All 23)** | **34.88%** | **30.53%** | **26.84%** | **+4.35 pp** | **+8.04 pp** | — |

### Evaluation Traces

All **23 / 23** December-policy evaluation records (`record.json` with canonical scores) and compacted Zstd Parquet trace tables (`samples.parquet`, `evaluation_attempts.parquet`, `rollouts_v1.parquet`) are archived at [`open-athena/Marin-Snowball-67B-A2B-v0.2-eval-traces`](https://huggingface.co/datasets/open-athena/Marin-Snowball-67B-A2B-v0.2-eval-traces) *(private for now)*.

## Known Regressions & Caveats

- **Instruction following & knowledge QA vs. v0.1:** Although RLVR substantially recovers instruction following and long-context QA over the Arm A SFT start (`IFBench` +21.00 pp, `GenomeQA` +17.92 pp, `MultiChallenge` +12.41 pp), Snowball v0.2 still trails Snowball v0.1 on `IFBench` (**52.33%** vs. **68.00%**, -15.67 pp), `GenomeQA` (**29.08%** vs. **39.81%**, -10.73 pp), `MultiChallenge` (**38.72%** vs. **46.99%**, -8.27 pp), `SuperGPQA-2500` (**42.80%** vs. **46.88%**, -4.08 pp), and `PDBThink` (**26.97%** vs. **29.38%**, -2.41 pp).
- **Non-SWE agent tasks vs. Arm A SFT:** Relative to the Arm A SFT starting checkpoint (though ahead of Snowball v0.1 on all 6 agent benchmarks), Step 40 regresses slightly on `DS-1000` (-6.00 pp), `TB2` (-3.64 pp), and `OT-TBLite` (-2.78 pp).
- **Served at 131K & `/nothink`:** Standard evaluation serves at 131,072 context rather than the 262,144 native context window. Like v0.1, the model frequently ignores `/nothink` (`enable_thinking=false`) and continues emitting reasoning blocks.

## Serving Configuration

Serve on **4x H100** (256 GB host RAM) with Marin's vLLM fork (`grug` reasoning parser for `<|start_think|>...<|end_think|>`, `hermes` tool-call parser):

```yaml
tensor_parallel_size: 1
data_parallel_size: 4
max_model_len: 131072
max_num_batched_tokens: 7168
max_num_seqs: 32
tool_call_parser: hermes
reasoning_parser: grug
vllm_extra_args:
  - --enable-expert-parallel
  - --model-loader-extra-config
  - '{"distributed":true}'
```

Default sampling (`generation_config.json`): `do_sample=true`, `temperature=0.6`, `top_p=0.95`, `eos_token_id=[128001, 128008, 128009]`.

## License

OpenMDW 1.1. See the complete license in [LICENSE](LICENSE).

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.
