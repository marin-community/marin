---
license: openmdw-1.1
base_model: open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05
base_model_relation: finetune
library_name: transformers
tags:
  - agentic
  - swe
  - long-chain-of-thought
  - sft
  - marin
---

# Grug-67B-A2B SFTScale134 — Ricardo Olmedo Synthetic pooled n91,630

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.

## Summary

Phase 3, largest-dose arm of the **within-recipe agentic SFT data-scaling study** tracked in [marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134). It pools the seven non-AAII splits of the pinned DeepSeek Synthetic release, which supply long chain-of-thought and agentic trajectories for six target benchmarks.

- **Base model:** [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05/tree/ac60d9401820953943f5a56e06f36e13c86b12d6) at revision `ac60d9401820953943f5a56e06f36e13c86b12d6`.
- **Architecture:** 67B-parameter A2B mixture-of-experts Grug model, 26 layers, 256 experts with top-4 routing, 262,144-token context, vocabulary 128,256.
- **Training traces:** **91,630** complete trajectories (the full pooled release: `healthbench` 51,056, `imo_answerbench` 13,128, `imo_proofbench` 11,329, `deepswe` 6,177, `swebench_pro` 4,900, `swebench_science` 3,408, `paperbench` 1,632).
- **Checkpoint:** permanent endpoint `step-459` (`ceil(91,630 / 200)` updates).

## Training data

- Dataset: [`ricdomolm/deepseek-synthetic`](https://huggingface.co/datasets/ricdomolm/deepseek-synthetic/tree/68135eb233746d430197a9cc2da295a4e4409857) at revision `68135eb233746d430197a9cc2da295a4e4409857`, seven benchmark-specific splits: one per target benchmark, no AAII tranche.
- **Non-commercial data.** The source card declares **CC BY-NC 4.0** and non-commercial academic research terms, and this model inherits that restriction: it may not be used for commercial purposes.
- The mixture targets benchmark families directly, so the scores below measure fitting to those target splits as well as transfer. There is no `terminal_bench` split, which leaves Terminal-Bench 2.1 held out.

## Training recipe

The archived Exp1 recipe, identical across every Phase 3 dose:

| Setting | Value |
| --- | --- |
| Updates | 459 (`ceil(traces / 200)` scheduled-position budget) |
| Batch / context | 256 sequences of 262,144 tokens |
| Optimizer | Grug MoE MuonH, lr 5e-5, momentum 0.95 Nesterov, five quintic steps, betas 0.9062 / 0.95, no weight decay, no gradient clipping, constant schedule |
| Loss | Assistant turns only, z-loss 1e-4, special-token lr multiplier 5.66 |
| Packing | Up to 256 documents per sequence |
| Hardware / precision | 128 H100 (16 nodes × 8) in `cw-rno2a`, bf16 parameters, compute and output |

## Export

39 BF16 safetensors shards, tokenizer files, `config.json`, and `generation_config.json` carrying the export's stop ids `[128001, 128009]` with Marin's serving sampling defaults (`do_sample: true`, `temperature: 0.6`, `top_p: 0.95`). A live serving probe confirmed `finish_reason=stop` on token 128009 for this export.

## Evaluation

Sealed #134 Phase 3 results for this model, beside the same base model (`scored / assigned` attempts in parentheses). IMO-AnswerBench and IMO-ProofBench use the author's finish-budget flow at 131k context with a Qwen 3.8 27B judge; the agentic four use the Pi harness at 132k context.

| Benchmark | This model | Base (10/05 SFT) |
| --- | ---: | ---: |
| IMO-AnswerBench (399×4) | **82.02%** (1596/1596) | 64.29% (1596/1596) |
| IMO-ProofBench (60×8) | **60.27%** (480/480) | 33.10% (480/480) |
| HealthBench (1,000) | **60.11%** (999/1000) | 35.52% (1000/1000) |
| SWE-bench Pro V2 (642) | **43.15%** (642/642) | 5.94% (640/642) |
| PaperBench Code-Dev (20×3) | **23.62%** (60/60) | 0.67% (60/60) |
| Terminal-Bench 2.1 (89×5, held out) | 14.08% (433/445) | 4.20% (431/445) |
| SWE-bench Science (118×4) | 2.97% (470/472) | 0.00% (470/472) |

Scores, intervals, coverage rules, protocol differences from the reference implementation and every stored rollout are recorded in [marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134).

## License

Model weights are released under the [OpenMDW 1.1](LICENSE) license. The training data is CC BY-NC 4.0, so the non-commercial restriction carries over to this model.
