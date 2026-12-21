---
license: openmdw-1.1
base_model: open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05
base_model_relation: finetune
library_name: transformers
tags:
  - agentic
  - swe
  - function-calling
  - sft
  - marin
---

# Grug-67B-A2B SFTScale134 — OpenThoughts-Agent n31,623

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.

## Summary

Phase 1, 31,623-trace dose of the **within-recipe agentic SFT data-scaling study** tracked in [marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134). It is a finetune of the October Snowball SFT base on nested subsets of a fixed agent-trajectory release, with the same optimizer, schedule and packing across every dose.

- **Base model:** [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05/tree/ac60d9401820953943f5a56e06f36e13c86b12d6) at revision `ac60d9401820953943f5a56e06f36e13c86b12d6`.
- **Architecture:** 67B-parameter A2B mixture-of-experts Grug model, 26 layers, 256 experts with top-4 routing, 262,144-token context, vocabulary 128,256.
- **Training traces:** **31,623** complete agent trajectories.
- **Checkpoint:** permanent endpoint `step-159` (`ceil(31,623 / 200)` updates).

## Training data

- Dataset: [`open-thoughts/OpenThoughts-Agent-SFT-100K`](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K/tree/45fb28fcc38d352133cb28a1c8a43a2f14fea97b) at revision `45fb28fcc38d352133cb28a1c8a43a2f14fea97b`, the final Top-4 scaling-ladder recipe: SWE-Smith, SuperUser, synthetic Tezos and IssueTasks tasks, GLM-4.7 teacher, Terminus-2 harness.
- The release holds 94,334 unique traces despite its name. Nested subsets of 1,000 / 3,162 / 10,000 / 31,623 / 94,334 were drawn from a seeded content-hash ranking, so every smaller dose is a subset of the larger ones; this model is the 31,623-trace subset.
- The upstream dataset card declares Apache-2.0. No per-source license audit is asserted beyond that declaration.
- Reading of these trajectories is attributable to that trace family, and the benchmarks below overlap its task families: SWE-100 and Terminal-Bench 2 are targeted by this mixture, BFCL and AIME are not.

## Training recipe

The archived Exp1 recipe, identical across every Phase 1 dose:

| Setting | Value |
| --- | --- |
| Updates | 159 (`ceil(traces / 200)` scheduled-position budget) |
| Batch / context | 256 sequences of 262,144 tokens |
| Optimizer | Grug MoE MuonH, lr 5e-5, momentum 0.95 Nesterov, five quintic steps, betas 0.9062 / 0.95, no weight decay, no gradient clipping, constant schedule |
| Loss | Assistant turns only, z-loss 1e-4, special-token lr multiplier 5.66 |
| Packing | Up to 256 documents per sequence |
| Hardware / precision | 128 H100 (16 nodes × 8) in `cw-rno2a`, bf16 parameters, compute and output |

## Export

39 BF16 safetensors shards (20,392 tensors), tokenizer files, `config.json`, and `generation_config.json` carrying the export's stop ids `[128001, 128009]` with Marin's serving sampling defaults (`do_sample: true`, `temperature: 0.6`, `top_p: 0.95`). The export's generation metadata was repaired after the October export writer dropped the end-of-turn stop id; the stop ids shipped here are the repaired ones.

## Evaluation

Sealed #134 results for this dose on the study's baseline cohorts, beside the same base model (`scored / assigned` attempts in parentheses). Terminal-Bench uses the full 89-task cohort at three attempts; SWE-100 is 100 SWE-bench Verified tasks at three attempts.

| Benchmark | This model | Base (10/05 SFT) |
| --- | ---: | ---: |
| SWE-100 | **53.61%** (291/300) | 36.70% (297/300) |
| Terminal-Bench 2 (89×3) | **19.84%** (257/267) | 12.40% (250/267) |
| BFCL | **76.09%** (368/369) | 68.56% (369/369) |
| AIME (60×3) | 75.47% (106/180, below the 90% coverage rule) | 46.93% (179/180) |

Scores, intervals, coverage rules and every stored rollout are recorded in [marin-community/marin-logbooks#134](https://github.com/marin-community/marin-logbooks/issues/134).

## License

Released under the [OpenMDW 1.1](LICENSE) license.
