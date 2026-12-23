---
license: openmdw-1.1
pipeline_tag: text-generation
tags:
  - marin
  - grug_moe
  - mixture-of-experts
  - fine-tuned
  - conversational
base_model: open-athena/Marin-Mochi-535B-A23B
---

# Marin Mochi 535B-A23B RL — Launch28, step 24

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

BF16 export of the **global step 24** policy from Launch28, a 50-update Big Mochi reinforcement
learning run that was sealed early. The run starts from the
[`sft-fullab-v2-step-400407`](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/tree/sft-fullab-v2-step-400407)
supervised fine-tuning checkpoint and applies RLOO-N updates with token-mean loss reduction, TIS
correction, a maximum rollout staleness of three steps, and the #115 closure-compiler structure
penalty (markup 0.25, JSON 0.25, schema 0.15, stray 0.10, cap 1.0 per failed trajectory). No LLM loop
judge was enabled. The training task selection is `launch28@2026.12.19.16718253`: 76,788 rows across
CalibForge, IF-Calendar, IFEval, Polaris, Reasoning Gym, STEM MCQA RiMA, SWE-rebench and TaskForge,
with 64 prompt groups × 8 samples per step.

## Why step 24

The run was configured for 50 updates and reached 24 committed updates. Step 25 never admitted a
complete rollout batch: the big-mochi preset's per-turn caps left SWE-rebench groups outstanding for
hours, and the run's own process was ultimately stopped by user decision to close the #105/#115
campaign. The native checkpoint keeps only the last two steps, and the preset had no in-run
evaluation or best-checkpoint callback, so step 24 is the terminal committed checkpoint and the only
selection available. Every committed step's batch mean reward is reported in the lane logbooks comment
at [marin-logbooks#115](https://github.com/marin-community/marin-logbooks/issues/115).

## Checkpoint and export

This repository holds the HF-format export of native `global_step_24`, converted by the run's own
exporter (`vendor/skyrl/cloud/iris/export_hf_checkpoint.py`) at Marin revision `a28f0edd46d`:

- export source: `s3://marin-us-east-02a/marin/users/benfeuer/checkpoints/mochi-rl/big-mochi-26066da83d-in-b2bf0967-resume-step-11/2026.11.25/exports/global_step_24/policy`
- training run: `/benfeuer/launch28-big-mochi-v10-20261221` on `cw-us-east-08a`, 48 GB200 hosts
  (16 policy hosts, 8 DP16/EP16 inference engines), W&B `marin-community/marin-rl/a5b4383e8aac`
- model: 535,477,106,688 stored parameters, GrugMoe artifact schema 3, 262,144-token context

`export-manifest.json` (or `manifest.json`) records the source checkpoint and per-shard SHA-256
hashes; `model.safetensors.index.json` lists the shards. The upload verifies each shard's SHA-256
against the export manifest before committing it.

## Tokenizer and inference

Tokenizer files and the Marin chat template are bundled from
[`marin-community/marin-tokenizer-tools`](https://huggingface.co/marin-community/marin-tokenizer-tools/tree/3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09)
at revision `3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`. Use the bundled chat template to format
conversations. `generation_config.json` sets Marin's sampling defaults (`do_sample: true`,
temperature 0.6, top_p 0.95) and stops on `<|end_of_text|>` (128001), `<|eom_id|>` (128008) and
`<|eot_id|>` (128009).

Serving requires the [Marin vLLM fork](https://github.com/marin-community/vllm) with support for
GrugMoe schema 3 and global-query log scaling. The December policy runs in
`marin-2026-12-10` served this checkpoint on four 4× GB200 tasks per server with TP1, DP16, EP16,
`max_model_len` 131072 and the bundled chat template.

## License

OpenMDW 1.1. See [LICENSE](LICENSE).

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.
