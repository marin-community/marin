---
license: openmdw-1.1
library_name: transformers
pipeline_tag: text-generation
tags:
  - sft
  - mixture-of-experts
  - snowball
---

# Marin Snowball 67B-A2B v0.2 — SFT Start (Arm A, 262K)

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

This is the final SFT checkpoint (`step-654`, 655 updates) of **Packed Snowball Arm A** (`packed-longctx-swap-262k-16node/2026.12.19.1`), the 262K-context SFT starting point for the public [**Marin Snowball 67B-A2B v0.2**](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2) model (which applies Dr. Doom FTPO + 50-step multi-domain RLVR on top of this checkpoint).

## Provenance

- **Architecture:** 67B total / 2B active Grug sparse Mixture-of-Experts (256 experts), 262,144 native context, bf16 (134 GB).
- **Training recipe:** 16-node (128 H100) 262K-context packed SFT replacing noisy web replay with decontaminated Common Pile pre-1929 US Books and Library of Congress whole books (12.17B clean tokens; 2.23B realized replay positions; 655 updates, exported at `step-654`).
- **Public SFT W&B report:** [Marin Snowball 67B-A2B v0.2 — Arm A SFT (Packed Long-Context Replay Swap, 262K)](https://wandb.ai/nyu-dice-lab/snowball-sft-scaling/reports/Marin-Snowball-67B-A2B-v0.2-%E2%80%94-Arm-A-SFT-(Packed-Long-Context-Replay-Swap,-262K)--VmlldzoxODQ3NDEwNA==) (run [`packed-longctx-swap-262k-16node-2026.12.19.1-50aec3b7f0ee`](https://wandb.ai/nyu-dice-lab/snowball-sft-scaling/runs/packed-longctx-swap-262k-16node-2026.12.19.1-50aec3b7f0ee)).
- **Downstream public release:** [open-athena/Marin-Snowball-67B-A2B-v0.2](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2) (23/23 December-policy mean: **34.88%** vs. **26.84%** for this SFT starting checkpoint, **+8.04 pp**).
- **Logbook:** [`marin-community/marin-logbooks#134`](https://github.com/marin-community/marin-logbooks/issues/134).

## License

OpenMDW 1.1. See the complete license in [LICENSE](LICENSE).

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.
