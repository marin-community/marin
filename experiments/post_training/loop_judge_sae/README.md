# loop_judge_sae — SAE tooling for the loop-detector judge's false flags

Lane tooling for the mochi-loop-detector-replay §12.18 ablation: can
sparse-autoencoder features catch the judge's likely false flags? Marin has
no SAE tooling, so this module is the lane-local implementation (coordinator
directive; kept out of the lane's `replay/` tree so job specs can run from a
reviewable branch revision).

## Pipeline

1. **serialize.py** — archived Mochi-policy traces (parquet + 737 JSONL
   shapes) → plain conversation text for an open model. Local CPU. The
   UNSUPERVISED corpus is every archived trace (~62k rows); labels never
   enter training.
2. **extract.py** — residual-stream activations via HF transformers inside
   an Iris GPU job (single H100, cw-rno2a, interactive priority). One
   mid-depth layer first, one deeper layer if cheap. Long traces are
   windowed (last-token residual per window).
3. **train_sae.py** — TopK SAE, ~16k latents, per layer; reports FVU and
   dead-latent rate.
4. **interpret.py** — top-activating spans per latent.
5. **post_filter.py** — labels enter ONLY here: an L1 logistic on SAE
   activations fit on the OPT split only, evaluated on VAL under the
   §12.14 bar (recall ≥ 0.30, precision ≥ 0.90, pass false-flag ≤ 0.03).
   A linear probe on the same activations is the baseline the SAE must
   beat.

## Status

Draft branch `benfeuer/mochi-loop-judge-sae` (no PR; draft-only if opened).
Extraction and training job names go to the coordinator before submission.
Background: marin-logbooks#103 and the lane's DESIGN §12.18.
