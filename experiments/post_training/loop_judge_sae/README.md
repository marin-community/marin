# loop_judge_sae — SAE tooling for the loop-detector judge's false flags

Lane tooling for the mochi-loop-detector-replay §12.18 ablation: can
sparse-autoencoder features catch the judge's likely false flags? Marin has
no SAE tooling, so this module is the lane-local implementation (coordinator
directive; kept out of the lane's `replay/` tree so job specs can run from a
reviewable branch revision).

## Pipeline

1. **serialize.py** — archived Mochi-policy traces (parquet + 737 JSONL
   shapes) → plain conversation text for an open model. Local CPU. The
   UNSUPERVISED corpus is every archived trace (**1,164 rows** — the five
   parquet dumps repeat the same 194 episodes per dump; deduped by
   `dump:uid`; 40.2M chars); labels never enter training.
2. **extract.py** — residual-stream activations via HF transformers inside
   an Iris GPU job (single H100, cw-rno2a, interactive priority). One
   mid-depth layer first, one deeper layer if cheap. Long traces are
   windowed (8192 tokens, stride 6144), residuals sampled every 64 tokens
   plus each window's last (right padding forced — Gemma tokenizers
   default LEFT, which would misindex positions). Extraction is SHARDED —
   one npz per 25 traces, uploaded to S3 the moment it completes and
   skipped on restart (an interrupted job loses one shard of work, not the
   run) — then merged into one `layer_<n>.npz` + `meta.json` per corpus.
3. **train_sae.py** — TopK SAE, ~16k latents, per layer; reports FVU and
   dead-latent rate.
4. **interpret.py** — top-activating spans per latent.
5. **post_filter.py** — labels enter ONLY here: episode-level
   per-trace-mean activations (per-token rows would leak the episode
   label), an L1 logistic on SAE features fit on the OPT split only,
   evaluated on VAL under the §12.14 bar (recall ≥ 0.30, precision ≥ 0.90,
   pass false-flag ≤ 0.03). A linear probe on the same activations is the
   baseline the SAE must beat.

## Status

Draft branch `benfeuer/mochi-loop-judge-sae` (no PR; draft-only if opened).
Extraction and training job names go to the coordinator before submission.
Background: marin-logbooks#103 and the lane's DESIGN §12.18.
