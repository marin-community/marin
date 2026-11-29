# Mochi learning rate and step count

This subset of [#12103](https://github.com/marin-community/marin/issues/12103)
uses the recorded `.715` round in `control715.yaml`, copied from its launch
plan. The initializer is the exp3-v5-bankadam export at step 2100, rather than
the hero SFT 400407 export. MuonH and Adam have independent learning rates.
The original L3/L10 arms hold Adam fixed and measure MuonH-rate changes.
The additional L3r/L10r arms scale both base rates by 3 or 10, preserving
the control's optimizer-group ratios.

The control source is Marin `8a9c698f6326db7c2799bad221a5c1768cd1e2b0`;
the recorded launch plan SHA-256 is
`1d8751db06e67eecb72d2b98c70f57fb6bf152219e5693e5b62332b8c7ee2d3f`.
The reused training pool is `.709`, pinned by its manifest SHA-256 in the
launcher. No current catalog reload chooses new training rows for these arms.

| Arm | MuonH LR | Adam LR | Updates |
| --- | --- | --- | --- |
| `.715` control | 1e-5 | 2.307692307692308e-6 | 50 |
| `lr-s-150` | 1e-5 | 2.307692307692308e-6 | 150 |
| `lr-3e-5` | 3e-5 | 2.307692307692308e-6 | 50 |
| `lr-1e-4` | 1e-4 | 2.307692307692308e-6 | 50 |
| `lr-3e-5-ratio` (L3r) | 3e-5 | 6.923076923076923e-6 | 50 |
| `lr-1e-4-ratio` (L10r) | 1e-4 | 2.307692307692308e-5 | 50 |

The native optimizer routes `output_layer`/`output_proj`/`lm_head` to AdamH,
which uses the MuonH base rate. Embeddings, routers, short convolutions,
attention gates and ordinary scalar/vector parameters use the Adam base rate.
Matrix groups, including matrix-valued norm projections, use MuonH. The control
has no separate group LR multipliers. Preserve this routing and record the
resolved rates from each run's consumed config; planning documents alone are
not evidence of the runtime values.

Prepare `validation_pool(version)` through a regional Iris CPU coordinator.
It copies every `.715` training parquet byte-for-byte and samples 200 rows
uniformly without replacement across the full population, using the control
curriculum seed. The validation rows remain in training. The manifest records
their identities, seed, source pool, source manifest hash and global indices.
All five arms reuse this one frozen cohort. `.715` has no validation curve:
compare it through training reward and Micro210; compare validation curves
between the new arms.

Run the artifact main without `--run` before submission:

```bash
uv run python -m experiments.post_training.long_loop.mochi_lr_steps \
  --arm lr-s-150 --version YYYY.MM.DD.NNN \
  --validation-pool s3://marin-us-east-08a/PUBLISHED-COHORT \
  --validation-output /tmp/mochi-lr-validation
```

The shared protocol validates every 50 updates and retains the control's
five-update checkpoint cadence, which includes 50, 100 and 150. It selects the
best coverage-qualified validation result and evaluates distinct best and final
policies through frozen Micro210. Step-count Arm S also requests HF exports
and protects native checkpoints at 50 and 100 until their evaluations are
recorded. At terminal selection, the best-policy evaluation supplies the
step-50 replicate when step 50 is best. Otherwise register one canonical
standalone Micro210 of step 50. This measures rollout/async variance under a shared seed without
evaluating the same checkpoint twice.
Keep final native checkpoints for the regional read-only update-magnitude
measurement. No campaign retention stage deletes these native inputs.

Before `--run`, register the exact root with the coordinator and provide a
fresh `--snapshot-reference-registry`. The standard purge gate and actual-agent
preflight execute before GPU allocation. Keep compilation and CUDA graphs
enabled. The data sweep is paused; this entry point launches only the five
named LR/step arms. L3r takes the first free training slot, then L10r, then
the registered `.734` recovery. Existing jobs keep their submitted recipes. Results remain in [logbooks #91](https://github.com/marin-community/marin-logbooks/issues/91).

Record each step's raw reward and diagnostics from its own training metrics:
`policy/ppo_clip_ratio`, `policy/log_ratio_*`, `policy/mismatch/*`, and
`policy/policy_entropy`. Validation is measured at the declared checkpoints,
with raw-score best selection and the control's coverage eligibility rule.
Training/inference mismatch KL is distinct from KL to the initializer; report
the latter as unavailable when it is not logged. After each final checkpoint,
run the update-magnitude tool's initializer-to-final pair in an interactive CPU
job on 08a and report both stage and per-update relative movement.
