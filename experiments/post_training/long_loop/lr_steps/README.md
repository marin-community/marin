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
| `lr-3e-5-ratio` (L3r-250) | 3e-5 | 6.923076923076923e-6 | 250 |
| `lr-1e-4-ratio` (L10r) | 1e-4 | 2.307692307692308e-5 | 50 |
| `lr-1e-4-ratio-stale1` | 1e-4 | 2.307692307692308e-5 | 50 |
| `lr-3e-5-ratio-scale2` | 3e-5 | 6.923076923076923e-6 | 50 |
| `lr-3e-5-ratio-scale4` | 3e-5 | 6.923076923076923e-6 | 50 |
| `lr-3e-5-ratio-shape1` | 3e-5 | 6.923076923076923e-6 | 50 |

The shaped `shape1` arm repeats the L3r protocol truncated to 50 steps on
the same old pool, and additionally sets
`trainer.algorithm.rloo_clamp_all_fail_positive_advantage`, widens the
shaping loop detector to `max_period_tokens` 512 / `tail_tokens` 4096, and
charges the outcome-gated `loop.penalty` 1.0 and `non_termination.penalty`
1.0 (jointly capped at −1.0 per trajectory; passing trajectories are never
charged). Measured on the archived validation traces: 98/452 failed finals
(21.7%) at 0 pass false positives. Its landing commit is on
`benfeuer/long-loop-prototype`; see the loop-detector design in
`~/Documents/experiments/active/mochi-loop-detector-replay/DESIGN-s1-extension.md`.
Submission is coordinator-gated with the standard 15% 08a storage guard.

The sampling-scale arms increase both prompt batch and group size: scale2 is
128 prompts × 16 samples (2,048 trajectories per update); scale4 is
256 × 32 (8,192), respectively 4× and 16× the 64 × 8 control. The prompt
minibatch scales with the prompt batch so one batch remains one optimizer
update; microbatch size stays one. They retain L3r's staleness3, step0 anchor,
validation25 and EMA5 on the same in-training subset, for50 steps. Both use
PP24 and repaired image867. The trainer streams host-resident inputs when the
1F1B scheduler pulls each microbatch. Its qualification reserves distinct
legal-max input payloads for a conservative PP-size-plus-one window, including
one transient staging slot, beside the activation guard. It retains full
48-layer replay routes and TIS weights, the 131072/98304 limits, captured routes
and 10% GPU headroom requirement. Each scale's timing and guard verdict is
saved before starting a larger case. Actual full minibatch host peaks and
2048/8192-update times remain measured separately. Trainer and rollout probes
use interactive priority and write no checkpoint.

The staleness-1 arm repeats L10r's learning rates and frozen training inputs
with a maximum rollout staleness of one completed policy update. It validates
every 25 updates, retaining L10r's EMA1 selection and no step-0 evaluation;
prompt-exposure history is recorded for subsequent paired analysis. These
evaluation differences are explicit protocol changes. It uses the qualified
PP24/CP4 layout and enabled legal-max sizing guard below. The arm tests whether
reducing off-policy lag avoids the mismatch-KL surge and reward collapse seen
in L10r. Clear policy degradation permits early termination, followed by the
best available committed export and full Micro210; no training resume.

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
All LR/step arms reuse this one frozen cohort. `.715` has no validation curve:
compare it through training reward and Micro210; compare validation curves
between the new arms.

Run the artifact main without `--run` before submission:

```bash
uv run python -m experiments.post_training.long_loop.mochi_lr_steps \
  --arm lr-s-150 --version YYYY.MM.DD.NNN \
  --validation-pool s3://marin-us-east-08a/PUBLISHED-COHORT \
  --validation-output /tmp/mochi-lr-validation
```

L3r-250 validates before training at step 0 and every 25 updates thereafter,
using EMA window 5 for coverage-qualified best-checkpoint selection. It records
separate unseen-so-far and already-trained validation reward, coverage and task
IDs. Exposure uses stable source/task identity and completed optimizer steps,
with history saved in native trainer state; validation rows remain in training.
The step-50 comparison includes an extra step-25 eval_drain versus L3. The other arms validate every 50 updates.
All arms retain the control's
five-update checkpoint cadence, which includes 50, 100 and 150. It selects the
best coverage-qualified validation result and evaluates distinct best and final
policies through frozen Micro210. Step-count Arm S also requests HF exports
and protects native checkpoints at 50 and 100 until their evaluations are
recorded. At terminal selection, the best-policy evaluation supplies the
step-50 replicate when step 50 is best. Otherwise register one canonical
standalone Micro210 of step 50. This measures rollout/async variance under a shared seed without
evaluating the same checkpoint twice.
For an authorized recovery, use a fresh version and pass `--native-checkpoint`
with the committed `global_step_N` directory. This restores optimizer,
scheduler, RNG, data order, rollout state and prompt-exposure history through
the native resume contract. Pass `--resume-elapsed` with the seconds consumed
before that checkpoint. The new allocation retains the remaining budget, so
its absolute deadline moves by the downtime between the checkpoint and the
recovery start. Preserve the prior best-checkpoint and validation-selection
metadata in the new checkpoint root before submission.
L3r-250 extends the queued `.735` arm; it does not add a separate fifty-step
L3r. Its objective is validation reward on the frozen training-pool cohort.
It pins native step 50 explicitly for export and the matched-window drift
measurement, while retaining best and recent/final native checkpoints. Register and run an early standalone export/Micro210 once native step 50 commits.
Name the early canonical evaluation `mochi-lr-steps/lr-3e-5-ratio/micro210-step-50-early`
with version `2026.11.29.735`. The terminal graph verifies its model manifest,
tokenizer, frozen policy, route, serving profile and full-cohort identity before
reusing and preserving the committed result. A partial early attempt blocks
reuse until resolved; an absent early attempt uses the terminal evaluator.
At terminal selection, reuse that result for step 50 and evaluate best validation
and final 250; coincident selections reuse the completed evaluation. Step-50
conversion uses the original launch geometry through `--recover-step 50`.
Its trajectory archive retains the control's per-step sample and 64 MiB bound,
with a run-wide budget for all training steps and validation checkpoints
(16.375 GiB), rather than exhausting the control's 512 MiB budget mid-run.
The step-50 HF export remains after the native pin can be released once its
evaluation and drift are recorded. Do not delete the pending native input.

The 250-step launch is held until its host-memory plan is qualified. The
observed S/L3 growth does not justify carrying the 813 GiB request unchanged
without a tested, landed and verified fix or cap for dying sandbox/process
cgroups. S ended early after full step 116, with final committed step 115 and best validation
step 100, because the cgroup leak would cross its host limit. L10 failed with a
CUDA OOM after step 32; native step 30 is evaluated without resuming training.
The landed cgroup implementation passed the ARM retained-cache qualification
before L3r-250 was submitted.

L10r alone enables
`trainer.policy.megatron_config.transformer_config_kwargs.grug_checkpoint_cpu_offload`.
This maintained Grug option stores non-final pipeline stages' checkpoint inputs
in pinned host memory, including the embedding stage where L10 exhausted GPU
memory. It preserves the training hyperparameters and changes activation memory
placement. Record the operational difference from L10 and monitor GPU headroom,
pinned host memory and update time from the first steps. Host memory remains
813 GiB; the offload adds host pressure and device transfer time.

The matched `.715`/S/L3/L10/L3r cohort inherited missing LOCAL image-preparation
tools in its September task-image pin. Failed math_tir starts are masked out of
the loss and RLOO baseline. Those submitted arms keep their runtime for the
matched comparison. Future submissions use the qualified November multi-arch
task image and check `bwrap`, `skopeo` and `umoci` before starting Ray whenever
LOCAL is enabled. Qualify a cold OCI image sandbox on both CPU architectures
when repinning; mutable `latest` is not an architecture or Python-version
contract. See [runtime issue #12489](https://github.com/marin-community/marin/issues/12489).

Keep final native checkpoints for the regional read-only update-magnitude
measurement. No campaign retention stage deletes these native inputs.

Before `--run`, register the exact root with the coordinator and provide a
fresh `--snapshot-reference-registry`. The standard purge gate and actual-agent
preflight execute before GPU allocation. Keep compilation and CUDA graphs
enabled. The data sweep is paused; this entry point launches only the five
named LR/step arms. Keep at most three training roots. After the fix passes qualification, launch
L3r-250 first, then L10r, then the registered `.734` recovery. Existing jobs keep
their submitted recipes. Results remain in [logbooks #91](https://github.com/marin-community/marin-logbooks/issues/91).

Record each step's raw reward and diagnostics from its own training metrics:
`policy/ppo_clip_ratio`, `policy/log_ratio_*`, `policy/mismatch/*`, and
`policy/policy_entropy`. Validation is measured at the declared checkpoints,
with the control's coverage eligibility rule; L3r-250 uses EMA-window5 selection.
Training/inference mismatch KL is distinct from KL to the initializer; report
the latter as unavailable when it is not logged. After each final checkpoint,
run the update-magnitude tool's initializer-to-final pair in an interactive CPU
job on 08a and report both stage and per-update relative movement.
