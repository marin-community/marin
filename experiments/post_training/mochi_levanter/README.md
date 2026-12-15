# Mochi on Levanter and vLLM

Use [Mochi RL](../mochi_rl.py) for mixed training or [qualification](qualification.py)
for matched single-turn Snowball runs with held-out EvalLite. Levanter trains the
policy and publishes weights to separate compiled vLLM engines. See the
[migration tracker](https://github.com/marin-community/marin/issues/13305) for the comparison with Megatron.

| Racks | GB200 hosts × 4 GPUs | Levanter | vLLM |
| --- | --- | --- | --- |
| 1 | 16 | 48 GPUs, CP16, EP3 | 1 × 16 GPUs |
| 3 | 48 | 64 GPUs, CP16, EP4 | 8 × 16 GPUs |
| 10 | 160 | 64 GPUs, CP16, EP4 | 36 × 16 GPUs |

Each engine uses TP1, PP1 and DP16 with EP16. Keep CUDA graphs and compilation enabled.
By default these runs use FlashInfer with prefix caching and speculative decoding off.
Each prompt group contains eight samples. The 262,144-token window
includes the prompt, tool results and all turns. One and three racks allow 16,384 new tokens
per turn. Ten racks allow 49,152. Check `rollout/full_context_rows`
before interpreting a run as a long-context benchmark. Packing several shorter trajectories
into a row changes the attention workload.

## Inputs and runtime

Use a clean checkout containing the selected preset and record the commit before
submitting. Iris bundles the working tree.
Use Python 3.12 and uv 0.13.5. The [worker bootstrap](../../../vendor/skyrl/cloud/iris/setup_task_runtime.sh)
installs the [learner](../../../uv.lock) and [SkyRL](../../../vendor/skyrl/uv.lock) environments
from their respective locks.

[Levanter](initialization.py) reads the native Hero SFT step 400407 checkpoint in
`marin-us-east-02a`. [vLLM](../mochi_assets.py) loads the corresponding BF16 export
`step-400407/2af3f828aa-cpu-a1` in `marin-us-east-08a`. The tokenizer is
`marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`.
Both paths use seed `20261020` and the held-out `eval-lite` panel.

## Mixed training

```bash
uv run --frozen python -m experiments.post_training.mochi_rl --preset train-long-levanter --version dev --plan
uv run --frozen python -m experiments.post_training.mochi_rl --preset train-long-levanter-3rack --version dev --plan
uv run --frozen python -m experiments.post_training.mochi_rl --preset train-long-levanter-10rack --version dev --plan
```

All three presets use the [Big Mochi lock](../task_sets/big-mochi.lock.json).
The locked selection excludes Goedel and held-out Polaris tasks.
On one or three racks each update takes 32 prompt groups, with six from CalibForge,
eight from Polaris, five each from calendar, IFEval and Reasoning Gym, and three from
STEM MCQA. Ten racks quadruple each quota to 128 groups per update. The presets
run 200 updates, giving 6,400 groups on one or three racks and 25,600 on ten.

The ten-rack preset trains on complete groups in commit order within each family.
It permits 512 outstanding groups across four batches. Generation has room for 128 groups
of eight responses. Every eight completions free capacity for another prompt, even when
the responses belong to different groups. A group can train up to eight updates after
dispatch. The learner uses the top eight behavior candidates for score centering.

EvalLite runs before training and every ten updates. During evaluation the learner
holds the policy fixed and stops dispatching new training groups. Active training
requests can finish alongside EvalLite on the same workers. Compare
`rollout/in_flight_groups_at_eval`, `timing/eval_drain` and total evaluation time
to check for contention. Set `--set trainer.overlap_eval_with_rollouts=false` to
drain all training requests first.

All three layouts save native checkpoints every five updates and at training end.
During training, durable run output holds the latest two complete checkpoints
under `checkpoints/`. A successful run retains the latest one.
After the old driver stops, repeat the original launch with the same checkout,
version, inputs, settings, layout and login. Check that the new attempt loads the
step in `latest_ckpt_global_step.txt`, restores the rollout ledger and publishes
that policy version before training. In-flight prompts may regenerate. A normal
retry needs no `--resume`.

HF export is off by default. Use `--export latest --mini-during-run` for Mini-lite
checkpoint scoring during training and full Mini on the final export. The CPU
converter requests 448 GiB of RAM to read a full expert bank and write HF shards.
See [RL experiments](../../../docs/recipes/rl-experiments.md) for scoring credentials, checkpoint settings and retries.

The checkpoint can commit before EvalLite finishes. A retry from step 200 runs
EvalLite again on the restored policy and exits without another optimizer update.
An uninterrupted run scores step 200 once.

Set `DAYTONA_RL_API_KEY` for CalibForge and `WANDB_API_KEY` for logging in the
[job secrets directory](../../../docs/tutorials/installation.md#credentials-for-iris-jobs).
To submit, replace `--plan` with `--run` and choose a fresh version.

## Single-turn qualification

Check that the plan resolves `snowball-100k` and `eval-lite` at `2026.11.25.1`.
Start with the two-update, one-rack job below.

Use Bash, [Iris hub access](../../../lib/iris/OPS.md), permission for privileged sandbox
graders and a job identity that can read and list the inputs in both buckets and write
the temporary run in 08a. The single-turn preset needs no Daytona key. The helper runs
the plan on a regional CPU coordinator so the data checks use the job's credentials.
`plan` stops there. `run` repeats preflight before requesting GPUs.

```bash
uv run --frozen iris --cluster=marin login
git status --short
git rev-parse HEAD

version="$(date -u +%Y.%m.%d).1"  # Pick an unused YYYY.MM.DD.N
backend=levanter
mochi_job() {
  local action=$1 racks=$2 module=$3
  shift 3
  local name="mochi-${module}-${action}-$(date -u +%m%d-%H%M%S)-$RANDOM"
  local -a capacity=()
  case "$action" in
    plan) ;;
    run) capacity=(--reserve "$((16 * racks)):GB200x4") ;;
    *) return 2 ;;
  esac
  local -a args=(--version "$version")
  if [[ $module == qualification ]]; then
    args+=(--backend "$backend" --racks "$racks")
  fi
  uv run --frozen iris --config lib/iris/config/marin.yaml job run \
    --no-wait --enable-extra-resources --target-cluster cw-us-east-08a "${capacity[@]}" \
    --priority batch --max-retries 0 --timeout 25200 --job-name "$name" \
    --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB --extra cpu \
    --tracking-category rl --tracking-gh-issue https://github.com/marin-community/marin/issues/13305 \
    --description "Mochi Levanter $module $action on $racks rack(s) $*" \
    -e MARIN_PREFIX s3://marin-us-east-08a/marin/tmp/ttl=7d -e GIT_COMMIT "$(git rev-parse HEAD)" \
    -- bash -ec '
      action=$1
      shift
      python -m "$@"
      if [[ $action == run ]]; then exec python -m "$@" --run; fi
    ' bash "$action" "experiments.post_training.mochi_levanter.$module" "${args[@]}" "$@"
}

mochi_job plan 1 qualification --updates 2 --rollouts synchronous
```

Check the coordinator logs for the resolved inputs and run version. Confirm the layout and output prefix.
Use an unused version for each new experiment and keep it unchanged from plan to run.
`--reserve` filters placement by availability. It does not hold GPUs.
The GPU child has a two-hour limit for two updates and six hours for longer runs.
`--max-retries 0` disables coordinator failure retries. Iris handles preemption separately.

```bash
mochi_job run 1 qualification --updates 2 --rollouts synchronous
```

Synchronous runs (the default) admit up to 32 groups of eight trajectories with zero
policy lag. Pipelined runs admit up to 128 groups of eight while training and allow
three updates of lag.
`--score-top-k 8` requests behavior candidates for score centering. It leaves the
sampling distribution unchanged. Omit it for the control. Choose one configuration,
plan it, then repeat with `run` in place of `plan` after checking the output.

```bash
mochi_job plan 1 qualification --updates 10 --rollouts synchronous
mochi_job plan 3 qualification --updates 20 --rollouts pipelined
mochi_job plan 3 qualification --updates 20 --rollouts pipelined --score-top-k 8
```

### Compare training backends

For a matched control, run the same qualification command with `backend=megatron`.
Use separate run versions and keep the number of updates, rack count, rollout mode
and sampling settings fixed. Both attempts must record the same installed vLLM
version and use the same `VLLM_*` settings. Omit DSpark and score centering for
this comparison.

```bash
backend=megatron mochi_job plan 1 qualification --updates 10 --rollouts synchronous

# Once both jobs have succeeded, pass their versioned output roots.
uv run --frozen python -m experiments.post_training.mochi_levanter.learning_curves \
  --megatron "$megatron_root" --levanter "$levanter_root"
```

The comparison checks the recorded protocol and matches held-out tasks across
both starting and ending panels. It reports changes from each arm's own baseline.
Check the number of matched tasks and the uncertainty interval before interpreting
a difference in gain. The training reward series uses different prompts.

### Experimental inference configurations

Use separate versions for these Levanter probes. The one-rack draft test keeps
the policy and batch fixed. It uses the frozen two-layer DSpark draft from the
[Mochi preset](../mochi_rl.py) with the requested number of tokens per round.
Omit `--dspark-tokens` to disable speculative decoding. Check that
the resolved draft manifest matches the preset, the draft stays frozen and the
target policy still publishes and verifies after each update. Check routed
experts and rollout scores on accepted and corrected tokens before comparing
learning. The four-rack plan uses 64 learner and 192 inference GPUs with the
same full-batch admission window as three racks. It is a layout check only.
Measure continuous dispatch before scaling out inference.

```bash
mochi_job plan 1 qualification --updates 2 --rollouts synchronous --dspark-tokens 2
mochi_job plan 4 qualification --updates 20 --rollouts pipelined
```

## Monitor and verify

```bash
root=/USER/COORDINATOR  # From the Iris submission
uv run --frozen iris --cluster=marin job logs "$root"
uv run --frozen iris --cluster=marin job list --prefix "$root"
child="$root/GPU_CHILD"  # From the job list
uv run --frozen iris --cluster=marin job describe "$child"
uv run --frozen iris --cluster=marin job logs "$child" -f
```

Save the coordinator and child IDs, `resolved-launch.yaml`, attempt ID and `terminal.json`.
The run uses the console and SkyRL records under the resolved export root. Check both
jobs succeeded and the records cover the final update and evaluation. Eval Lite samples
one answer per held-out prompt at steps 0 and 2 for the smoke, 0/5/10 for ten updates
and 0/10/20 for twenty. Small score differences can come from sampling.

- **Placement and startup.** Check that all hosts join and each role group fits its NVLink
  domain. On a storage 403, check both input buckets and directory metadata access.
  For a collective failure, find the first failing rank and check its loaded NCCL version
  and the patched PJRT wheel before retrying.
- **Training.** Require advancing `policy/step`, positive `policy/trained_tokens`, finite
  loss and gradient norm, zero `policy/dropped` and `policy/router_replay/hit_fraction`
  of 1 for captured routes. Check `rollout/token_age_max` against the selected lag.
  Inspect `async/rejected_count/stale` and `async/rejected_count/missing_behavior_topk`.
- **Publication.** SkyRL pauses generation, installs expert blocks, replays the transfer
  to compare installed bytes and resumes generation. Check `timing/sync_weights` for
  the full operation, `timing/expert_block_sync/install_seconds` for installation and
  `timing/verify_seconds` for verification. A failed comparison invalidates the update.
- **Throughput.** Compare `policy/nonpadding` over `policy/update_seconds` with the
  145,000 input tokens/s learner target only on a matched 64-GPU full-context replay.
  For online training, include rollout waits and sync. Inspect `timing/wait_for_generation_buffer`
  alongside `vllm/median_running_reqs`, `vllm/median_waiting_reqs` and `policy/compile_seconds`.

## Check the full-context learner target

Run the checker on a downloaded [benchmark](benchmark.py) `results.json` from the
[pinned capture](check_throughput.py). For older results without `gpu_variant`,
verify the launch requested GB200s and add `--gpu-variant GB200`.

```bash
uv run --frozen python -m experiments.post_training.mochi_levanter.check_throughput results.json
```

The checker verifies every update, then divides total nonpadding input tokens
by total synchronized update seconds starting at update 2. It excludes a profiled
final update, input staging and compilation. Compare runs with the same `top_k`.
Exit code 0 means at least 145,000 input tokens/s, 1 means below target and 2
means the receipt cannot qualify.

## Measure online learner duty

For the 20-update qualification, use `read_attempt_metrics(export_root, attempt_id)`
as in [learning_curves.py](learning_curves.py). Require all 19 rows for steps 2–20.
Check `metric_attempt_ids` for values inherited from an earlier attempt. Sum each
timer over the same steps.
Keep rollout waits, compilation after step 1 and weight sync in the denominator.
The qualification presets drain active rollouts inside the evaluation timer.
Report both windows to measure the cost of waiting. For the mixed presets also
report end-to-end wall time, since EvalLite shares capacity with active rollouts.

- **Excluding evaluation** uses `timing/step` minus `timing/step_wall/evaluation`.
- **Including rollout drain** adds back `timing/eval_drain` on evaluation steps.
  Require this timer at steps 10 and 20. Both windows exclude startup,
  gaps between steps and teardown.

Divide total `policy/update_seconds` by each window for duty. For trained tokens per
GPU-hour, multiply total `policy/trained_tokens` by 3,600 and divide by the window
in seconds and the combined learner and inference GPU count. Report total job
GPU-hours separately. Check `policy/nonpadding` per update second at a matched
length mix. Compare held-out gains to check that higher duty preserves learning quality.

See the [timing audit](https://github.com/marin-community/marin-logbooks/issues/140#issuecomment-7700351203)
for the three-rack control and top-8 runs and the
[paired evaluation](https://github.com/marin-community/marin-logbooks/blob/4dc385ea565787b813b2a417d52cf345051b6f06/logbooks/140-mochi-levanter/notebook.md#L328)
for the learning comparison. The [serving test](https://github.com/marin-community/marin-logbooks/issues/140#issuecomment-7700650196)
and [DSpark sweep](https://github.com/marin-community/marin-logbooks/issues/140#issuecomment-7693978059)
measure inference separately.

## Check recovery separately

Qualification disables checkpointing, resume and HF export. Use the dedicated
[restart probe](restart.py) on one rack with a fresh version. It uses rolling admission
and no held-out evaluation.

```bash
mochi_job plan 1 launch --mode restart
# After checking the plan
mochi_job run 1 launch --mode restart
```

Wait for the first attempt to terminate with `RestartInjected`. Require
`restart-1.json` and `latest_ckpt_global_step.txt` at 1 under the resolved checkpoint
root. For any other failure, diagnose it before proceeding. Run
`mochi_job run 1 launch --mode restart` once more with the **same version, prefix,
source and runtime** and a new coordinator ID. The fresh driver checks the saved
state digest and rollout ledger before republishing step 1 and committing step 2.
Keep the sampling settings, seed and shuffle policy unchanged. The probe rejects
a changed retry queue or a different admission decision for a saved group.
Require success, `restart-2.json` referencing the first attempt and the marker at 2.
In-flight prompts may regenerate. Preserve the receipts before temporary storage expires.

Each fresh attempt writes its own learner snapshot under
`global_step_N/policy/attempt-ID/step-N`. The latest marker and saved trainer state
identify the committed step and writer. If a write stops before commit, use a fresh
attempt ID to resume from the last committed step. Leave abandoned files alone.
The restart probe covers interruption after commit. Interrupted writes have CPU
coverage only. Start a new run when changing checkpoint layout.

## Multi-turn checks

The separate one-rack launcher runs two updates with checkpoints and no held-out evaluation.
The local tool workload uses ShellSim with networking disabled. It reserves 16 prompt groups
each for agentic and nonagentic tasks. Use a fresh version for each workload.

```bash
mochi_job plan 1 launch --mode smoke --workload local-tools
```

Use `agentic-balanced` for the mixed Daytona preset or `agentic-rolling` for rolling
admission without per-update quotas. Both require the `DAYTONA_RL_API_KEY` job secret.
Before interpreting rewards, check that tool observations are masked and the learner
reports actions from later turns. Keep the single-turn baseline separate.

## Integration and review

This branch combines the training and measurement paths for
[#13305](https://github.com/marin-community/marin/issues/13305). Review changes in
the linked contributions. Keep pooled routing until the shared overflow candidate
passes the [multi-update gradient comparison](https://github.com/marin-community/marin-logbooks/blob/c21561401d6d3a9ea4b9b7fbcf7293006ea2bb3a/logbooks/140-mochi-levanter/notebook.md#2026-12-14-1044-utc--single-combine-routing-variants).
Use the [research logbook](https://github.com/marin-community/marin-logbooks/issues/140)
for frozen sources, unsuccessful configurations and inference measurements.

| Component | Review and tracking |
| --- | --- |
| Six-family selection and mix | [#13199](https://github.com/marin-community/marin/pull/13199) and [#13450](https://github.com/marin-community/marin/pull/13450) (merged) |
| Recorded expert routing | [#13368](https://github.com/marin-community/marin/pull/13368), merged |
| Scheduler pause and shutdown | [#13316](https://github.com/marin-community/marin/pull/13316), merged |
| Attention halos and deterministic backward | [#13277](https://github.com/marin-community/marin/pull/13277) and [#13407](https://github.com/marin-community/marin/pull/13407) |
| Shared overflow candidate | [#13408](https://github.com/marin-community/marin/pull/13408) on [#12771](https://github.com/marin-community/marin/pull/12771) and [#13421](https://github.com/marin-community/marin/pull/13421) on #13408, tracked in [#13308](https://github.com/marin-community/marin/issues/13308) |
| Packed replay, PPO and score centering | [#13401](https://github.com/marin-community/marin/pull/13401), [#13400](https://github.com/marin-community/marin/pull/13400) and [#13402](https://github.com/marin-community/marin/pull/13402) |
| Context-sharded learner | [#13410](https://github.com/marin-community/marin/pull/13410) |
| RunAI checkpoint credentials | [#13411](https://github.com/marin-community/marin/pull/13411) |
| Megatron replay padding | [#13409](https://github.com/marin-community/marin/pull/13409) |
| Optimizer settings | [#13404](https://github.com/marin-community/marin/pull/13404) |
| Publication safety | [#13403](https://github.com/marin-community/marin/pull/13403) |
| Publication and byte verification | [#13406](https://github.com/marin-community/marin/pull/13406) and verification metrics [#13439](https://github.com/marin-community/marin/pull/13439) (merged) |
| SkyRL telemetry and Grafana | [#13405](https://github.com/marin-community/marin/pull/13405) and [#13399](https://github.com/marin-community/marin/pull/13399) |
| Distributed trainer and native checkpoints | [#13412](https://github.com/marin-community/marin/pull/13412) |
| Trainer comparison and local tool checks | [#13413](https://github.com/marin-community/marin/pull/13413) |
| Recovery qualification | [#13414](https://github.com/marin-community/marin/pull/13414), tracked in [#13311](https://github.com/marin-community/marin/issues/13311) |
