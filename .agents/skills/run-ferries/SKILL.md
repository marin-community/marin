---
name: run-ferries
description: Launch or monitor a Marin canary ferry only when explicitly requested.
---

# Ferries

Canary is the stable, low-cost training health check, implemented in
`experiments/ferries/canary_ferry.py`. Launch only when explicitly requested.
Follow the `use-iris` monitoring workflow through terminal status; never mutate
or restart a cluster without explicit permission. Keep the canary configuration
stable except when fixing a concrete reliability failure. Report major events
and record run details in the associated issue.

### Canary lane (steady-state run)
Launch the existing canary script as-is and monitor it. Get explicit requester approval before launch unless they explicitly waived it.

If the run has an issue, add [`--tracking-gh-issue <owner>/<repo>#<n>`](../use-iris/references/job-tags.md) before `--`.

The [Marin hub](../../../lib/iris/config/marin.yaml) has only CoreWeave peers.
For a GPU canary, explicitly override the script's TPU default and match the
target cluster to the S3 prefix.

```bash
uv run iris --cluster=marin \
  job run --enable-extra-resources --memory=16G --disk=16G --cpu=1 --extra=cpu \
  --target-cluster cw-us-east-02a --tracking-category ci-testing \
  --description "Run the GPU training canary" \
  -e MARIN_PREFIX s3://marin-us-east-02a/marin \
  -e CANARY_ACCELERATOR gpu \
  -- python -m experiments.ferries.canary_ferry
```

For a requested TPU canary, set `TPU_CONFIG` to a verified GCP cluster config
with TPU capacity and local data. Stop if unavailable. Do not substitute a GPU run.

```bash
uv run iris --config "$TPU_CONFIG" \
  job run --enable-extra-resources --memory=16G --disk=16G --cpu=1 --extra=tpu \
  --tracking-category ci-testing --description "Run the TPU training canary" \
  -- python -m experiments.ferries.canary_ferry
```

If the canary fails, identify the root cause. Open a focused PR only if a
script or configuration fix is necessary. Confirm authorization before
relaunching and monitor through terminal state.

#### Canary profiling triage
- If the run uploaded a W&B trace, use [profile-training](../profile-training/SKILL.md#ingest-to-structured-summary) with `--run-target` to generate `profile_summary.json`.
- If the canary failed early, the profile may only cover warmup steps — check `step_time.all_steps.count` before drawing conclusions from steady-state stats.
- `exclusive_per_track` (the default) can hide device stalls that overlap across tracks. Use `exclusive_global` when investigating stall-heavy profiles.

## Validation checklist

- The canary configuration is unchanged unless a concrete failure requires a fix.
- The run issue records launch metadata and the terminal result.
- Monitoring continued until terminal state.
