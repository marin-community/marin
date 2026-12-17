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

Tag the launch `ci-testing`, and add `--tracking-gh-issue <owner>/<repo>#<n>` when the run has an associated issue.
See [job tags](../use-iris/references/job-tags.md) for the tracking flags.

Launch (TPU):
```bash
uv run iris --config=lib/iris/config/marin.yaml \
  job run --memory=16G --disk=16G --cpu=1 --extra=tpu \
  --tracking-category ci-testing \
  -- python -m experiments.ferries.canary_ferry
```

Launch (GPU / CoreWeave):
```bash
uv run iris --cluster=cw-us-east-02a \
  job run --memory=16G --disk=16G --cpu=1 --extra=cpu \
  --tracking-category ci-testing \
  -e MARIN_PREFIX s3://marin-us-east-02a/marin \
  -e CANARY_ACCELERATOR gpu \
  -- python -m experiments.ferries.canary_ferry
```

If canary fails: triage and identify root cause, only then open a focused PR if a canary script/config change is necessary, relaunch and monitor to terminal state.

#### Canary profiling triage
- The full `profile_summary.json` is in the workflow logs (default params: `--warmup-steps 5`, `--breakdown-mode exclusive_per_track`, `--hot-op-limit 25`). The step summary has pointers to the raw trace artifact and W&B run.
- The log summary is ephemeral and not published. To re-analyze with different parameters, fetch the raw trace via `--run-target` — see `.agents/skills/profile-training/SKILL.md`.
- If the canary failed early, the profile may only cover warmup steps — check `step_time.all_steps.count` before drawing conclusions from steady-state stats.
- `exclusive_per_track` (the default) can hide device stalls that overlap across tracks. Use `exclusive_global` when investigating stall-heavy profiles.

## Validation checklist

- The canary configuration is unchanged unless a concrete failure requires a fix.
- The run issue records launch metadata and the terminal result.
- Monitoring continued until terminal state.
