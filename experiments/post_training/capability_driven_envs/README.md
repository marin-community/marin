# Capability-driven environments

This directory runs Taskforge over capability-driven task proposals: each proposal becomes a verified RL task
(accepted, abandoned, or held) under the library defaults and a policy overlay. `launch.py` submits one Iris job per
range of proposal-key buckets, each running `taskforge.driver run`; everything else (authoring, validation, review,
confirmation, caching, checkpoints, resume) lives in `lib/taskforge`. Pipeline behavior, policy settings, outputs, and
`report` are documented in the [Taskforge README](../../../lib/taskforge/README.md).

## Launch

From the repository root, with the policy overlay already on S3:

```bash
uv run --frozen experiments/post_training/capability_driven_envs/launch.py \
  --proposals s3://<bucket>/<proposals>/sample.json --ranks "$(seq -s, 0 31 | sed 's/,$//')" \
  --output s3://<bucket>/<root>/out --policy s3://<bucket>/<root>/policy.json --job-prefix <prefix> \
  --drivers 7 --concurrency 4 --cpu 8 --memory 32GB --disk 100GB --glm-relay-job /<user>/<relay-job>
```

- `--drivers N` partitions the 4096 buckets evenly; `--driver-range a:b` launches only that half-open range of driver
  indices. To replace drivers 24–31 of a 32-driver fleet with 16 drivers, cancel them and launch
  `--drivers 64 --driver-range 48:64` under a new job prefix: the same `3072:4096` bucket span, with no other driver,
  output path, or resume behavior changed.
- Each job is `/<user>/<prefix>-<driver-index>` on `--target-cluster` (default `cw-rno2a`), with `--max-retries 3`,
  `--sync-package marin-taskforge`, and `OMP_NUM_THREADS`, `RAYON_NUM_THREADS`, `CARGO_BUILD_JOBS`, and
  `CMAKE_BUILD_PARALLEL_LEVEL` pinned to `--cpu`.
- `--resume-held` is forwarded to the drivers only when given; use it under a new job prefix after an infrastructure
  outage.
- Exactly one of `--glm-relay-job` (an Iris relay job) or `--glm-base-url` (a direct `/v1` endpoint) names the model
  gateway and is forwarded as an explicit CLI flag to every driver.

## Environment

Export in the launching shell: `CW_KEY_ID`, `CW_KEY_SECRET` (your personal CoreWeave storage key), `GLM_API_KEY`, and
`PARALLEL_API_KEY` (optional, enables author web tools). Secrets are forwarded to Iris by reference
(`--secret NAME env:NAME`), never as literal values on the command line.

## Exit codes

Each driver runs every proposal in a `one` child process and logs `OUTCOME <label> exit=<code> proposal=<path>` for
every failed nonzero child exit (a live driver re-parks exit 75 silently up to `decision_model.max_deferrals`, default
3, times before logging `OUTCOME deferred exit=75` and failing). `uv run --frozen python -m taskforge.driver --help`
prints the same list.

| code | meaning | what to do |
|---:|---|---|
| 3 | another writer owns the root | nothing |
| 4 | the root has an unsupported state format | rerun at a fresh output prefix (no migration ships in this repository) |
| 5 | the root's state is corrupt | move the root aside, then rerun |
| 75 | held until the decision model answers again | nothing up to `decision_model.max_deferrals` (default 3): a live `run` driver silently re-parks exit 75 and relaunches with `--resume-held` once `/systemone/health` is healthy (and a restarted shard without `--resume-held` re-defers published `awaits="decision_model"` roots into the same park); after `max_deferrals` is exhausted, the next exit 75 logs `OUTCOME deferred exit=75` and fails the job so operators relaunch once Clef recovers |
| 143 | SIGTERM ended the driver, or the child's driver died (a crash) | relaunch the same manifest, partition, and output root: it reopens each unfinished root's fenced `state.json` and reuses cached paid effects (pass `--resume-held` to retry non-deferred `HELD` roots) |

The driver job fails when any child exits with a code other than 0 or 3, or when exit 75 exceeds
`decision_model.max_deferrals` (default 3) for a proposal. SIGTERM makes a started driver exit 143
immediately (as PID 1 it misses a signal delivered during startup imports), and its children follow it via the parent
lifeline pipe; exit 143 alone guarantees neither an Iris retry nor a particular budget, and sandbox pods are cleaned up
asynchronously.

Output roots follow the format fence and rollout rule in the
[Taskforge README](../../../lib/taskforge/README.md): a root in an unsupported state format exits 4 untouched, and a
root written by this driver is never launched by an earlier one. No state migration ships in this repository, so an
exit-4 root, like a driver rollback, requires a fresh `--output` prefix.
