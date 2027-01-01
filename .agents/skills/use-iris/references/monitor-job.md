# Monitor an Iris job

Use [Zephyr monitoring](monitor-zephyr.md) for a Zephyr pipeline.

Start read-only monitoring with the canonical `/<user>/<job>` ID and cluster
or config path. Check an existing job immediately. After submission or recovery,
wait 120 seconds once, then check every 570 seconds. Keep one owner and one
`scratch/<timestamp>_monitoring_state.json` with the job ID, config, latest
signal and restart count.

```bash
uv run iris --config <config> job logs --since-seconds 900 <job>
uv run iris --config <config> job list --prefix <job>
uv run iris --config <config> job describe <job>
```

Confirm progress from live logs and, when present, W&B timestamps/steps and checkpoint movement. A controller `RUNNING` state, first loss, evaluation, or W&B link is not completion. A scheduler capacity wait is not a failure and does not authorize cluster changes.

Require current-thread authorization for any stop or resubmission. Before
canceling for recovery, record the exact resubmit command with `--no-wait`,
resource flags and [job tags](job-tags.md). Recheck the job state and ID.
Skip cancellation if the job has already terminated.

```bash
uv run iris --config <config> job cancel --exact <job>
<exact resubmit command>
```

Fix only a small obvious `NameError`, `ImportError`, `SyntaxError`, or `KeyError` with a clear file and line. Stop for OOM/HBM, distributed, data-loading, repeated, dead-node, or unclear failures. Never restart or recreate the cluster as job recovery.

Finish only after Iris reports success and expected W&B state, output, and final checkpoint metadata are present. Monitoring ownership ends at verified completion plus acknowledged next action, a requested stop/handoff, or an unrecoverable error.
