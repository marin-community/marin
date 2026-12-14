---
name: use-iris
description: Operate Iris jobs, tasks, clusters, and dev accelerators, including Zephyr monitoring and infrastructure troubleshooting. Domain skills own experiment recipes and production-run lifecycle.
---

# Use Iris

Read only the material needed for the request:

- Normal jobs, tasks, scheduling, auth, or CoreWeave: `lib/iris/OPS.md`.
- Job secrets (OpenBao `--secret-ref` and Rigging): `lib/iris/docs/secrets.md#openbao-secret-references`.
- Federation: `lib/iris/docs/federation.md`.
- Continuous job monitoring: [references/monitor-job.md](references/monitor-job.md).
- Zephyr pipeline babysitting: [references/monitor-zephyr.md](references/monitor-zephyr.md).
- Infrastructure faults: [references/troubleshooting.md](references/troubleshooting.md).
- Controller deploy or rollback: [references/controller-rollout.md](references/controller-rollout.md).
- Interactive GPU or TPU: [references/dev-accelerators.md](references/dev-accelerators.md).
- Stuck terminating CoreWeave pod: [references/stuck-pod.md](references/stuck-pod.md).
- Temporary task outputs: `lib/iris/docs/task-outputs.md`.
- Logs or measurements: use `query-finelog`.

Resolve cluster facts from `lib/iris/config/<cluster>.yaml`; do not copy live coordinates from memory.

When you submit a root job, tag it with `--tracking-category`, say what it does with `--description`, and pass the GitHub issue URL with `--tracking-gh-issue` when the job is for an issue; the categories are in [references/job-tags.md](references/job-tags.md).

Use `manage-hero-run` for production lineage, checkpoint retention, and recovery
decisions; `launch-rl` and `run-ferries` own their recipes. This skill supplies
execution operations without replacing those workflows' authorization or
stopping conditions. `query-finelog` owns telemetry queries and interpretation.

## Common reads

```bash
uv run iris --cluster=<cluster> job describe <job>
uv run iris --cluster=<cluster> task describe <task>
uv run iris --cluster=<cluster> task events <task>
uv run iris --cluster=<cluster> rpc controller list-backends
```

For a pending federated root, inspect all three parent-side views:

```bash
uv run iris --cluster=<parent> job list --prefix <root-job>
uv run iris --cluster=<parent> rpc controller list-peers
uv run iris --cluster=<parent> query \
  "SELECT job_id, peer_id, handoff_state FROM federated_jobs WHERE job_id='<root-job>'"
```

Only root jobs federate; their whole tree stays on the peer. Parent `job describe` is the liveness source, while forwarded logs may lag. CoreWeave tasks normally read regional S3 and GCP tasks read GCS.

## Job secrets

When running `iris job run` on CoreWeave, store credentials in OpenBao with `iris secret` and reference them with `--secret-behavior isolate --secret-ref` instead of forwarding local plaintext credentials:

```bash
uv run iris --cluster=marin secret login
uv run iris --cluster=marin secret put hf HF_TOKEN
uv run iris --cluster=marin secret list --keys

uv run iris --cluster=marin job run --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/hf \
  --secret-ref secret/tasks/teams/research/wandb \
  -- python app.py
```

Submitting with `--secret-ref` requires no `bao` CLI or `BAO_TOKEN` on the submitting machine. Non-sandbox child jobs inherit `secret_refs` server-side unless `SecretBehavior.ISOLATE` is set. For inference serving, pass explicit refs (`marin-serve --secret-ref secret/tasks/users/me/hf ...`) because inference isolates workers from ambient parent secrets. Legacy plaintext `--secret`, `EnvironmentSpec.secrets`, and ambient `RIGGING_SECRETS_DIR` forwarding require `IRIS_ENABLE_INSECURE_SECRET=1`; use them only for local runs, sandboxes, or non-Kubernetes backends. See `lib/iris/docs/secrets.md#openbao-secret-references`.

## Temporary outputs

Write bounded diagnostics to `$IRIS_OUTPUT_DIR`. Iris preserves that directory as one `outputs.tar.zst` archive per attempt without changing the command outcome when capture fails. Find the archive URI and its uploaded, empty, failed, or unavailable state with:

```bash
uv run iris --cluster=<cluster> attempt describe <task>:<attempt>
```

Use direct object-storage writes for large or durable outputs. See `lib/iris/docs/task-outputs.md` for retention, limits, and data-access boundaries.

## Boundaries

- Start read-only and name the evidence that distinguishes each cause.
- Never run `iris cluster restart` without explicit approval for the named cluster; it kills all workers and jobs.
- Treat a controller restart as a deployment and require an explicitly named target.
- Cancel, complete, fail, preempt, resubmit, or change Kubernetes state only when the request or selected reference authorizes that exact action.
- Avoid `kubectl describe pod` on task pods because it can print environment values.
