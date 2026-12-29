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

## Submission concurrency

- For each released experiment batch, set `max_concurrent` to the number of
  selected child jobs, bounded only by a documented Iris or controller limit.
- Do not reduce submission concurrency based on currently available
  accelerator capacity; Iris owns queueing and scheduling.
- Canary and staged gates change which jobs are released, not concurrency
  within the released batch. Lower concurrency only for an explicit user cap
  or a measured non-scheduler bottleneck, and record the reason.

## Job secrets

When running `iris job run` on CoreWeave, store credentials in OpenBao with `iris secret put <entry> <KEY>...` (inline `KEY=VALUE` is rejected to keep values out of shell history; bare uppercase `KEY` prompts with hidden input, or use `--from-file KEY=/path` / `--stdin KEY`) and reference them with `--secret-behavior isolate --secret-ref` instead of forwarding local plaintext credentials:

```bash
uv run iris --cluster=marin secret login
uv run iris --cluster=marin secret put hf HF_TOKEN  # prompts (hidden) for the HF_TOKEN value
# Or non-interactively: --from-file HF_TOKEN=/path/to/hf-token  or  pbpaste | ... secret put hf --stdin HF_TOKEN
uv run iris --cluster=marin secret list --keys

uv run iris --cluster=marin job run --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/hf \
  --secret-ref secret/tasks/teams/research/wandb \
  -- python app.py
```

Each `--secret-ref` points to an OpenBao **KV entry** containing one or more `KEY -> value` pairs (for example `secret/tasks/users/me/hf` holds `HF_TOKEN`, and `secret/tasks/teams/research/wandb` holds `WANDB_API_KEY`; inspect your entries with `iris secret list --keys`). At pod startup, Iris expands `users/me/...` to your email and unpacks every key from every `--secret-ref` into flat read-only files `/run/rigging/secrets/<KEY>` (later refs override earlier ones on duplicate key names). Task code looks up the **key name**, never the vault path:

- **CoreWeave S3 credentials**: minted and wired automatically via `AWS_SHARED_CREDENTIALS_FILE` / `AWS_CONFIG_FILE` for non-sandbox tasks (`boto3`, `s3fs`, TensorStore, pyarrow). Do not pass `CW_KEY_ID` / `CW_KEY_SECRET` via `--secret-ref`.
- **Hugging Face (`HF_TOKEN`)**: Iris automatically sets `HF_TOKEN_PATH=/run/rigging/secrets/HF_TOKEN`, so `huggingface_hub`, `datasets`, and `hf://` pick it up with no extra code (or pass `token=require_secret("HF_TOKEN")` explicitly).
- **Other secrets** (such as `WANDB_API_KEY` or API keys): read them in `app.py` by key name with `rigging.secrets.require_secret` (or `get_secret` when optional), which checks `/run/rigging/secrets/<NAME>` first and falls back to the environment—so the same code works with a personal ref, a team ref, or local `$RIGGING_SECRETS_DIR`:

```python
import wandb
from huggingface_hub import HfApi
from rigging.secrets import require_secret

# Resolved from /run/rigging/secrets/HF_TOKEN via HF_TOKEN_PATH (from secret/tasks/users/me/hf).
api = HfApi()
# Resolved from /run/rigging/secrets/WANDB_API_KEY (from secret/tasks/teams/research/wandb).
wandb.init(settings=wandb.Settings(api_key=require_secret("WANDB_API_KEY")))
```

Submitting with `--secret-ref` requires no `bao` CLI or `BAO_TOKEN` on the submitting machine. Non-sandbox child jobs inherit `secret_refs` server-side unless `SecretBehavior.ISOLATE` is set. For inference serving, pass explicit refs (`marin-serve --secret-ref secret/tasks/users/me/hf ...`) because inference isolates workers from ambient parent secrets. Legacy plaintext `--secret`, root `EnvironmentSpec.secrets`, and ambient `RIGGING_SECRETS_DIR` / `HF_TOKEN` / `WANDB_API_KEY` forwarding require `IRIS_ENABLE_INSECURE_SECRET=1` on root submissions (child tasks warn); use them only for local runs, sandboxes, or non-Kubernetes backends. See `lib/iris/docs/secrets.md#openbao-secret-references`.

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
