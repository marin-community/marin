# Secret delivery

Iris delivers entries in `EnvironmentSpec.secrets` as read-only files. By default,
the submitting client includes its current rigging secrets bundle and available
`HF_TOKEN` and `WANDB_API_KEY` defaults, using file-first lookup with environment
fallback. Explicit secrets or environment entries take precedence.
`SecretBehavior.ISOLATE` sends only explicitly supplied secrets.
Iris supplies no cluster default application credentials. Ordinary `env_vars`,
CLI `-e` values and cluster `defaults.task_env` retain environment delivery.

## Submit and read secrets

Keep one file per credential in `/run/rigging/secrets` on the submitting machine,
or set `RIGGING_SECRETS_DIR` to another dedicated directory. Iris uses each
filename as the secret name and forwards every named file there to ordinary jobs.
You can replace one key at a time and use it without exporting its value in
your shell.

To give a job a single application credential without OpenBao (for example on local runs,
non-Kubernetes backends, or sandboxes), keep its file outside the shared directory and pass
its path at submission with `IRIS_ENABLE_INSECURE_SECRET=1`. The job receives it as
`/run/rigging/secrets/SERVICE_KEY`.

```bash
IRIS_ENABLE_INSECURE_SECRET=1 iris job run \
  --secret-behavior isolate \
  --secret SERVICE_KEY file:/path/to/service-key -- python app.py
```

Legacy plaintext `--secret`, root `EnvironmentSpec.secrets`, and ambient
`RIGGING_SECRETS_DIR` / `HF_TOKEN` / `WANDB_API_KEY` forwarding are blocked by
default on direct workstation (root) submissions unless
`IRIS_ENABLE_INSECURE_SECRET=1` is set in the submitting environment, because
they persist secret material in Iris job state. Child jobs spawned indirectly
from inside an Iris task log a deprecation warning on non-CoreWeave plaintext
secrets (brokered `CW_KEY_ID`/`CW_KEY_SECRET` stay silently allowed) so
in-flight pipelines do not fail after accelerator startup. When
`IRIS_ENABLE_INSECURE_SECRET=1` is set on the submitting client, it propagates
into non-sandbox, non-isolated job environments so child jobs inherit the opt-in.
On Kubernetes clusters with OpenBao configured, use `--secret-behavior isolate`
with OpenBao secret references below instead (supported on `iris job run`,
`marin-serve iris`, `experiments/evaluation/cli.py launch`, `experiments/evaluation/policy/cli.py launch`, RL launchers, and
`experiments/taskforge/run_taskforge.py`).

In Python, pass explicit credentials through `EnvironmentSpec.secrets`.

```python
from iris.cluster.types import EnvironmentSpec
from rigging.secrets import require_secret

environment = EnvironmentSpec(
    secrets={"SERVICE_KEY": require_secret("SERVICE_KEY")},
    env_vars={"SERVICE_URL": "https://service.example"},
)
# Pass environment=environment to client.submit(...).
```

The application in the task reads `require_secret("SERVICE_KEY")`. Rigging
checks the named file under `/run/rigging/secrets`, then falls back to the same
environment variable if the file is absent. `RIGGING_SECRETS_DIR` selects another
directory, which is useful for local development. `get_secret` returns `None`
when absent; `require_secret` rejects missing or empty values. Unreadable or
malformed files fail immediately. `secret_path(name)` returns a path without
reading its value. `list_secret_names()` lists mounted names without reading
values; it excludes Kubernetes projection metadata and does not guess which
environment variables contain secrets.
If only an environment value exists, `secret_path` still returns the prospective
file path; it does not create a file.

The submitting client checks the job's environment and secrets before sending them.
The controller repeats the check before storing the job.
Both reject classic GitHub PATs in secrets and environment variables.
Use a fine-grained token or a GitHub App instead.
Credential env names such as `*_API_KEY` and recognizable token values are rejected in
job env vars and cluster task env. File locations such as `HF_TOKEN_PATH` belong in env vars.

Fray exposes the same explicit `secrets` map through `create_environment` and
`EnvironmentConfig` for its Iris backend. Fray's in-process `LocalClient` runs
in the caller's environment; it provides no container or credential isolation.
Ordinary child jobs, Fray actors and Zephyr workers inherit the submitting
process's mounted bundle by default. The client resolves inheritance before
submission; the controller delivers the submitted map. Child values override
inherited values, and grandchildren read the resulting child's bundle.
The submitting process must have access to the files or environment sources it
forwards. To opt out, submit with:

```python
from iris.cluster.types import EnvironmentSpec
from rigging.secrets import SecretBehavior, require_secret

environment = EnvironmentSpec(
    secret_behavior=SecretBehavior.ISOLATE,
    secrets={"SERVICE_KEY": require_secret("CHILD_SERVICE_KEY")},
)
```

Iris and Fray use the same `rigging.secrets.SecretBehavior` enum.
Fray accepts it through `create_environment(secret_behavior=...)`. `create_actor` and
`create_actor_group` accept `environment=...` for overrides and isolation.
The CLI equivalent is `--secret-behavior isolate`.
`ISOLATE` affects only the secret map; ordinary environment inheritance is unchanged.

Ordinary child jobs also inherit job environment and setup scripts. Sandboxes
inherit neither parent `env_vars` nor secrets. A sandbox always receives only
its own explicit secrets, even with `INHERIT`, and no cluster credentials. See
[container profiles](container-profiles.md).

## OpenBao secret references

On Kubernetes clusters configured with OpenBao workload identity, tasks can fetch
secrets directly from OpenBao at startup without storing plaintext secret values
in Iris job state.

Store personal credentials under `secret/tasks/users/<email>/<name>` using
`iris secret` (or the `bao` CLI directly). Inline `KEY=VALUE` arguments are
intentionally rejected so secret values stay out of shell history; pass a bare
uppercase `KEY` name to be prompted with hidden input, or use `--from-file` /
`--stdin`:

```bash
iris --cluster=marin secret login
iris --cluster=marin secret put hf HF_TOKEN                            # prompts (hidden) for the HF_TOKEN value
iris --cluster=marin secret put wandb --from-file WANDB_API_KEY=/path/to/wandb-key
pbpaste | iris --cluster=marin secret put hf --stdin HF_TOKEN          # read value from stdin
iris --cluster=marin secret list --keys
```

`iris secret login` runs `bao login -no-print -method=oidc role=human-s3`
(`brew install openbao`) against the cluster's `auth.openbao_api_addr`. Once
logged in, `put`, `list`, and `delete` talk directly to OpenBao over HTTPS using
`BAO_TOKEN`, `~/.vault-token`, or `~/.bao-token`. Add `--merge` to update
individual keys without replacing other keys at the same path. Shared team
secrets under `secret/tasks/teams/<group>/*` are managed by operators via `bao`.

Reference personal or shared team secrets when submitting a job:

```bash
iris job run \
  --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/hf \
  --secret-ref secret/tasks/teams/research/wandb \
  -- python app.py
```

### How `--secret-ref` resolves to keys in your task

Each `--secret-ref` path points to an OpenBao **KV entry** (a dictionary of one
or more `KEY -> value` pairs), not an individual file:

1. **Store keys under an entry name**: `iris secret put hf HF_TOKEN` creates the
   entry `secret/tasks/users/<email>/hf` with key `HF_TOKEN`. One entry can hold
   multiple keys (for example `iris secret put evals OPENAI_API_KEY ANTHROPIC_API_KEY`).
   Run `iris --cluster=marin secret list --keys` to see each entry name alongside
   the exact key names stored inside it.
2. **Reference the entry at submit time**: pass `--secret-ref secret/tasks/users/me/hf`
   (or a shared team path like `secret/tasks/teams/research/wandb`). The controller
   expands `users/me/...` to your authenticated email and validates ownership or
   team membership.
3. **Unpack keys into `/run/rigging/secrets/<KEY>` at startup**: before your task
   container runs, Iris's `fetch-secrets` init container fetches every key/value
   pair from each `--secret-ref` in order, writes each **key** as a read-only
   file `/run/rigging/secrets/<KEY>` (mode `0400`), and revokes its short-lived
   OpenBao token. If two refs define the same key name, the later `--secret-ref`
   wins; OpenBao keys also override any inline/base secrets of the same name.
4. **Read by key name in task code**: the OpenBao entry path disappears once
   materialized—only the flat key names exist under `/run/rigging/secrets/`.
   - **CoreWeave S3 credentials** are minted and wired automatically via
     `AWS_SHARED_CREDENTIALS_FILE` / `AWS_CONFIG_FILE` (do not store them in OpenBao).
   - **`HF_TOKEN`** is automatically wired to `HF_TOKEN_PATH=/run/rigging/secrets/HF_TOKEN`
     so `huggingface_hub`, `datasets`, and `hf://` pick it up with no extra code.
   - **Other keys** (such as `WANDB_API_KEY` stored inside `secret/tasks/users/me/wandb`
     or `secret/tasks/teams/research/wandb`) are read by key name via
     `rigging.secrets.require_secret("WANDB_API_KEY")` (or `get_secret`). Because
     task code names the key rather than the vault path, the same code runs
     unchanged against a personal ref, a team ref, or a local `$RIGGING_SECRETS_DIR` file.

```python
import wandb
from huggingface_hub import HfApi
from rigging.secrets import require_secret

# Resolved from /run/rigging/secrets/HF_TOKEN via HF_TOKEN_PATH (from secret/tasks/users/me/hf).
api = HfApi()
# Resolved from /run/rigging/secrets/WANDB_API_KEY (from secret/tasks/teams/research/wandb).
wandb.init(settings=wandb.Settings(api_key=require_secret("WANDB_API_KEY")))
```

Pass `--secret-behavior isolate` on root jobs if you do not want local
`HF_TOKEN`/`WANDB_API_KEY` environment variables or mounted files forwarded as
plaintext alongside your OpenBao refs.

In Python, pass `EnvironmentSpec(secret_refs=("secret/tasks/users/me/hf",))`.
The controller expands `secret/tasks/users/me/...` to the submitting user's
namespace, checks ownership and team membership, and inherits parent references
onto non-sandbox children unless `SecretBehavior.ISOLATE` is set. Fetched keys
are recorded in `.openbao-secret-names` so `INHERIT` children never copy fetched
OpenBao values back into plaintext `environment.secrets`; children re-fetch from
OpenBao via their inherited `secret_refs`. Fetched keys are merged with any
inline or brokered storage credentials and delivered as read-only files under
`/run/rigging/secrets`. OpenBao secret references require the Kubernetes
backend, a non-sandbox profile, and `CLUSTER` or `ALLOWLIST` egress.

The OpenBao access boundary for a non-sandbox task is **the submitting user**
(`secret/tasks/users/<email>/*` plus the user's admitted team groups), not the
individual `secret_refs` listed on one job: the main container holds the same
`IRIS_TASK_TOKEN` as `fetch-secrets` and can call `MintOpenBaoToken` or launch a
child job naming other paths under `secret/tasks/users/me/*`. Inference serving
jobs isolate child workers from ambient parent secrets; pass explicit
`--secret-ref` (or `EnvironmentConfig(secret_refs=...)`) for credentials such as
`HF_TOKEN` that inference workers need.

To enable OpenBao task secrets on a Kubernetes cluster, set `auth.openbao_api_addr`
and explicit team membership patterns in `auth.secret_group_members`:

```yaml
auth:
  openbao_api_addr: https://openbao.oa.dev
  secret_group_members:
    research:
      - "*@openathena.ai"
```

Smoke and CI clusters declared under `smokeClusters` in `infra/openbao-config`
(such as `cw-us-west-04a`) are isolated from production secrets: their OpenBao
JWT mount grants read access only to `secret/tasks/users/<email>/smoke/*` and
the `smoke` team group (`secret/tasks/teams/smoke/*`), never production user
secrets or `secret/tasks/teams/research/*`. Store smoke-test credentials under
`secret/tasks/users/<your-email>/smoke/<name>` and reference them as
`secret/tasks/users/me/smoke/<name>`.

## Source references

OpenBao on the CoreWeave control plane (`openbao.oa.dev`) is Marin's canonical
secret store; see
[infra/control-plane/README.md](../../../infra/control-plane/README.md) for
cluster setup, Vault Secrets Operator (VSO) sync, and authentication. Store and
read infrastructure secrets with the OpenBao CLI (`bao kv put secret/<path>
KEY=VALUE` / `bao kv get -field=KEY secret/<path>`); VSO syncs them into
Kubernetes Secrets mounted as files (for example,
`file:/run/rigging/secrets/IRIS_SIGNING_KEY`).

In a configuration file, `secret:NAME` looks for the named file in the Rigging
secrets directory, then the local environment. `file:/path` reads a specific
file. `env:NAME` reads only the local environment.

Lists select the first present source. Missing environment variables and files
advance to the next reference. Unreadable or malformed sources fail immediately.
An empty source is present.
The result's `.source` identifies the selected reference; `.value` contains the
credential and is excluded from its representation.
If every reference is absent, resolution raises `SecretResolutionError`.

Kubernetes Secrets and CSI providers can supply files using the same named
lookup without giving applications Kubernetes API access.

## Application clients

Iris runtimes use rigging's shared file configuration to set `HF_TOKEN_PATH`
before Python starts when a task receives `HF_TOKEN`. Hugging Face clients use
their native file discovery, including datasets and `hf://` filesystems. An
explicit `HF_TOKEN_PATH` is preserved.
Other clients can receive credentials at their application boundary, such as
`wandb.Settings(api_key=require_secret("WANDB_API_KEY"))`.
Training environment planning does not require a W&B key. Online authentication
errors surface when the logger initializes in the task; offline logging and
native W&B login remain available.

Rigging's S3 clients read named AWS credentials or an explicitly configured
fsspec credential set. Credentials remain together as one provider's key,
secret and optional token. Custom consumers must read rigging or receive a
credential explicitly.
The named AWS credentials are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
the optional `AWS_SESSION_TOKEN`.

### CoreWeave storage keys

When you configure `auth.storage_credentials_broker`, the controller removes
the caller's `CW_KEY_ID` and `CW_KEY_SECRET`. It uses OpenBao OIDC to get a
temporary CoreWeave key for each non-sandbox job, including child jobs.
A spoke with a broker gets its own key when it accepts a job from the hub.

On Kubernetes, the task container renews its key if the controller has a
broker and the task has an attempt token and `CLUSTER` or `ALLOWLIST` egress.
The task image must supply `python3`. Before setup, a background process
writes the launch key and its expiration to a memory-backed volume. If the
launch key expired in the queue, the task waits for a new key.

For a 12-hour key, the process requests a new key 30 to 35 minutes before
expiration. It calls `MintStorageCredentials` with `IRIS_TASK_TOKEN`. The
controller verifies the active attempt and uses the original submitter's
storage role. The controller can process 16 renewal requests at a time.
If all 16 workers are busy, it returns HTTP 429. Each task retries temporary
failures and keeps its last key until a new key is available. An authorization
failure stops renewal.

When a child job inherits a CoreWeave key, it also gets the expiration
and session token, if present. A controller with a broker replaces all
these values with the child's own credentials.

Iris sets `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` to a read-only
profile with virtual-hosted S3 addressing. The AWS SDK reads the current
key through `credential_process`. New Polars scans use the SDK credentials.
A scan keeps its initial key.

The output uploader has read-only access to the same key and profile.
Only the task receives the task token. Renewal stops when the task exits.
If the last key expires before the upload finishes, the upload can fail.

VM tasks and Kubernetes tasks without renewal keep the launch key.
Clients that read `CW_KEY_ID` and `CW_KEY_SECRET` directly also keep that key.

Supply complete pairs when overriding generic AWS credentials. Named AWS
secrets override storage credentials for rigging clients;
native boto3 clients continue using `AWS_SHARED_CREDENTIALS_FILE` unless the
application configures them explicitly.

## Runtime and persistence

VM workers write per-attempt files on host tmpfs, with directory mode `0700`
and file mode `0400`, owned by the task user. Docker mounts the directory
read-only. Files are removed after the attempt; startup removes orphaned
directories while preserving adopted running attempts. ProcessRuntime remaps
the directory to its host path and retains its existing host environment; it is
a development backend, without container isolation.

Kubernetes creates an attempt Secret owned by the Pod. The task mounts it
read-only with mode `0440` and a supplemental group. A required volume prevents
startup before the Secret exists. Init containers and sidecars do not mount
application secrets. The output uploader mounts only the storage profile and key.
Pod garbage collection and Iris cleanup remove the Secret.

Secret values still travel through authenticated job RPCs and remain in the
controller database and checkpoints. Display APIs expose secret names but
redact every value in the secret map. This change does not encrypt persisted job
state or introduce a vault. Restrict access to controller storage, backups and the Kubernetes API;
enable Kubernetes encryption at rest where supported. Authorized applications
and host administrators can read mounted credentials.

## Deployment and migration

Apply the IaC namespace Role/RoleBinding `iris-task-secret-delivery` for
per-attempt Secret creation before deploying the Kubernetes controller.
CI bootstraps these objects in `iris-ci`. Before the first IaC apply on
`cw-us-west-04a`, adopt its existing `task-secret-role` and
`task-secret-binding` resources using the
[Pulumi import procedure](https://github.com/marin-community/marin/blob/main/infra/pulumi/README.md#adopting-live-resources).
The other CoreWeave stacks create them normally. No GCP IAM changes are needed.

Deploy updated controller, worker and task images; see
[Iris operations](../OPS.md) for deployment and restart commands. Existing running containers
keep their original environment. No HF/W&B cloud resources or grants are needed
unless an application chooses a cloud reference.

Remove `defaults.inject_env` and any former `defaults.secrets` or worker secret
source configuration. The client forwards its current application secret files unless isolated. Operator object-storage
credentials remain in an infrastructure-only read-only mount for the controller
and storage health agents. On the Marin hub, tasks and their uploaders receive temporary storage credentials
issued for the submitting user.
Controller auth source references remain in
`auth.signing_key` and `auth.principal_directory`; Kubernetes deployment resolves
them into a controller-only Secret and renders file references.

Update all submitters and runtimes together: an old backend does not understand
the new secret map. SkyRL uses editable Iris/Rigging sources from the submitted
Marin checkout; no library publication is needed. Rotate a source, then submit a
new job to capture its new value; existing job retries retain the submitted value.
