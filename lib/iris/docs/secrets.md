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

To give a job a single application credential, keep its file outside the shared
directory and pass its path at submission. The job receives it as
`/run/rigging/secrets/SERVICE_KEY`.

```bash
iris job run --secret-behavior isolate --secret SERVICE_KEY file:/path/to/service-key -- python app.py
```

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

Store personal credentials under `secret/tasks/users/<email>/<name>` using the
OpenBao CLI:

```bash
export BAO_ADDR=https://openbao.oa.dev
bao login -method=oidc -role=human-s3
bao kv put secret/tasks/users/<your-email>/hf HF_TOKEN=hf_...
```

Reference personal or shared team secrets when submitting a job:

```bash
iris job run \
  --secret-behavior isolate \
  --secret-ref secret/tasks/users/me/hf \
  --secret-ref secret/tasks/teams/research/wandb \
  -- python app.py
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
On CoreWeave, a controller with `auth.storage_credentials_broker` strips any
caller-supplied `CW_KEY_ID`/`CW_KEY_SECRET` and automatically mints short-lived
temporary WIF credentials via OpenBao OIDC for the non-sandbox jobs it accepts,
including child jobs. `iris-hub` mints them at submission; a spoke with a broker
replaces them when it accepts the federated job. Rigging prepares a native AWS `credential_process` profile
(`.aws-credentials` reading `.aws-credential-process.json`) alongside the named
files; Iris sets both `AWS_SHARED_CREDENTIALS_FILE` and `AWS_CONFIG_FILE` to it
so boto3, `s3fs`, TensorStore, and the AWS C++ SDK under pyarrow all
authenticate through `credential_process`. The profile also sets
`s3.addressing_style = virtual`, because CoreWeave rejects path-style requests. The
output uploader receives only that storage profile and payload, through a
separate projection of the attempt Secret. Tasks never mount the operator's
storage Secret.

A key that a broker mints expires after the broker's `ttl_seconds`, so the
controller also stores its expiration as `CW_KEY_EXPIRATION`. The payload
then includes `Expiration`, and the profile runs the
`iris.cluster.s3_credential_refresh` helper (`.aws-credential-refresh.py`) with
the task's `python3`. Iris adds the helper on each delivery path: the attempt
Secret, VM worker files, and the OpenBao `fetch-secrets` init container. The
helper prints the delivered key until shortly before it expires. After that, it
calls `MintStorageCredentials` with the task's `IRIS_TASK_TOKEN`. The
controller mints one new key for each job and gives it to all tasks of that
job. Thus a task keeps S3 access for as long as its attempt runs. If the
controller has a temporary failure, the helper prints the delivered key until
that key expires, and then retries.

Some tasks cannot get a new key, so they do not get `CW_KEY_EXPIRATION` and
keep the delivered key until it expires:

- Tasks on a controller without a broker, such as hub-forwarded jobs on a
  spoke that has no broker
- Tasks with `INTERNET` or `NONE` egress, which cannot reach the controller.

Child jobs do not inherit `CW_KEY_EXPIRATION`, because their controller mints
their key. The output uploader does not have a task token, so it uses only the
delivered key. Clients that read `CW_KEY_ID` and `CW_KEY_SECRET` directly, such
as Polars scans, also use only the delivered key.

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
application secrets. The output uploader mounts only the derived storage file.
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
