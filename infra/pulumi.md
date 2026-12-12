# Pulumi patterns across `infra/`

`infra/` hosts independent Pulumi projects for CoreWeave infrastructure,
application deploys, and SaaS resources. Active projects share the CoreWeave S3
state backend (`s3://marin-iac-state`), OpenBao-backed passphrase encryption,
and Python environment, while separating ownership and deployment lifecycles.

Add a stack when the same Pulumi program manages another instance of the same
resource graph, with the same ownership and lifecycle. Create a directory and
project when the resource graph, owner, or deployment lifecycle differs. Each
project has its own `Pulumi.yaml` `name:`. For example, CoreWeave CKS cluster
stacks share `infra/pulumi`, while the shared control plane lives in
`infra/control-plane` and Loom lives in `infra/loom-cw`.

## The three patterns

### 1. Infrastructure (`infra/pulumi`, `infra/control-plane`, `infra/buckets`)

- **`infra/pulumi` (`marin-iac`)** provisions per-cluster CoreWeave CKS
  prerequisites (RBAC, reserved NodePools, Kueue, Traefik/cert-manager,
  federation ingress and Cloudflare CNAMEs). Each cluster has a stack with
  configuration in `Pulumi.<cluster>.yaml` (`cw-us-east-02a`, `cw-rno2a`,
  `cw-us-east-08a`, `cw-us-west-04a`).
- **[`infra/control-plane`](control-plane/README.md) (`marin-control-plane`)** provisions the shared
  control-plane substrate on `cw-us-east-02a`: tainted Genoa NodePool,
  isolated namespaces and NetworkPolicies, 3-node OpenBao HA + VSO, Raft S3
  snapshots, Iris Hub (`iris.oa.dev`), cert-manager ClusterIssuers, and
  Cloudflare Zero Trust Access / DNS.
- **`infra/openbao-config`** declares OpenBao policies, auth roles, CoreWeave
  WIF OIDC roles, and PKI roles against the live OpenBao cluster.
- **`infra/buckets`** owns the shared CoreWeave AI Object Storage, Cloudflare
  R2, and Hugging Face buckets in a manually operated project.

Resources often exist before a cluster resource is brought under Pulumi. Use
the Program-first import command in [infra/pulumi/README.md](pulumi/README.md)
for one-time adoption: it generates a mode-`0600` transaction file outside the
repository from the program's create preview, then validates and imports only
the reviewed subset. The normal program never attaches import options.

`infra/pulumi/src/iac` contains reusable components imported by other projects
(such as `iac.kubernetes.finelog`). Add a component there when multiple
projects share the same resource lifecycle.

### 2. Application deploys

Each CoreWeave-deployed service lives in its own directory and project when it
has an independent image and rollout lifecycle:

- **`infra/finelog`** deploys the Finelog hub (`marin-cw`) and regional
  CoreWeave senders (`cw-us-east-02a`, `cw-rno2a`, `cw-us-east-08a`) via
  `iac.kubernetes.finelog` and `marin-deploy finelog rollout`.
- **`infra/loom-cw`** deploys `loom.oa.dev` on `cw-us-east-02a` with VSO-synced
  OpenBao secrets and isolated DinD sessions.
- **`infra/grafana/k8s/cw-us-east-02a.yaml`** holds the CoreWeave Kubernetes
  manifest for Grafana (`grafana.oa.dev`, currently turned down).

Small internal web apps under `infra/marina/apps/` release packages with
`marina release` rather than adding a new Pulumi project.

The inactive GCP Pulumi projects (`infra/cloudsql`, `infra/ducky`,
`infra/grafana`, `infra/loom`, `infra/marina`, `infra/shellsim`, `infra/xprof`)
keep their state backend disabled (`file:///dev/null/marin-iac-disabled`).

### 3. SaaS resource declarations

SaaS projects manage external services outside CoreWeave Kubernetes. For
example, [`infra/pulumi/github`](pulumi/github/README.md) declares GitHub
repository policy, manages GitHub-encrypted Actions secret ciphertext, and
records other Actions secret metadata as read-only external lookups.

## Shared conventions

All active projects share these conventions (see
[CoreWeave operations](../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3)
for copy-paste environment setup):

- **State backend.** Active projects use the dedicated CoreWeave S3 backend,
  `s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`
  (virtual-hosted style; do not set `s3ForcePathStyle=true`), committed as
  `backend.url` in `Pulumi.yaml`. Export `AWS_ENDPOINT_URL_S3=https://cwobject.com`,
  `AWS_REGION=us-east-02a`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY`.
  The CLI reads `backend.url` directly; do not run `pulumi login` overrides.
- **Canonical secret store and secrets provider.** OpenBao on the CoreWeave
  control plane is Marin's canonical secret store (see
  [infra/control-plane/README.md](control-plane/README.md)). Store and read
  secrets with `bao kv put secret/<path> key=value` and
  `bao kv get -field=key secret/<path>`. Active stacks use Pulumi's
  `passphrase` secrets provider backed by OpenBao (`secret/marin/pulumi`, key
  `passphrase`), exported via
  `export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"`
  and configured per stack with `--secrets-provider=passphrase`.
- **Shared virtualenv.** Leaf projects pin `runtime.options.virtualenv` to the
  repository `.venv` so Pulumi reuses the repository dependency closure.
  `infra/pulumi` uses the plain `python` runtime with
  `PULUMI_PYTHON_CMD="$PWD/.venv/bin/python"`.
- **Cross-project data.** Read another project's outputs with
  `pulumi.StackReference` instead of duplicating outputs across stack configs.
- **Secret values never enter state.** Keep plaintext values out of Pulumi
  config, resource arguments, and outputs. Sync runtime secrets from OpenBao
  via Vault Secrets Operator (`VaultStaticSecret`) or pass ambient environment
  credentials (such as `CLOUDFLARE_API_TOKEN`) to providers. In
  `infra/pulumi/github`, only GitHub-sealed ciphertext and its public-key ID
  may be committed.

## Picking a pattern for new work

1. Add per-cluster CoreWeave CKS substrate to `infra/pulumi`, shared
   control-plane resources to `infra/control-plane`, OpenBao policies/roles to
   `infra/openbao-config`, and data buckets to `infra/buckets`.
2. Give a CoreWeave-deployed service its own directory and project (like
   `infra/finelog` or `infra/loom-cw`), reusing shared components from
   `infra/pulumi/src/iac` where applicable.
3. Put third-party resources in a SaaS project (like `infra/pulumi/github`)
   that matches their provider and ownership model.
