# Pulumi infrastructure (`infra/pulumi`)

Infrastructure-as-code for the static substrate of Marin CoreWeave clusters
(`marin-iac`). Pulumi (Python).

It provisions RBAC, reserved NodePools, Kueue objects, the
Traefik/cert-manager/federation-ingress stack, and configured Cloudflare CNAMEs
for CoreWeave clusters. It is the sole owner of these resources — Iris no
longer provisions any of them (`verify_prerequisites()` in
[`k8s/controller.py`](../../lib/iris/src/iris/cluster/platforms/k8s/controller.py)
only checks presence and fails with a `pulumi up` remediation if something is
missing).

Active stacks (one per CoreWeave cluster, each a `Pulumi.<cluster>.yaml`
pointer to its Iris config):

- `cw-us-east-02a`
- `cw-rno2a`
- `cw-us-east-08a` (GB200)
- `cw-us-west-04a` (CI)

All active stacks use the CoreWeave S3 state backend
(`s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`)
and the OpenBao-backed passphrase secrets provider. See
[CoreWeave operations](../../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3)
for operator credential setup.

Shared control-plane services (OpenBao HA, VSO, Iris Hub, Cloudflare Access)
live in [`infra/control-plane`](../control-plane/README.md). Shared data
buckets live in [`infra/buckets`](../buckets/README.md). GitHub organization
and repository resources live in [`infra/pulumi/github`](github/README.md).
Reusable Kubernetes components (such as `iac.kubernetes.finelog`, used by
[`infra/finelog`](../finelog/README.md)) live in `infra/pulumi/src/iac`.

## Access requests

For external sign-in to Iris or Marina, follow the
[control-plane access instructions](../control-plane/README.md#deploy-procedure).
Use the application's Cloudflare Access list, `irisAllowedPrincipals` or
`marinaAllowedPrincipals`. Both lists require an explicit `user` role in the
[hub config](../../lib/iris/config/marin.yaml) and a principal ID that resolves
in the shared OpenBao directory. Registering an encrypted ID in Git alone
does not update OpenBao. For job submission, also check
[spoke admission](../../lib/iris/config/README.md) and the
[scheduling budget](../../lib/iris/docs/federation.md#shared-budgets).

For GCP IAM, this checkout has **no active deployment path**.
[`Pulumi.marin.yaml`](Pulumi.marin.yaml) points at the
[Iris federation hub](../../lib/iris/config/marin.yaml), which has no
`provisioning` section for the [stack loader](src/iac/config.py).
The remaining GCP declarations and principal tools support preparation and
review. Do not preview or apply the legacy `marin` stack or substitute a
CoreWeave stack. Ask the GCP resource owner to establish the deployment and
verification procedure before landing a grant.

## What it reads

Cluster infrastructure comes from the per-cluster Iris config
(`lib/iris/config/<cluster>.yaml`):

- NodePools derive from `scale_groups` (`iac.nodepools.derive_nodepools`).
  Set a scale group's entry in `provisioning.coreweave.node_configuration_update_strategies`
  to `Manual` to keep a pool edit from staging a pending CoreWeave node profile.
- Namespace from `kubernetes_provider.namespace`; ClusterQueue name from
  `kubernetes_provider.kueue.cluster_queue`.
- Residual cluster facts (CKS cluster name, ResourceFlavor, ACME issuers, and
  optional federation CNAME) from `provisioning:` in that same file. Iris
  carries `provisioning:` as an opaque dict; `iac.config` owns the typed schema.
- Grafana's CoreWeave Managed Auth usernames from
  `provisioning.coreweave.grafana_observer_rbac`. The stack binds those
  identities to `get`, `list`, and `watch` on Nodes and NodePools; the standard
  CoreWeave `read` group omits these cluster-inventory resources. Retain both
  identities during a token rotation.
- Kueue's controller-manager memory request and limit default to `8Gi`, and its
  Kubernetes API client defaults to `1000` QPS and `2000` burst.
  `manager_memory_limit` accepts per-cluster values at or above `2Gi`, and
  `client_connection` accepts positive `qps` and `burst` overrides.

## Operations

### First-time setup

- **Pulumi CLI**: `brew install pulumi/tap/pulumi`
- **Python deps**: `marin-iac` is a member of the root uv workspace, with the
  Pulumi SDK behind the `deploy` extra:
  ```bash
  uv sync --all-packages --extra deploy
  ```
- **Helm CLI**: `brew install helm`, then register the CoreWeave chart repo:
  ```bash
  helm repo add coreweave https://charts.core-services.ingress.coreweave.com
  helm repo update coreweave
  ```
  Required before any `pulumi preview`/`up` on a CoreWeave stack (`TraefikAddon`
  resolves Traefik and cert-manager charts through this local Helm config).
  Re-run `helm repo update coreweave` after bumping chart versions in
  `src/iac/coreweave/traefik.py`.
- **Backend & passphrase**: export CoreWeave S3 credentials (`AWS_ENDPOINT_URL_S3`,
  `AWS_REGION`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) and
  `PULUMI_CONFIG_PASSPHRASE` from OpenBao (`secret/marin/pulumi`) per
  [CoreWeave operations](../../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3).
- **Cloudflare credential**: stacks with `provisioning.coreweave.federation_dns`
  read `CLOUDFLARE_API_TOKEN` from the operator environment (never in Pulumi
  config or state).
- **Cluster access**: export `KUBECONFIG=~/.kube/coreweave-iris` containing the
  target cluster's `platform.coreweave.kube_context`.

### Pulumi cannot import its Python SDK

`infra/pulumi` uses `runtime: python` without Pulumi's `virtualenv` option.
Select the workspace interpreter explicitly when running Pulumi:

```bash
uv sync --all-packages --extra deploy
export PULUMI_PYTHON_CMD="$PWD/.venv/bin/python"
pulumi -C infra/pulumi preview --stack cw-us-east-02a
```

If the language executor reports `ModuleNotFoundError: No module named 'pulumi'`,
check `PULUMI_PYTHON_CMD` before changing stack code.

### Making a change

```bash
export PULUMI_PYTHON_CMD="$PWD/.venv/bin/python"
export KUBECONFIG=~/.kube/coreweave-iris
pulumi -C infra/pulumi preview --stack <cluster> --diff
```

Read the diff before doing anything else. **No-change / update-in-place is safe.
Any `replace` or `delete` on a NodePool is not** — it deprovisions a reserved
bare-metal fleet. Stop and reconcile the program to match reality; never run
`pulumi up` through a destructive NodePool diff. Once the preview is clean:

```bash
pulumi -C infra/pulumi up --stack <cluster>
```

### Adopting live resources

Marin follows Pulumi's Program-first bulk-import workflow. The normal program
never attaches `import_` options; each component records the provider ID beside
its resource declaration.

Declare the resource in code first and review its ordinary `create` preview.
After approval, generate a transaction file from the repository root:

```bash
uv run --package marin-iac --extra deploy python infra/pulumi/import_resources.py \
  generate --stack <stack> --output /tmp/marin-iac-<stack>-import.json
```

Inspect the mode-`0600` file locally and delete complete entries that should be
created rather than adopted (keeping parent component entries). Keep the file
outside the repository and never post or commit it. Apply the reviewed subset:

```bash
uv run --package marin-iac --extra deploy python infra/pulumi/import_resources.py \
  apply --stack <stack> --file /tmp/marin-iac-<stack>-import.json
```

`apply` validates the manifest digest, runs `pulumi import --preview-only`,
imports with deletion protection, and prints a follow-up preview. Stop on any
unexpected update, replacement, or deletion (especially on a NodePool). When
the follow-up preview is clean, run `pulumi up` to create any omitted entries
and reconcile protection metadata.

For a new stack, initialize it with the passphrase secrets provider before
importing:

```bash
pulumi -C infra/pulumi stack init <cluster> --secrets-provider=passphrase
```

### CoreWeave token rotation

A Grafana token rotation creates a new Managed Auth username (`cwtoken-…`).
Append it to `grafana_observer_rbac.usernames` in all monitored cluster configs
and preview/apply each stack before switching Grafana to the new token. Remove
the old username and re-apply only after Grafana passes its checks.

### Backend

Active stacks use CoreWeave S3 and OpenBao passphrase encryption:

- **State bucket**: `s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`
  (virtual-hosted style; do not add `s3ForcePathStyle=true`). Export
  `AWS_ENDPOINT_URL_S3=https://cwobject.com`, `AWS_REGION=us-east-02a`,
  `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY`.
- **Secrets provider**: passphrase stored in OpenBao at `secret/marin/pulumi`:
  ```bash
  export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"
  ```

## Unsupported

- **Signing keys** (`iris-<cluster>-signing-key`, `finelog-<cluster>-signing-key`)
  stay out of Pulumi state and are synced from OpenBao via Vault Secrets
  Operator (see [`lib/finelog/OPS.md`](../../lib/finelog/OPS.md) and
  [`docs/ops/coreweave-operations.md`](../../docs/ops/coreweave-operations.md)).

## Future work

- **CKS cluster object + VPC**: not yet managed by Pulumi; `CoreweaveCluster`
  records the resulting cluster identity as config (`CksClusterSpec`).
- **Federation peers**: `lib/iris/config/marin.yaml`'s `peers:` entries are
  hand-edited per cluster; generate or CI-validate the peer set from cluster
  configs.
- **Folding `helm repo add coreweave ...` into the program itself**, e.g. via
  `pulumi_command`'s `local.run` invoke.
- **`FEDERATION_ALLOW_SOURCES`** is still duplicated between `iac/config.py`'s
  default and `install_cw_network.py`'s constant.
