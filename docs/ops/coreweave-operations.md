# CoreWeave Control-Plane Operations

Operator runbook for deploying and maintaining the CoreWeave control plane on `cw-us-east-02a` (`openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`, `loom.oa.dev`) and the CoreWeave Iris/Finelog spokes (`cw-us-east-02a`, `cw-rno2a`, `cw-us-east-08a`, `cw-us-west-04a`).

For end-user CLI login and job submission, see [CoreWeave User Migration](coreweave-user-migration.md). For cluster-level node, Kueue, and networking details, see `lib/iris/docs/coreweave.md` and `infra/pulumi.md`.

## 1. Operator Prerequisites

Operators need:

1. **CoreWeave kubeconfig** at `~/.kube/coreweave-iris` with contexts:
   - `marin-gpu_US-EAST-02A` (`cw-us-east-02a` — hosts control plane + spoke)
   - `marin-rn02a_RNO2A` (`cw-rno2a` spoke)
   - `marin-us-east-08a_US-EAST-08A` (`cw-us-east-08a` spoke)
   - `marin_US-WEST-04A` (`cw-us-west-04a` CI spoke, namespace `iris-ci`)
2. **Cloudflare Access CLI** (`brew install cloudflared`) for `iris.oa.dev`, and an `@openathena.ai` account listed in `operatorEmails` in `infra/openbao-config/Pulumi.cw-us-east-02a.yaml` for OpenBao operator administration.
3. **OpenBao CLI** (`brew install openbao`) and **Pulumi CLI** (`brew install pulumi`).

Authenticate to Iris and OpenBao (OpenBao UI and admin APIs are blocked on `https://openbao.oa.dev`; operators connect over a `kubectl port-forward` to `svc/openbao-active`):

```bash
cloudflared access login https://iris.oa.dev

# Port-forward OpenBao locally for admin CLI / UI / Pulumi openbao-config
kubectl --context marin-gpu_US-EAST-02A -n openbao port-forward svc/openbao-active 8200:8200 &
export BAO_ADDR="http://127.0.0.1:8200"
export VAULT_ADDR="${BAO_ADDR}"
bao login -method=oidc -role=operator
```

## 2. Running Pulumi Against CoreWeave S3

Active Pulumi projects (`infra/control-plane`, `infra/loom-cw`, `infra/finelog`, `infra/pulumi`, `infra/pulumi/github`, `infra/buckets`) store state in CoreWeave S3 (`s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`) using virtual-hosted addressing and passphrase encryption. The shared passphrase lives in OpenBao at `secret/marin/pulumi`.

Export operator credentials into your shell before running `pulumi preview` or `pulumi up`:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
export AWS_REGION="us-east-02a"
export AWS_ENDPOINT_URL_S3="https://cwobject.com"

# Mint short-lived operator CoreWeave S3 credentials through OpenBao over port-forward
# (requires `BAO_ADDR=http://127.0.0.1:8200 bao login -method=oidc role=operator`)
eval "$(uv run python -m rigging.cw_oidc --bao-addr http://127.0.0.1:8200 --role cw-operator --format env)"

# Fetch the Pulumi passphrase from OpenBao (requires `operator-admin`)
export PULUMI_CONFIG_PASSPHRASE="$(
  kubectl --context marin-gpu_US-EAST-02A -n openbao exec openbao-0 -- \
    env BAO_ADDR=http://127.0.0.1:8200 BAO_TOKEN="$(cat ~/.vault-token)" \
    bao kv get -field=passphrase secret/marin/pulumi
)"

# Required only for stacks that touch Cloudflare DNS or Zero Trust Access
export CLOUDFLARE_API_TOKEN="<cloudflare-api-token>"
```

Preview and apply a stack (always preview first):

```bash
uv sync --all-packages --extra deploy
pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff
pulumi -C infra/control-plane up --stack cw-us-east-02a
```

To initialize a fresh stack on CoreWeave S3:

```bash
pulumi -C <project-dir> stack init <stack-name> --secrets-provider=passphrase
```

## 3. Rolling Out `iris-controller` and `iris-node-agent`

Task pods launch their `log-shipper` sidecar from `controller.image`, so roll
every spoke that runs a controller, then the hub.

### Spokes

Each spoke config names the Secrets that VSO syncs from OpenBao under
`controller.coreweave.synced_secrets`. The deploy mounts them and reads them
from the cluster, so the operator needs Kubernetes access but no Secret Manager
access. Follow the [controller rollout procedure](https://github.com/marin-community/marin/blob/main/.agents/skills/use-iris/references/controller-rollout.md)
one spoke at a time. To deploy images that CI already built and pushed for both
`linux/amd64` and `linux/arm64`:

```bash
uv run --package marin-iris --extra controller iris \
  --cluster=cw-rno2a cluster controller restart --prebuilt-tag <tag>
```

`--prebuilt-tag` digest-pins `iris-controller` and `iris-task` and writes the
pins into `cm/iris-cluster-config`. Without it, the restart builds and pushes
both images from the working tree.

### Hub

`infra/control-plane` defines the hub (`deploy/iris-hub-controller` and
`cm/iris-hub-config` in namespace `iris-hub` on `marin-gpu_US-EAST-02A`). Never
run `iris --cluster=marin cluster start`, `stop`, `restart`, or
`controller restart`: they target objects the hub does not use and can delete
its Service. Update the hub image with the multi-arch digest from the spoke
rollout:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
IMG="ghcr.io/marin-community/iris-controller@sha256:<digest>"

IMG="$IMG" uv run python - <<'PY'
import json, os, subprocess
from iris.cluster.config import load_config

config = load_config("lib/iris/config/marin.yaml")
config.controller.image = os.environ["IMG"]
patch = {"data": {"config.json": config.model_dump_json(exclude_none=True)}}
subprocess.run(
    ["kubectl", "--context", "marin-gpu_US-EAST-02A", "-n", "iris-hub",
     "patch", "cm", "iris-hub-config", "--type=merge", "-p", json.dumps(patch)],
    check=True,
)
PY

kubectl --context marin-gpu_US-EAST-02A -n iris-hub \
  set image deploy/iris-hub-controller iris-controller="$IMG"
kubectl --context marin-gpu_US-EAST-02A -n iris-hub \
  rollout status deploy/iris-hub-controller --timeout=180s
```

### Post-rollout smoke check

Run an unpinned CPU smoke job with no local S3 credentials and verify logs stream back through `iris.oa.dev`:

```bash
unset CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_ENDPOINT_URL AWS_ENDPOINT_URL_S3
uv run iris --cluster=marin job run --cpu 1 --memory 2GB -- \
  python3 -c 'import os; print("ROLLOUT_OK", os.environ.get("IRIS_TASK_ID"))'
```

## 4. Finelog Hub Operations (and Turned-Down Grafana)

- **Finelog hub** runs on `marin-gpu_US-EAST-02A` in namespace `finelog-hub` (`deploy/finelog-marin-hub`, config `lib/finelog/config/marin-cw.yaml`).
- **Finelog spokes** run in namespace `iris` on each spoke (`finelog-cw-use02a`, `finelog-cw-rno2a`, `finelog-cw-use08a`) and forward to `https://finelog.oa.dev` using Ed25519 JWTs.
- **Grafana** is turned down; its CoreWeave Kubernetes manifest (`infra/grafana/k8s/cw-us-east-02a.yaml`, OpenBao VSO secrets, Cloudflare Access) is retained for future bring-up.

Check Finelog hub health:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
kubectl --context marin-gpu_US-EAST-02A -n finelog-hub get pods
```

## 5. OpenBao HA Operations (`namespace: openbao`)

OpenBao runs as a 3-node Raft cluster (`openbao-0`, `openbao-1`, `openbao-2`) pinned to the `cw-use02a-control-plane` Genoa node pool, with Vault Secrets Operator syncing `secret/*` into K8s Secrets.

Check cluster health and seal status:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
for pod in openbao-0 openbao-1 openbao-2; do
  echo "=== $pod ==="
  kubectl --context marin-gpu_US-EAST-02A -n openbao exec "$pod" -- \
    env BAO_ADDR=http://127.0.0.1:8200 bao status
done
```

### Unsealing after a pod restart

OpenBao uses 3-of-5 Shamir unseal shares held by distinct operators. If a pod restarts and reports `Sealed: true`, three share holders each run:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-<N> -- \
  env BAO_ADDR=http://127.0.0.1:8200 bao operator unseal
```

### Rotating secrets and taking a manual Raft snapshot

- Update KV secrets under `secret/` (`bao kv put secret/<path> ...`); Vault Secrets Operator refreshes mounted Kubernetes Secrets automatically on its refresh interval (or restart the target Deployment to pick up new env/file mounts immediately).
- Trigger an on-demand encrypted Raft snapshot to `s3://marin-us-east-02a/openbao-snapshots/`:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao create job \
  --from=cronjob/openbao-raft-snapshot "openbao-snapshot-manual-$(date +%Y%m%d%H%M)"
```

## 6. Managing Operators and Service Tokens

- **Add/remove OpenBao operators:** update `marin-openbao-config:operatorEmails` in `infra/openbao-config/Pulumi.cw-us-east-02a.yaml` and run `pulumi -C infra/openbao-config up --stack cw-us-east-02a` over a local port-forward to `svc/openbao-active`.
- **Add/rotate Iris service tokens:** create the service token in Cloudflare Zero Trust, map its `<client-id>.access` to `{ user_id: <friendly-name>, role: user|dashboard }` in `lib/iris/config/marin.yaml`, add `<friendly-name>` to `auth.allowed_submitters` in `lib/iris/config/cw-*.yaml` (if it submits jobs), and roll the ConfigMaps as in Section 3.

## 7. Pulumi State Adoption & Remaining Cutover Items

Export the Section 2 operator environment (`KUBECONFIG`, `AWS_*`, `PULUMI_CONFIG_PASSPHRASE`, and `CLOUDFLARE_API_TOKEN` when touching Cloudflare) before running any adoption command below. Always run `pulumi preview --diff` and stop on unexpected creates, replacements, or deletions.

### Adopting `marin-control-plane/cw-us-east-02a`

The live `cw-us-east-02a` control-plane resources were bootstrapped during cutover and need to be adopted into `s3://marin-iac-state` before flipping `enableDnsCutover`:

```bash
# 1. Initialize the stack on CoreWeave S3 if not yet created
pulumi -C infra/control-plane stack init cw-us-east-02a --secrets-provider=passphrase

# 2. Preview to enumerate existing resources that need import (NodePool, namespaces,
#    NetworkPolicies, OpenBao & VSO Helm releases, VaultConnection, snapshot CronJob,
#    and Cloudflare Access applications/policies)
pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff

# 3. Import live resources (individually or with --file <import-manifest.json>)
pulumi -C infra/control-plane import --stack cw-us-east-02a <type> <name> <provider-id>
```

Once `pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff` is clean with `enableDnsCutover: "false"`:

1. Set `marin-control-plane:enableDnsCutover: "true"` in `infra/control-plane/Pulumi.cw-us-east-02a.yaml`.
2. Import the four live Cloudflare DNS CNAME records (`openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`, `loom.oa.dev`) under `marin-control-plane` so Pulumi adopts them without recreating records.
3. Verify `pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff` shows zero unintended diffs, then run `pulumi -C infra/control-plane up --stack cw-us-east-02a`.

### Reconciling `infra/finelog` and `infra/buckets` on CoreWeave S3

- **`infra/finelog`** (`marin-cw` hub plus `cw-us-east-02a`, `cw-rno2a`, and `cw-us-east-08a` spokes):
  1. Initialize each stack on CoreWeave S3 with `--secrets-provider=passphrase` (or export from legacy GCS state and re-encrypt with `pulumi stack change-secrets-provider passphrase` so the stacks drop the old `gcpkms://` provider):

     ```bash
     for stack in marin-cw cw-us-east-02a cw-rno2a cw-us-east-08a; do
       pulumi -C infra/finelog stack init "$stack" --secrets-provider=passphrase
     done
     ```

  2. For stacks whose live Kubernetes Deployment/Service/PVC already exist in the cluster (such as `infra/finelog/Pulumi.marin-cw.yaml`), set `finelog:import=true` for the adoption pass, confirm `pulumi -C infra/finelog preview --stack <stack> --diff` shows adoption without replacing PVCs or Deployments, apply, and remove `finelog:import`.

- **`infra/buckets`** (`marin-buckets`, including `marin-iac-state`):
  1. Migrate or initialize `marin-buckets` on CoreWeave S3 with `--secrets-provider=passphrase` (export `COREWEAVE_API_TOKEN` and `CLOUDFLARE_API_TOKEN` per `infra/buckets/README.md`).
  2. Import the live `marin-iac-state` bucket, versioning configuration, and bucket policy into the `CoreweaveIacStateBucket` component (`iac-state` in `infra/buckets/__main__.py`) using provider ID `marin-iac-state`:

     ```bash
     pulumi -C infra/buckets import --stack marin-buckets \
       coreweave:index/objectStorageBucket:ObjectStorageBucket bucket-marin-iac-state marin-iac-state \
       --parent <iac-state-component-urn> --provider <coreweave-provider-urn>
     pulumi -C infra/buckets import --stack marin-buckets \
       coreweave:index/objectStorageBucketVersioning:ObjectStorageBucketVersioning versioning-marin-iac-state marin-iac-state \
       --parent <iac-state-component-urn> --provider <coreweave-provider-urn>
     pulumi -C infra/buckets import --stack marin-buckets \
       coreweave:index/objectStorageBucketPolicy:ObjectStorageBucketPolicy policy-marin-iac-state marin-iac-state \
       --parent <iac-state-component-urn> --provider <coreweave-provider-urn>
     ```

  3. Preview and reconcile `pulumi -C infra/buckets up --stack marin-buckets`, confirming `marin-iac-state` is protected (`protect=True`, `retain_on_delete=True`), versioned, and carries the restrictive policy.

### Remaining One-Time Manual Follow-Ups

1. **Rotate `cloudflare-oa-dns-token`:** after `infra/pulumi` applies ambient `CLOUDFLARE_API_TOKEN` (removing the token from Pulumi state), revoke the legacy `cloudflare-oa-dns-token` in Cloudflare Dashboard and mint a replacement scoped only to zone `169959d6aafcbfd77764b8efafa3a509` (DNS Edit) and account `74981a43be0de7712369306c7b19133d` (Zero Trust Access Edit). Store the replacement in OpenBao.
2. **Tighten the `marin-iac-state` and ops-prefix bucket policies:** first apply `infra/openbao-config` (`cw-us-east-02a`) so `cw-human` emits `cw_role=cw-human` and operators can mint `cw-operator` over port-forward (`BAO_ADDR=http://127.0.0.1:8200 bao login -method=oidc role=operator`). Wait at least one hour (`CW_OIDC_ROLE_TTL` and default credential duration are 3600s) before applying `infra/buckets` so any pre-existing `cw-human` tokens without a `cw_role` claim have expired. Before applying `infra/buckets`, mint `cw-operator` credentials (`eval "$(uv run python -m rigging.cw_oidc --bao-addr http://127.0.0.1:8200 --role cw-operator --format env)"`) and verify `aws s3 ls s3://marin-iac-state --endpoint-url https://cwobject.com` succeeds (confirming CoreWeave's exchange accepts `cwobject-operator`). Run `pulumi -C infra/buckets up --stack marin-buckets` using those `cw-operator` credentials (or a direct operator key) — never `cw-human`, which would be denied mid-run before releasing the Pulumi state lock. Because `marin-iac-state` and the shared data buckets live in the same `infra/buckets` stack, merge and apply the `marin-iac-state` change (and verify live `StringNotEquals` evaluation) before merging the data-bucket ops-prefix denies — or apply `marin-iac-state` alone first with `--target 'urn:pulumi:marin-buckets::marin-buckets::marin:buckets:CoreweaveIacStateBucket$coreweave:index/objectStorageBucketPolicy:ObjectStorageBucketPolicy::policy-marin-iac-state'`. Once active, Belay and all non-operator OpenBao OIDC roles (including `cw-human` and `cw-task-user`) are denied `s3:*` on `marin-iac-state` and on ops prefixes (`openbao-snapshots/*`, `iris/*/state/*`, `finelog/*`).
3. **Bring up Grafana (deferred):** Grafana is currently turned down. When ready to bring it back up, apply `infra/grafana/k8s/cw-us-east-02a.yaml`, point the `grafana.oa.dev` CNAME at the `cw-us-east-02a` Traefik LoadBalancer (`control-plane.208261-marin-gpu.coreweave.app`), and verify Cloudflare Access gates it.
4. **Migrate control-plane pods off the temporary static S3 key onto OpenBao OIDC WIF:** move `iris-hub`, `finelog-hub`, and `openbao-raft-snapshot` onto short-lived S3 credentials minted through OpenBao Identity OIDC (`cw-iris-hub`, `cw-finelog-hub`, `cw-openbao-backup`), confirm snapshots and state writes succeed, and revoke the temporary static S3 key in CoreWeave Console.
5. **Revoke the OpenBao root token:** once every operator in `marin-openbao-config:operatorEmails` verifies `bao login -method=oidc -role=operator` grants `operator-admin` over port-forward, revoke the initial bootstrap root token (`bao token revoke -self`).
