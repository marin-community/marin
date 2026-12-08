# CoreWeave Control-Plane Operations

Operator runbook for deploying and maintaining the CoreWeave control plane on `cw-us-east-02a` (`openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`, `grafana`) and the CoreWeave Iris/Finelog spokes (`cw-us-east-02a`, `cw-rno2a`, `cw-us-east-08a`, `cw-us-west-04a`).

For end-user CLI login and job submission, see [CoreWeave User Migration](coreweave-user-migration.md). For cluster-level node, Kueue, and networking details, see `lib/iris/docs/coreweave.md` and `infra/pulumi.md`.

## 1. Operator Prerequisites

Operators need:

1. **CoreWeave kubeconfig** at `~/.kube/coreweave-iris` with contexts:
   - `marin-gpu_US-EAST-02A` (`cw-us-east-02a` — hosts control plane + spoke)
   - `marin-rn02a_RNO2A` (`cw-rno2a` spoke)
   - `marin-us-east-08a_US-EAST-08A` (`cw-us-east-08a` spoke)
   - `marin_US-WEST-04A` (`cw-us-west-04a` repeatable test cluster, namespace `iris-ci`; `iris-ci` retired as a standing CI spoke)
2. **Cloudflare Access CLI** (`brew install cloudflared`) and an `@openathena.ai` account listed in `openbaoOperatorEmails` in `infra/control-plane/Pulumi.cw-us-east-02a.yaml` (plus the live Cloudflare Access policy for `openbao.oa.dev`).
3. **OpenBao CLI** (`brew install openbao`) and **Pulumi CLI** (`brew install pulumi`).

Authenticate to Iris and OpenBao:

```bash
cloudflared access login https://iris.oa.dev
cloudflared access login https://openbao.oa.dev

# Browser OIDC login to OpenBao (grants the `operator-admin` policy)
export BAO_ADDR=https://openbao.oa.dev
bao login -method=oidc
```

## 2. Running Pulumi Against CoreWeave S3

Active Pulumi projects (`infra/control-plane`, `infra/loom-cw`, `infra/finelog`, `infra/pulumi`, `infra/pulumi/github`, `infra/buckets`) store state in CoreWeave S3 (`s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`) using virtual-hosted addressing and passphrase encryption. The shared passphrase lives in OpenBao at `secret/marin/pulumi`.

Export operator credentials into your shell before running `pulumi preview` or `pulumi up`:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
export AWS_REGION="us-east-02a"
export AWS_ENDPOINT_URL_S3="https://cwobject.com"

# Mint short-lived CoreWeave S3 credentials through Iris
CREDS="$(uv run iris --cluster=marin auth cw-s3-creds --duration 3600)"
export AWS_ACCESS_KEY_ID="$(python3 -c 'import sys,json; print(json.load(sys.stdin)["AccessKeyId"])' <<< "$CREDS")"
export AWS_SECRET_ACCESS_KEY="$(python3 -c 'import sys,json; print(json.load(sys.stdin)["SecretAccessKey"])' <<< "$CREDS")"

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

Task pods launch their `log-shipper` sidecar from `controller.image` inside each spoke's `cm/iris-cluster-config`. Always roll the controller image across:

1. `cm/iris-cluster-config` (`controller.image`) on every spoke,
2. `deploy/iris-controller` and `ds/iris-node-agent` on every spoke, and
3. `cm/iris-hub-config` + `deploy/iris-hub-controller` on `cw-us-east-02a` (`namespace: iris-hub`).

### Build and push an immutable `linux/amd64` digest

```bash
TAG="rollout-$(date +%Y%m%d-%H%M)-amd64"
docker buildx build --platform linux/amd64 --target controller \
  --build-arg CARGO_PROFILE=fast \
  -f lib/iris/Dockerfile \
  -t "ghcr.io/marin-community/iris-controller:${TAG}" \
  --push .

DIGEST="$(docker buildx imagetools inspect "ghcr.io/marin-community/iris-controller:${TAG}" \
  --format '{{json .Manifest}}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["digest"])')"
IMG="ghcr.io/marin-community/iris-controller:${TAG}@${DIGEST}"
echo "Pushed: ${IMG}"
```

### Update ConfigMaps (spokes first, then hub)

Spoke `cm/iris-cluster-config` holds live `defaults.task_env` (`AWS_ENDPOINT_URL=http://cwlota.com`, `FSSPEC_S3`, etc.) and scale groups — patch `controller.image` and `auth.allowed_submitters` in place rather than overwriting the ConfigMap wholesale:

```bash
IMG="$IMG" uv run python - <<'PY'
import json, os, subprocess
from iris.cluster.config import load_config

img = os.environ["IMG"]
kcfg = os.path.expanduser("~/.kube/coreweave-iris")
spokes = [
    ("marin-gpu_US-EAST-02A", "iris", "lib/iris/config/cw-us-east-02a.yaml"),
    ("marin-rn02a_RNO2A", "iris", "lib/iris/config/cw-rno2a.yaml"),
    ("marin-us-east-08a_US-EAST-08A", "iris", "lib/iris/config/cw-us-east-08a.yaml"),
    ("marin_US-WEST-04A", "iris-ci", "lib/iris/config/cw-us-west-04a.yaml"),
]

def patch_cm(ctx: str, ns: str, cm: str, cfg_json: str) -> None:
    subprocess.run(
        ["kubectl", "--kubeconfig", kcfg, "--context", ctx, "-n", ns,
         "patch", "cm", cm, "--type=merge", "-p", json.dumps({"data": {"config.json": cfg_json}})],
        check=True,
    )

for ctx, ns, yaml_path in spokes:
    repo = load_config(yaml_path)
    live = json.loads(subprocess.check_output(
        ["kubectl", "--kubeconfig", kcfg, "--context", ctx, "-n", ns,
         "get", "cm", "iris-cluster-config", "-o", "jsonpath={.data.config\\.json}"],
        text=True,
    ))
    live.setdefault("controller", {})["image"] = img
    live.setdefault("auth", {})["allowed_submitters"] = list(repo.auth.allowed_submitters)
    patch_cm(ctx, ns, "iris-cluster-config", json.dumps(live))

hub_json = load_config("lib/iris/config/marin.yaml").model_dump_json(exclude_none=True)
patch_cm("marin-gpu_US-EAST-02A", "iris-hub", "iris-hub-config", hub_json)
PY
```

### Roll workloads and wait for readiness

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"

for pair in \
  "marin-gpu_US-EAST-02A iris" \
  "marin-rn02a_RNO2A iris" \
  "marin-us-east-08a_US-EAST-08A iris" \
  "marin_US-WEST-04A iris-ci"; do
  ctx=${pair% *}; ns=${pair#* }
  kubectl --context "$ctx" -n "$ns" set image deploy/iris-controller iris-controller="$IMG"
  kubectl --context "$ctx" -n "$ns" set image ds/iris-node-agent iris-node-agent="$IMG"
done

kubectl --context marin-gpu_US-EAST-02A -n iris-hub \
  set image deploy/iris-hub-controller iris-controller="$IMG"

for pair in \
  "marin-gpu_US-EAST-02A iris" \
  "marin-rn02a_RNO2A iris" \
  "marin-us-east-08a_US-EAST-08A iris" \
  "marin_US-WEST-04A iris-ci"; do
  ctx=${pair% *}; ns=${pair#* }
  kubectl --context "$ctx" -n "$ns" rollout status deploy/iris-controller --timeout=180s
done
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

### Repeatable CoreWeave test cluster (`cw-us-west-04a`)

`marin_US-WEST-04A` (namespace `iris-ci`, config [cw-us-west-04a.yaml](../../lib/iris/config/cw-us-west-04a.yaml)) is reserved for repeatable CoreWeave end-to-end tests instead of a standing CI spoke. It hosts a control-plane node (`marin.oa.dev/control-plane=true`), a GPU worker node (`iris-ci-h100-8x`), Kueue `ClusterQueue/iris-cq`, `RuntimeClass/iris-ci-gvisor-cpu`, and live OpenBao Kubernetes auth (`k8s-cw-us-west-04a` / `iris-spoke-cw-us-west-04a`, projected token audience `vault`).

To verify per-job CoreWeave S3 credential brokering, rotation, isolation, sandbox stripping, and post-completion revocation end to end from any checkout without pushing a Docker image:

```bash
uv run python lib/iris/tests/e2e/cw_storage_creds_smoke.py \
  --ttl-seconds 120 --duration-seconds 140 --poll-interval 15
```

Pass `--image ghcr.io/marin-community/iris-controller:<tag>` to test a pre-built image instead of the checkout ConfigMap overlay, or `--no-teardown` to keep the ephemeral `iris-test-hub` and `iris-controller` Deployments running for inspection. By default the runner tears down its Deployments, ConfigMaps, Secrets, and test pods on exit.

## 4. Finelog and Grafana Operations

- **Finelog hub** runs on `marin-gpu_US-EAST-02A` in namespace `finelog-hub` (`deploy/finelog-marin-hub`, config `lib/finelog/config/marin-cw.yaml`).
- **Finelog spokes** run in namespace `iris` on each spoke (`finelog-cw-use02a`, `finelog-cw-rno2a`, `finelog-cw-use08a`) and forward to `https://finelog.oa.dev` using Ed25519 JWTs.
- **Grafana** runs on `marin-gpu_US-EAST-02A` in namespace `grafana` (`deploy/grafana`, manifest `infra/grafana/k8s/cw-us-east-02a.yaml`), with credentials synced from OpenBao via Vault Secrets Operator (`VaultStaticSecret`).

Check Finelog hub and Grafana health:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
kubectl --context marin-gpu_US-EAST-02A -n finelog-hub get pods
kubectl --context marin-gpu_US-EAST-02A -n grafana get pods,vaultstaticsecret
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

- **Add/remove OpenBao operators:** update `marin-control-plane:openbaoOperatorEmails` in `infra/control-plane/Pulumi.cw-us-east-02a.yaml` and run `pulumi -C infra/control-plane up --stack cw-us-east-02a` (or update the `openbao.oa.dev` Access policy in Cloudflare Zero Trust Dashboard to match).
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
2. **Tighten the `marin-iac-state` bucket policy:** apply the explicit-deny policy from `infra/pulumi/src/iac/buckets/coreweave.py` via `infra/buckets` (or CoreWeave Console if needed ahead of `infra/buckets` reconciliation) so Belay and all workload OIDC roles (`cw-task-user`, `cw-task-belay`, `cw-iris-hub`, `cw-iris-spoke`, `cw-finelog-hub`, `cw-finelog-spoke`, `cw-openbao-backup`) are explicitly denied `s3:*` on `marin-iac-state` and `marin-iac-state/*`, overriding CoreWeave's org-wide `admin-use-bucket-go-fast` policy. Once active, operators running Pulumi should mint S3 credentials with `cw-human` (`eval "$(uv run python -m rigging.cw_oidc --role cw-human --format env)"`) or direct operator credentials rather than `iris auth cw-s3-creds` (which mints `cw-task-user`).
3. **Cut over `grafana.oa.dev` DNS and Cloudflare Access:** point the `grafana.oa.dev` CNAME at the `cw-us-east-02a` Traefik LoadBalancer (`control-plane.208261-marin-gpu.coreweave.app`) and verify Cloudflare Access gates the CoreWeave Grafana deployment (`infra/grafana/k8s/cw-us-east-02a.yaml`).
4. **Migrate control-plane pods off the temporary static S3 key onto OpenBao OIDC WIF:** move `iris-hub`, `finelog-hub`, and `openbao-raft-snapshot` onto short-lived S3 credentials minted through OpenBao Identity OIDC (`cw-iris-hub`, `cw-finelog-hub`, `cw-openbao-backup`), confirm snapshots and state writes succeed, and revoke the temporary static S3 key in CoreWeave Console.
5. **Revoke the OpenBao root token:** once every operator in `openbaoOperatorEmails` verifies `bao login -method=oidc` grants `operator-admin`, revoke the initial bootstrap root token (`bao token revoke -self`).
