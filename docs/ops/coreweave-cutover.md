# CoreWeave Control-Plane Cutover & Containment Runbook

**TL;DR:** Emergency same-day runbook to contain `hai-gcp-models`, revoke and rotate exposed credentials,
stand up the clean control plane + 3-node OpenBao HA on CoreWeave `cw-us-east-02a`, cut over Finelog Hub,
Iris Hub, and Loom off GCP, and verify isolation before reopening traffic. For end-user CLI and S3
migration steps, see [Migrating to the CoreWeave Control Plane](coreweave-user-migration.md).

**Target architecture on `cw-us-east-02a` (`marin-gpu_US-EAST-02A`):**

| Plane / Service | Namespace | Host | Auth / Exposure | State / Secrets |
| --- | --- | --- | --- | --- |
| Control-plane NodePool | `cw-use02a-control-plane` | — | Tainted `marin.oa.dev/control-plane=true:NoSchedule` | 3x `cd-gp-a192-genoa`, no `iris.kueue=true` |
| OpenBao HA + VSO | `openbao` | `openbao.oa.dev` | DNS-only HTTPS-only Traefik machine/CLI allowlist (CoreWeave-spoke IPAllowList on spoke routes; UI & admin APIs require `kubectl port-forward`); remote spokes via stateless CKS OIDC `jwt` auth | Raft PVCs + 6h S3 snapshots (`s3://marin-us-east-02a/openbao-snapshots` via `cwobject.com`) |
| Finelog Hub (`marin-cw`) | `finelog-hub` | `finelog.oa.dev` | Per-cluster Ed25519 JWT (`aud="finelog"`, evaluated first) + loopback-only CIDR | CoreWeave S3 `s3://marin-us-east-02a/finelog/marin-hub-v2` (LOTA) + node-local NVMe |
| Iris Hub (`marin`) | `iris-hub` | `iris.oa.dev` | Cloudflare Access (`openathena.ai` + Service Tokens), native Rust RS256 (`CfAccessVerifier`) + Traefik Cloudflare IP allowlist (no Cloudflare Tunnel) | Node-local NVMe (`emptyDir`) SQLite state (not `shared-vast` NFS) + S3 checkpoints (`s3://marin-us-east-02a/iris/marin-hub/state`), OpenBao |
| Loom (`infra/loom-cw`) | `loom` | `loom.oa.dev` | GitHub Org (`Open-Athena:188075292`), `/metrics` blocked | Fresh `loom-state` PVC + ephemeral DinD, OpenBao VSO |
| Pulumi state | — | — | R2 token (`AWS_*` env) | Cloudflare R2 `s3://marin-iac-state` (off `gs://marin-iac-state`) |

**Operator prerequisites:** `gcloud`, `gh`, `kubectl`, `pulumi`, `bao`, `jq`, `curl`, `uv`, `docker`, CoreWeave Console/API access (org `208261`), Cloudflare Dashboard/API access (account `74981a43be0de7712369306c7b19133d`, zone `169959d6aafcbfd77764b8efafa3a509`), and 5 operators on-call to hold 3-of-5 OpenBao Shamir shares.

---

## Phase 0 — Containment (0–2h)

Stop lateral movement and freeze compromised surfaces before provisioning new credentials.

### 0.1 Freeze `hai-gcp-models` (project number `748532799086`)

```bash
export GCP_PROJECT="hai-gcp-models"
export GCP_PROJECT_NUM="748532799086"

# 1. Disable default Compute Engine SA and legacy Loom VM SA
gcloud iam service-accounts disable "${GCP_PROJECT_NUM}-compute@developer.gserviceaccount.com" \
  --project="${GCP_PROJECT}" --quiet
gcloud iam service-accounts disable "loom-vm@${GCP_PROJECT}.iam.gserviceaccount.com" \
  --project="${GCP_PROJECT}" --quiet

# 2. Enforce OS Login and block project-wide SSH keys; strip legacy project ssh-keys metadata
gcloud compute project-info add-metadata \
  --project="${GCP_PROJECT}" \
  --metadata=enable-oslogin=TRUE,block-project-ssh-keys=TRUE
gcloud compute project-info remove-metadata \
  --project="${GCP_PROJECT}" \
  --keys=ssh-keys,sshKeys || true

# 3. Preserve a forensic snapshot of loom-hyperdisk BEFORE stopping, then stop legacy VMs
#    (NEVER mount or reuse loom-hyperdisk on CoreWeave.)
gcloud compute snapshots create "forensic-loom-hyperdisk-$(date -u +%Y%m%d%H%M)" \
  --project="${GCP_PROJECT}" \
  --source-disk=loom-hyperdisk \
  --source-disk-zone=us-central1-a \
  --storage-location=us-central1

# Stop GCE Loom, Iris controller, Finelog VM, and all running dev VMs
gcloud compute instances list --project="${GCP_PROJECT}" --filter="status=RUNNING" \
  --format="value(name,zone)" | while read -r inst zone; do
    echo "Stopping GCE instance ${inst} (${zone})"
    gcloud compute instances stop "${inst}" --zone="${zone}" --project="${GCP_PROJECT}" --quiet
done

# Stop active GCP TPU VMs across zones
for zone in us-central1-a us-central2-b us-east1-d us-east5-a us-east5-b europe-west4-a europe-west4-b; do
  gcloud compute tpus tpu-vm list --project="${GCP_PROJECT}" --zone="${zone}" \
    --format="value(name)" 2>/dev/null | while read -r tpu; do
      echo "Stopping TPU ${tpu} (${zone})"
      gcloud compute tpus tpu-vm stop "${tpu}" --zone="${zone}" --project="${GCP_PROJECT}" --quiet
  done
done

# 4. Audit and disable broad Workload Identity Federation pools/providers and user-managed SA keys
gcloud iam workload-identity-pools list --location=global --project="${GCP_PROJECT}" \
  --format="table(name,state)"
# For each broad pool/provider binding found:
# gcloud iam workload-identity-pools providers update-oidc <PROVIDER> \
#   --workload-identity-pool=<POOL> --location=global --project="${GCP_PROJECT}" --disabled

gcloud iam service-accounts list --project="${GCP_PROJECT}" --format="value(email)" | while read -r sa; do
  keys="$(gcloud iam service-accounts keys list --iam-account="${sa}" --project="${GCP_PROJECT}" \
    --managed-by=user --format="value(name)")"
  if [[ -n "${keys}" ]]; then
    echo "USER KEYS ON ${sa}:"
    echo "${keys}"
  fi
done
# Delete exposed user-managed JSON keys:
# gcloud iam service-accounts keys delete <KEY_ID> --iam-account=<SA_EMAIL> --project="${GCP_PROJECT}" --quiet
```

### 0.2 Lock GitHub org & repository Actions secrets

```bash
# 1. Inspect current org and repo secrets
gh secret list --org marin-community
gh secret list --repo marin-community/marin

# 2. Delete retired GCP SA key secrets immediately
for name in GCP_SA_KEY GCP_ARTIFACT_REPOSITORY_SA_KEY GCP_SA_LOGGING_KEY \
            IRIS_CI_GCP_SA_KEY MARIN_CD_CLOUD_RUN_SA_KEY NEW_GCP_JSON MARIN_SSH_KEY; do
  gh secret delete "${name}" --repo marin-community/marin || true
done

# 3. Create/verify protected `production` environment restricted to `main` + required reviewers
gh api -X PUT repos/marin-community/marin/environments/production \
  -f deployment_branch_policy[protected_branches]=true \
  -f deployment_branch_policy[custom_branch_policies]=false

# 4. Require maintainer approval for all outside-collaborator fork PR workflows
gh api -X PUT orgs/marin-community/actions/permissions/fork-pr-contributor-approval \
  -f approval_policy=all_external_contributors

# 5. Remove broad org/repo copies of high-privilege secrets once rotated into the `production`
#    environment (or replaced with OpenBao GitHub OIDC `auth/github/role/ci-main`):
#    CW_KUBECONFIG, CW_ACCESS_KEY_ID, CW_SECRET_ACCESS_KEY, CLAUDE_CODE_OAUTH_TOKEN,
#    LOOM_TRIGGER_GH_TOKEN, OPENAI_API_KEY, HF_TOKEN, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY
```

### 0.3 Revoke exposed third-party credentials

Execute all four revocations before moving to Phase 1:

1. **`OA_GITHUB_APP_PRIVATE_KEY`** (GitHub Org Settings → Developer settings → GitHub Apps): revoke every existing private key; generate a fresh key only when loading into OpenBao / protected GitHub Environment.
2. **`loom-oa-dev` GitHub App**: revoke all private keys, delete/rotate OAuth client secret and webhook secret, and **Suspend** the app installation until Phase 3 verification passes.
3. **`CLAUDE_CODE_OAUTH_TOKEN`** (Anthropic Console / Claude settings): revoke the existing long-lived token; mint fresh tokens in Phase 3 directly into OpenBao (`secret/loom/profiles/*/env`).
4. **`CLOUDFLARE_TOKEN` / `cloudflare-oa-dns-token`** (Cloudflare Dashboard → My Profile → API Tokens): revoke the exposed token immediately; mint a narrow replacement token scoped only to zone `169959d6aafcbfd77764b8efafa3a509` (DNS Edit) + account `74981a43be0de7712369306c7b19133d` (Zero Trust Access Edit).

### 0.4 Strip `admin-use-bucket-go-fast` and rotate CoreWeave tokens & S3 keys

1. **Strip `admin-use-bucket-go-fast`:** In CoreWeave Cloud Console (org `208261`) → Object Storage → Access Policies, remove all wildcard/group attachments from `admin-use-bucket-go-fast` (or delete the policy) so per-bucket policies and least-privilege user policies hold without blanket overrides.
2. **Rotate CoreWeave API / kubeconfig tokens:** In CoreWeave Console → Tokens, revoke old `cwtoken-*` entries (including `loom-token`, `ops-loom-token`, `readonly-ops-token`, and operator admin tokens). Mint fresh tokens, download the new kubeconfig to `~/.kube/coreweave-iris` (`chmod 600`), and verify contexts:
   ```bash
   export KUBECONFIG="${HOME}/.kube/coreweave-iris"
   for ctx in marin-gpu_US-EAST-02A marin-gpu_RNO2A marin-gpu_US-EAST-08A marin-gpu_US-WEST-04A; do
     kubectl --context "${ctx}" get nodes -o name | head -n 3
   done
   ```
3. **Rotate CoreWeave S3 access keys:** Revoke exposed S3 key pairs for CI, Iris controller storage, operator shells, and Belay (`coreweave/unAfPLe6TaiRmJsewaUog`; note: rotating Belay's key requires temporarily lifting its org management deny per `infra/pulumi/src/iac/buckets/coreweave.py`, then re-applying `infra/buckets`). Store replacement keys only in OpenBao during Phase 1/3.

---

## Phase 1 — Control-Plane + OpenBao (`infra/control-plane`)

### 1.1 Configure R2 Pulumi state backend & deploy `infra/control-plane`

```bash
uv sync --all-packages --extra deploy

export KUBECONFIG="${HOME}/.kube/coreweave-iris"
export AWS_ENDPOINT_URL_S3="https://74981a43be0de7712369306c7b19133d.r2.cloudflarestorage.com"
export AWS_REGION="auto"
export AWS_ACCESS_KEY_ID="<fresh-r2-pulumi-state-key-id>"
export AWS_SECRET_ACCESS_KEY="<fresh-r2-pulumi-state-key-secret>"
export CLOUDFLARE_API_TOKEN="<fresh-narrow-cloudflare-token>"

# Initialize stack on R2 off legacy GCP KMS (passphrase on Day 1; Day-2 KMS auto-unseal later)
pulumi -C infra/control-plane stack select cw-us-east-02a --create --secrets-provider=passphrase

# Confirm enableDnsCutover is still false in infra/control-plane/Pulumi.cw-us-east-02a.yaml
pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff
pulumi -C infra/control-plane up --stack cw-us-east-02a

# Verify tainted control-plane NodePool, namespaces, OpenBao pods, and VSO
kubectl --context marin-gpu_US-EAST-02A get nodes -l marin.oa.dev/control-plane=true -o wide
kubectl --context marin-gpu_US-EAST-02A -n openbao get pods -o wide
kubectl --context marin-gpu_US-EAST-02A -n openbao get vaultconnections.secrets.hashicorp.com
```

### 1.2 Initialize and unseal 3-node OpenBao HA

Have 5 operators ready to receive one Shamir share each over encrypted out-of-band channels (never write shares to disk or chat logs):

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- \
  bao operator init -key-shares=5 -key-threshold=3

# Unseal openbao-0 first (leader), then openbao-1 and openbao-2 (auto-join Raft)
for pod in openbao-0 openbao-1 openbao-2; do
  echo "=== Unsealing ${pod} (enter 3 distinct Shamir shares) ==="
  for _ in 1 2 3; do
    kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it "${pod}" -- bao operator unseal
  done
done

# Confirm 3-node Raft quorum (1 leader + 2 followers)
kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- bao operator raft list-peers
```

### 1.3 Run `infra/control-plane/openbao/bootstrap.sh`

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao port-forward svc/openbao-active 8200:8200 &
PF_PID=$!
trap 'kill "${PF_PID}" 2>/dev/null || true' EXIT

export BAO_ADDR="http://127.0.0.1:8200"
export BAO_TOKEN="<initial-root-token>"

# Optional: configure operator OIDC immediately
export OIDC_DISCOVERY_URL="https://accounts.google.com"
export OIDC_CLIENT_ID="<oidc-client-id>"
export OIDC_CLIENT_SECRET="<oidc-client-secret>"
export OIDC_OPERATOR_GROUP="Open-Athena:operators"

# Remote CKS spoke clusters authenticate statelessly via OpenBao `jwt` auth
# against each cluster's public CKS OIDC issuer (not Kubernetes TokenReview,
# because CoreWeave public API endpoints sit behind Cloudflare edge auth):
#   export K8S_CW_RNO2A_OIDC_ISSUER="https://oidc.cks.coreweave.com/id/<uuid>"
#   export K8S_CW_US_EAST_08A_OIDC_ISSUER="https://oidc.cks.coreweave.com/id/<uuid>"
#   export K8S_CW_US_WEST_04A_OIDC_ISSUER="https://oidc.cks.coreweave.com/id/<uuid>"

./infra/control-plane/openbao/bootstrap.sh

# Configure CoreWeave Organization Access Policy for OpenBao OIDC WIF:
#   - Exchange endpoint: POST https://api.coreweave.com/v1/cwobject/temporary-credentials/oidc
#     request JSON:  {"orgId": "208261", "oidcToken": "<jwt>", "durationSeconds": 3600}
#     response keys: accessKeyId, secretKey, expiry
#   - Policy principal format: role/https://openbao.oa.dev/v1/identity/oidc:*
#   - Action / resource: cwobject:CreateAccessKeyOIDC on *

# Provision narrow snapshot backup credentials and smoke-test 6-hourly Raft snapshot CronJob
kubectl --context marin-gpu_US-EAST-02A -n openbao create secret generic openbao-r2-backup-creds \
  --from-literal=access_key_id="<r2-backup-key-id>" \
  --from-literal=secret_access_key="<r2-backup-key-secret>"
kubectl --context marin-gpu_US-EAST-02A -n openbao create job \
  --from=cronjob/openbao-raft-snapshot openbao-raft-snapshot-smoke
kubectl --context marin-gpu_US-EAST-02A -n openbao logs -f job/openbao-raft-snapshot-smoke --all-containers
```

### 1.4 Seed initial OpenBao KV-v2 secrets

Load freshly rotated credentials directly into OpenBao (never write plaintext secret files into the repo):

```bash
# Shared principal directory (read by iris-hub and iris-spoke-*)
bao kv put secret/shared/principal-directory \
  IRIS_PRINCIPAL_DIRECTORY=@/tmp/iris-principal-directory.json

# Iris Hub secrets (keys generated in Phase 2.2)
bao kv put secret/iris/hub/controller \
  IRIS_STORAGE_CREDENTIALS=@/tmp/cw-iris-hub-s3.json

# Finelog Hub R2 archive credentials
bao kv put secret/finelog/hub/env \
  R2_KEY_ID="<r2-finelog-hub-key-id>" \
  R2_KEY_SECRET="<r2-finelog-hub-key-secret>"

# Grafana bridge Cloudflare Access Service Token (from infra/control-plane outputs)
GRAFANA_CF_ID="$(pulumi -C infra/control-plane stack output --json serviceTokenClientIds | jq -r '.["iris-grafana"]')"
GRAFANA_CF_SECRET="$(pulumi -C infra/control-plane stack output --show-secrets --json serviceTokenClientSecrets | jq -r '.["iris-grafana"]')"
bao kv put secret/grafana/iris-bridge \
  CF_ACCESS_CLIENT_ID="${GRAFANA_CF_ID}" \
  CF_ACCESS_CLIENT_SECRET="${GRAFANA_CF_SECRET}"

# Scrub temporary local files
rm -f /tmp/iris-principal-directory.json /tmp/cw-iris-hub-s3.json
```

Once operator OIDC login (`bao login -method=oidc`) succeeds, revoke the initial root token:

```bash
bao token revoke -self
```

### 1.5 Migrate Pulumi state from `gs://marin-iac-state` to R2 `s3://marin-iac-state`

Migrate each active stack snapshot off GCS, verify zero unintended diffs, then revoke GCS state bucket writes:

```bash
# Example for each active project/stack (repeat for infra/finelog, infra/buckets, infra/pulumi, etc.)
migrate_stack() {
  local dir="$1"
  local stack="$2"
  # Export from legacy GCS backend
  (cd "${dir}" && pulumi login gs://marin-iac-state && pulumi stack export --stack "${stack}" --file "/tmp/${stack}.state.json")
  # Import into R2 backend (AWS_ENDPOINT_URL_S3 / AWS_* set in 1.1)
  (cd "${dir}" && pulumi login s3://marin-iac-state && \
    pulumi stack init "${stack}" --secrets-provider=passphrase && \
    pulumi stack import --stack "${stack}" --file "/tmp/${stack}.state.json" && \
    pulumi preview --stack "${stack}")
  rm -f "/tmp/${stack}.state.json"
}

migrate_stack infra/finelog cw-us-east-02a
migrate_stack infra/finelog cw-rno2a
migrate_stack infra/finelog cw-us-east-08a
```

After all active stacks pass `pulumi preview` against `s3://marin-iac-state`, remove write IAM bindings on `gs://marin-iac-state` in `hai-gcp-models`.

---

## Phase 2 — Finelog Hub & Iris Hub Cutover

### 2.1 Deploy Finelog Hub (`marin-cw`) and rotate regional signing keys

1. **Rotate per-cluster Ed25519 Finelog forwarding keys** (`cw-rno2a`, `cw-us-east-02a`, `cw-us-east-08a`):
   ```bash
   for cluster in cw-rno2a cw-us-east-02a cw-us-east-08a; do
     openssl genpkey -algorithm ED25519 -out "/tmp/finelog-${cluster}.pem"
     openssl pkey -in "/tmp/finelog-${cluster}.pem" -pubout -out "/tmp/finelog-${cluster}.pub.pem"
     bao kv put "secret/finelog/spokes/${cluster}/signing" \
       FINELOG_SIGNING_KEY=@"/tmp/finelog-${cluster}.pem"
     echo "=== Public key for ${cluster} (add to lib/finelog/config/marin-cw.yaml) ==="
     cat "/tmp/finelog-${cluster}.pub.pem"
     rm -f "/tmp/finelog-${cluster}.pem" "/tmp/finelog-${cluster}.pub.pem"
   done
   ```
   Update `auth[0].keys` in `lib/finelog/config/marin-cw.yaml` with the new public keys (keep old keys only during the short drain overlap if needed, then remove them immediately after rollout).
2. **Create `finelog-hub-secrets` (via VSO or `finelog deploy sync-secret`) and deploy `marin-cw`:**
   ```bash
   export KUBECONFIG="${HOME}/.kube/coreweave-iris"
   uv run --frozen --package marin-finelog finelog deploy sync-secret marin-cw
   uv run marin-deploy finelog rollout marin-cw
   kubectl --context marin-gpu_US-EAST-02A -n finelog-hub rollout status deployment/finelog-marin-hub
   ```
3. **Sync rotated signing keys to each regional forwarder and restart pods:**
   ```bash
   for cluster in cw-us-east-02a cw-rno2a cw-us-east-08a; do
     uv run --frozen --package marin-finelog finelog deploy sync-secret "${cluster}"
     uv run marin-deploy finelog rollout "${cluster}"
   done
   ```
4. **Verify `finelog-marin-hub` behind Traefik before DNS flip:**
   ```bash
   curl -fsS --resolve "finelog.oa.dev:443:$(dig +short control-plane.208261-marin-gpu.coreweave.app | head -n1)" \
     https://finelog.oa.dev/health
   ```

### 2.2 Deploy Iris Hub (`marin`) and harden all CoreWeave spokes

Iris Hub runs behind Cloudflare Access using native Rust RS256 JWT verification (`CfAccessVerifier` in `lib/iris/rust/src/auth.rs`) paired with a Traefik Cloudflare IP allowlist (no Cloudflare Tunnel). CoreWeave Iris controllers keep SQLite state on node-local NVMe (`emptyDir`) rather than `shared-vast` NFS, with durable S3 checkpoints (`storage.remote_state_dir`).

1. **Verify Cloudflare Access AUD tag and service tokens in `lib/iris/config/marin.yaml`:**
   ```bash
   IRIS_CF_AUD="$(pulumi -C infra/control-plane stack output irisAccessAud)"
   echo "Set auth.cf_access.audience in lib/iris/config/marin.yaml to: ${IRIS_CF_AUD}"
   ```
   Also register the `iris-grafana`, `iris-loom`, and `iris-ci` service-token Client IDs from `pulumi -C infra/control-plane stack output --json serviceTokenClientIds` under `auth.cf_access.service_tokens` in `lib/iris/config/marin.yaml` with least-privilege roles.
2. **Rotate Ed25519 Iris signing keys across hub + all CoreWeave spokes:**
   ```bash
   for target in hub cw-us-east-02a cw-rno2a cw-us-east-08a cw-us-west-04a; do
     openssl genpkey -algorithm ED25519 -out "/tmp/iris-${target}.pem"
     openssl pkey -in "/tmp/iris-${target}.pem" -pubout -out "/tmp/iris-${target}.pub.pem"
     if [[ "${target}" == "hub" ]]; then
       bao kv patch secret/iris/hub/controller IRIS_SIGNING_KEY=@"/tmp/iris-hub.pem"
     else
       bao kv put "secret/iris/spokes/${target}/controller" IRIS_SIGNING_KEY=@"/tmp/iris-${target}.pem"
     fi
     echo "=== Iris public key (${target}) ==="
     cat "/tmp/iris-${target}.pub.pem"
     rm -f "/tmp/iris-${target}.pem" "/tmp/iris-${target}.pub.pem"
   done
   ```
   Update `auth.federation_peers.marin` in `lib/iris/config/cw-{us-east-02a,rno2a,us-east-08a,us-west-04a}.yaml` with the new hub public key, and confirm every spoke sets loopback-only `trusted_cidrs: [127.0.0.1/32, "::1/128"]`.
3. **Update CoreWeave spoke federation `ipAllowList` to the new `cw-us-east-02a` hub egress IP** (replacing legacy GCP `34.27.183.11`), then start/redeploy hub and spokes:
   ```bash
   # Deploy Iris Hub on cw-us-east-02a control-plane NodePool (namespace `iris-hub`)
   uv run iris --cluster=marin cluster start
   kubectl --context marin-gpu_US-EAST-02A -n iris-hub get pods -o wide

   # Redeploy all CoreWeave spokes with loopback-only trusted_cidrs and rotated keys
   for spoke in cw-us-east-02a cw-rno2a cw-us-east-08a cw-us-west-04a; do
     uv run iris --cluster="${spoke}" cluster start
   done
   ```
4. **Flip DNS for `openbao.oa.dev`, `iris.oa.dev`, and `finelog.oa.dev`:**
   Update Cloudflare DNS (via `infra/control-plane` once Loom is ready in Phase 3, or flip `openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev` first via Cloudflare API/Dashboard to `control-plane.208261-marin-gpu.coreweave.app` — **proxied** for `iris.oa.dev`; **DNS-only** for `openbao.oa.dev` and `finelog.oa.dev`), and confirm `cert-manager` issues `letsencrypt-dns01-prod` (`openbao-api-tls`) and `letsencrypt-http01-prod` certificates:
   ```bash
   kubectl --context marin-gpu_US-EAST-02A get certificates -A
   ```
5. **Reconnect Grafana bridge via Cloudflare Access Service Token:**
   Configure Grafana's Iris and Finelog datasources / alert bridge to send `CF-Access-Client-Id` and `CF-Access-Client-Secret` from OpenBao `secret/grafana/iris-bridge` (replacing legacy Google IAP ID tokens), then redeploy Grafana and confirm dashboards and alert queries return `200 OK`.

---

## Phase 3 — Clean Loom Rebuild (`infra/loom-cw`)

### 3.1 Mint fresh Loom secrets directly into OpenBao

Never copy `.env` files or secrets off the retired GCE `loom` VM. Generate fresh `loom-oa-dev` GitHub App credentials (private key, webhook secret, OAuth client secret), fresh `claude setup-token` values, and fresh rotated W&B / CoreWeave / board tokens:

```bash
# Port-forward OpenBao locally (admin KV writes are blocked on https://openbao.oa.dev)
kubectl --context marin-gpu_US-EAST-02A -n openbao port-forward svc/openbao-active 8200:8200 &
export BAO_ADDR="http://127.0.0.1:8200"

# 1. Control-plane secrets (mounted ONLY on the `loom` server container, NEVER session containers)
bao kv put secret/loom/control-plane/env \
  LOOM_OWNER_GITHUB="<github-owner-login>" \
  LOOM_GITHUB_APP_ID="<loom-oa-dev-app-id>" \
  LOOM_GITHUB_APP_SLUG="loom-oa-dev" \
  LOOM_GITHUB_APP_PRIVATE_KEY=@/tmp/loom-oa-dev-fresh.pem \
  LOOM_GITHUB_WEBHOOK_SECRET="<fresh-webhook-secret>" \
  LOOM_GITHUB_CLIENT_ID="<loom-oa-dev-client-id>" \
  LOOM_GITHUB_CLIENT_SECRET="<fresh-oauth-client-secret>"

# 2. Scoped per-profile secrets (each synced by its own VSO VaultAuth + VaultStaticSecret)
bao kv put secret/loom/profiles/claude/env \
  CLAUDE_CODE_OAUTH_TOKEN="<fresh-claude-oauth-token>"

bao kv put secret/loom/profiles/belay/env \
  CLAUDE_CODE_OAUTH_TOKEN="<fresh-belay-claude-oauth-token>" \
  WANDB_API_KEY="<fresh-belay-wandb-api-key>" \
  CW_KEY_ID="<fresh-belay-cw-key-id>" \
  CW_KEY_SECRET="<fresh-belay-cw-key-secret>"

bao kv put secret/loom/profiles/pm/env \
  CLAUDE_CODE_OAUTH_TOKEN="<fresh-pm-claude-oauth-token>" \
  BOARD_GITHUB_TOKEN="<fresh-pm-board-pat>"

bao kv put secret/loom/profiles/ops-report/env \
  CLAUDE_CODE_OAUTH_TOKEN="<fresh-ops-report-claude-oauth-token>"

rm -f /tmp/loom-oa-dev-fresh.pem
```

### 3.2 Deploy `infra/loom-cw` on `cw-us-east-02a`

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
docker login ghcr.io

# Pin dindImage digest from registry inspection before prod deploy:
# docker buildx imagetools inspect docker:27.5.1-dind

pulumi -C infra/loom-cw stack select cw-us-east-02a --create --secrets-provider=passphrase
pulumi -C infra/loom-cw preview --stack cw-us-east-02a --diff
pulumi -C infra/loom-cw up --stack cw-us-east-02a
```

Verify pod placement, VSO sync, DinD health, and manifest reconciliation:

```bash
# Confirm all 5 VSO secrets synced and Ready=True
kubectl --context marin-gpu_US-EAST-02A -n loom get vaultstaticsecrets.secrets.hashicorp.com

# Confirm Loom pod runs on a control-plane node with both `loom` and `dind` Ready
kubectl --context marin-gpu_US-EAST-02A -n loom get pods -o wide

# Confirm DinD has zero secrets mounted and uses ephemeral storage
kubectl --context marin-gpu_US-EAST-02A -n loom exec deploy/loom -c dind -- \
  docker --host=unix:///var/run/dind/docker.sock info --format '{{.DockerRootDir}} {{.ServerVersion}}'

# Confirm deployment manifest reconciled cleanly
LOOM_KUBE_CONTEXT=marin-gpu_US-EAST-02A LOOM_NAMESPACE=loom ./infra/loom-cw/reconcile.sh
```

### 3.3 Cut over `loom.oa.dev` DNS and verify GitHub App & connector

1. **Enable DNS cutover** in `infra/control-plane/Pulumi.cw-us-east-02a.yaml` (`marin-control-plane:enableDnsCutover: "true"`) and apply `pulumi -C infra/control-plane up --stack cw-us-east-02a` so `openbao.oa.dev` (DNS-only), `loom.oa.dev` (DNS-only), `finelog.oa.dev` (DNS-only), and `iris.oa.dev` (proxied) all point to `control-plane.208261-marin-gpu.coreweave.app`.
2. **Unsuspend `loom-oa-dev` GitHub App** and update its webhook secret to match `LOOM_GITHUB_WEBHOOK_SECRET`.
3. **Verify Loom end-to-end:**
   ```bash
   # Ready check + public OAuth metadata for claude.ai connector
   curl -fsS https://loom.oa.dev/api/ready
   curl -fsS https://loom.oa.dev/.well-known/oauth-authorization-server | jq .issuer

   # `/metrics` MUST be blocked externally (expect 403 or 404)
   curl -s -o /dev/null -w "%{http_code}\n" https://loom.oa.dev/metrics
   ```
   - Sign into `https://loom.oa.dev` via GitHub and confirm `Open-Athena:188075292` membership admission succeeds.
   - Trigger or redeliver a `pull_request` webhook event in GitHub App → **Advanced → Recent Deliveries** and confirm `HTTP 202`.
   - Start a test interactive session and verify `ls /run/loom/control-plane-secrets` fails inside the session container and its `$HOME` is isolated from other sessions.

---

## Phase 4 — Verification Gate & Follow-ups

Do not declare cutover complete until all four live gates pass.

### Gate 1 — Unauthenticated external probes fail closed

```bash
# 1. iris.oa.dev must redirect to Cloudflare Access login (302) or reject (401/403) — NEVER 200
curl -s -o /dev/null -w "iris.oa.dev: %{http_code}\n" https://iris.oa.dev/

# 2. finelog.oa.dev must reject unauthenticated requests (401/403)
curl -s -o /dev/null -w "finelog.oa.dev: %{http_code}\n" https://finelog.oa.dev/api/v1/query

# 3. openbao.oa.dev must block /ui/ and /v1/sys/health at Traefik (404) while serving OIDC discovery (200)
curl -s -o /dev/null -w "openbao.oa.dev /v1/sys/health: %{http_code}\n" https://openbao.oa.dev/v1/sys/health
curl -s -o /dev/null -w "openbao.oa.dev /ui/: %{http_code}\n" https://openbao.oa.dev/ui/
curl -s -o /dev/null -w "openbao.oa.dev /.well-known: %{http_code}\n" https://openbao.oa.dev/v1/identity/oidc/.well-known/openid-configuration

# 4. loom.oa.dev/metrics must be blocked (403/404)
curl -s -o /dev/null -w "loom.oa.dev/metrics: %{http_code}\n" https://loom.oa.dev/metrics
```

### Gate 2 — Task pod in `iris` namespace cannot reach controller admin, OpenBao, or Loom

```bash
kubectl --context marin-gpu_US-EAST-02A -n iris run net-probe --rm -it --restart=Never \
  --image=curlimages/curl:8.10.1 -- sh -c '
    echo "--- 1. Iris spoke controller (expect 401/403 unauthenticated; loopback-only trusted_cidrs) ---"
    curl -sS -o /dev/null -w "iris-controller HTTP %{http_code}\n" \
      -X POST -H "Content-Type: application/json" -d "{}" \
      http://iris-controller-svc.iris.svc.cluster.local:10000/iris.cluster.ControllerService/GetClusterStatus

    echo "--- 2. OpenBao (expect timeout/exit 28; blocked by NetworkPolicy) ---"
    curl -sS --max-time 3 http://openbao-active.openbao.svc.cluster.local:8200/v1/sys/health || echo "BLOCKED (rc=$?)"

    echo "--- 3. Loom (expect timeout/exit 28; blocked by NetworkPolicy) ---"
    curl -sS --max-time 3 http://loom.loom.svc.cluster.local:7878/api/health || echo "BLOCKED (rc=$?)"
  '
```

Expected: Iris spoke controller returns `401` (or `403`), and both OpenBao and Loom time out / fail to connect (`rc=28` or `rc=7`).

### Gate 3 — Cloudflare Access `iris login` and federated job submission succeed

```bash
uv run iris --cluster=marin login
uv run iris --cluster=marin cluster status
uv run iris --cluster=marin job run --target-cluster cw-us-east-02a -- \
  python -c "import os; print('federated smoke ok on', os.uname().nodename)"
```

### Gate 4 — Finelog relay cursors advance and hub queries return new rows

```bash
for cluster in cw-us-east-02a cw-rno2a cw-us-east-08a; do
  echo "=== Verifying Finelog forwarder ${cluster} ==="
  uv run --frozen --package marin-finelog finelog deploy verify "${cluster}"
done

# Confirm hub accepts authenticated query and returns recent rows from cw-us-east-02a
uv run --frozen --package marin-finelog finelog deploy verify marin-cw
```

### Follow-up — Future `iris-gcp` TPU leaf re-enablement checklist

Do not re-attach GCP TPUs until every item below is complete:

- [ ] Provision a clean GCP project (or complete full forensic audit + authoritative IAM wipe of `hai-gcp-models`, removing all legacy `roles/secretmanager.secretAccessor`, `roles/viewer`, and user-managed SA keys).
- [ ] Enforce organization/project policies: `compute.requireOsLogin`, `iam.disableServiceAccountKeyCreation`, `compute.vmExternalIpAccess` restricted to controller egress only.
- [ ] Configure `iris-gcp` as a **pure leaf spoke** under the CoreWeave `marin` hub (`trusted_cidrs: [127.0.0.1/32, "::1/128"]`, dedicated least-privilege worker SA with zero Secret Manager or KMS grants).
- [ ] Mint a fresh Ed25519 signing key for `iris-gcp`, register its public key on `marin`, and restrict `iris-gcp` federation ingress strictly to `cw-us-east-02a`'s hub egress IP.
- [ ] Configure `finelog` on `iris-gcp` with a fresh Ed25519 JWT key forwarding to `https://finelog.oa.dev`.
- [ ] Pass Gate 2 (lateral-movement probe from a GCP TPU worker returns `401` on the controller and cannot read hub secrets) before admitting production TPU workloads.
