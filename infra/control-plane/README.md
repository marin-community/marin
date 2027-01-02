# Marin Control Plane (`infra/control-plane`)

Pulumi project (`marin-control-plane`) provisioning the CoreWeave CKS control-plane substrate,
OpenBao 3-node HA Raft cluster, Vault Secrets Operator (VSO), encrypted R2 Raft snapshot
backups, and Cloudflare Zero Trust Access for `cw-us-east-02a`.

## What This Stack Owns

1. **Control-Plane Substrate (`substrate.py`)**
   - Dedicated CoreWeave `NodePool` (`cw-use02a-control-plane`, 3x `cd-gp-a192-genoa` by default)
     labeled `marin.oa.dev/control-plane=true` and `cks.coreweave.cloud/system-critical=true`,
     tainted `marin.oa.dev/control-plane=true:NoSchedule`, and intentionally omitting
     `iris.kueue=true` so Kueue/Iris GPU and CPU task pods never land on control-plane nodes.
   - Isolated namespaces (`openbao`, `iris-hub`, `finelog-hub`, `loom`, `grafana`, `postgres`, `marina`) labeled
     `marin.oa.dev/plane=control-plane`.
   - Default-deny + minimal allow `NetworkPolicy` manifests in each control-plane namespace:
     - `openbao`: TCP 8200 only from `iris-hub`, `finelog-hub`, `loom`, `grafana`, `cert-manager`,
       `postgres`, `marina`, `traefik`, `openbao`, and pods with `app: iris-controller` in `iris`.
       Iris tasks use HTTPS through Traefik. Only pods in `openbao` can use TCP 8201.
     - `iris-hub`: TCP 10000 only from `traefik`, `loom`, `iris-hub`, and `marina` pods labeled
       `app: marina`. Grafana reaches the hub through Cloudflare and `traefik`.
     - `finelog-hub`: TCP 10001 only from `traefik`, `iris-hub`, `finelog-hub`, `grafana`, and
       `marina` pods labeled `app: marina` or `app: marina-hourly`.
     - `grafana`: TCP 8080 ingress only from `traefik`; default-deny egress. The
       `CiliumNetworkPolicy` `grafana-egress-allowlist` in `infra/grafana/k8s/cw-us-east-02a.yaml`
       is the only egress allow policy.
     - `loom`: TCP 7878 ingress only from `traefik`; egress allows CoreDNS (53 to `kube-system`),
       public internet (`0.0.0.0/0` excluding RFC1918 `10.0.0.0/8`, `172.16.0.0/12`,
       `192.168.0.0/16`, and link-local `169.254.0.0/16`), `openbao:8200`, and `iris-hub:10000`,
       blocking Loom sessions from reaching the K8s API server, `postgres`, or `iris` task pods.
     - `postgres`: internal-only (no public Ingress); ingress allows intra-namespace traffic,
       TCP 5432 from `marina`, `grafana`, and `postgres`, and TCP 9443 to CNPG admission
       webhooks; egress allows self, CoreDNS, K8s API (6443), `openbao:8200`, and public HTTPS
       (443 excluding RFC1918 and link-local) for Barman S3 backups.
     - `marina`: TCP 8080 ingress from `traefik`, `loom`, and `iris-hub` plus ACME HTTP-01 solver;
       baseline egress allows CoreDNS, `postgres:5432`, `openbao:8200`, and public HTTPS (443
       excluding RFC1918 and link-local); `iris-hub:10000` and `finelog-hub:10001` egress is
       restricted to `app: marina` (with `finelog-hub:10001` also permitted for
       `app: marina-hourly`), never `app: marina-public-applets`.
2. **OpenBao HA + VSO + S3 Raft Backups (`openbao.py`)**
   - `openbao` Helm release (`0.30.8`, 3-node HA integrated Raft) pinned to control-plane nodes
     with hostname anti-affinity, JSON logging, UI enabled (cluster-internal only, accessed over
     `kubectl -n openbao port-forward svc/openbao-active 8200:8200`), `disable_mlock = true`,
     and an HTTPS-only Traefik `IngressRoute` (`openbao-api`) backed by a DNS-01 certificate
     (`letsencrypt-dns01-prod`) on `openbao.oa.dev` exposing only the allowlisted machine/CLI API.
     Keep the `openbao-api-sni` TLS option exclusive to OpenBao. Iris restricts the TLS
     server name on task connections. Traefik rejects an HTTP host that uses different TLS
     options with HTTP 421. Attach this option before you enable task access to Traefik.
   - `vault-secrets-operator` Helm release (`1.6.2`) pinned to control-plane nodes with a
     default `VaultConnection` pointing to `http://openbao-active.openbao.svc.cluster.local:8200`.
   - `openbao-raft-snapshot` CronJob (`0 */6 * * *`) using a dedicated `openbao-backup`
     ServiceAccount (`snapshot-backup` policy) to take Raft snapshots and upload them to
     S3 (`s3://marin-us-east-02a/openbao-snapshots/` via `https://cwobject.com` in
     `Pulumi.cw-us-east-02a.yaml`, or Cloudflare R2).
   - Remote CKS spoke clusters (`cw-rno2a`, `cw-us-east-08a`, `cw-us-west-01a`) authenticate to
     OpenBao via stateless `jwt` auth against each cluster's public CKS OIDC issuer
     (`https://oidc.cks.coreweave.com/id/<uuid>`) rather than Kubernetes TokenReview.
   - OpenBao Identity OIDC (`https://openbao.oa.dev/v1/identity/oidc`) mints RS256 JWTs
     exchanged for temporary CoreWeave S3 credentials via
     `POST https://api.coreweave.com/v1/cwobject/temporary-credentials/oidc`
     (`orgId: "208261"`, `oidcToken`, `durationSeconds` -> `accessKeyId`, `secretKey`, `expiry`).
     CoreWeave Organization Access Policies match principal
     `role/https://openbao.oa.dev/v1/identity/oidc:*` with `cwobject:CreateAccessKeyOIDC` on `*`.
3. **Iris Hub Controller (`iris_hub.py`)**
   - `iris-hub-controller` ServiceAccount, VSO `VaultAuth` (`iris-hub-auth`), and `VaultStaticSecret`s
     syncing `iris/hub/signing-key`, `shared/principal-directory`, and `iris/hub/storage-credentials`.
   - Protected `iris-hub-state` PVC (`protect=True`), `iris-hub-config` ConfigMap rendered from
     `lib/iris/config/marin.yaml`, Traefik `iris-hub-cloudflare-only` IP allowlist Middleware,
     control-plane-pinned `iris-hub-controller` Deployment, `iris-hub-controller-svc` Service
     (port 10000), and Traefik + cert-manager Ingress (`iris.oa.dev`).
4. **Certificate Issuers (`cert_issuers.py`)**
   - `letsencrypt-dns01-prod` and `letsencrypt-dns01-staging` `ClusterIssuer`s using Cloudflare
     DNS-01 (backed by VSO sync of `secret/cert-manager/cloudflare-dns`).
   - Namespace-scoped OpenBao PKI `Issuer`s backed by two independent OpenBao CAs (internal
     server TLS vs PostgreSQL mTLS client certs, bootstrapped in `openbao/bootstrap.sh`), with
     short-lived certificates replacing CRL revocation and the public internal root CA synced
     from `secret/shared/internal-ca`.
5. **Cloudflare Zero Trust Access & Gated DNS (`cloudflare_access.py`)**
   - `iris.oa.dev` self-hosted Access application (24h session) with three reusable Access
     policies, in precedence order: `iris - Allow humans (openathena.ai)` (domain only),
     `iris - Allow external collaborators` (the `irisAllowedPrincipals` addresses), and
     `iris - Service Auth (machine callers)` (`iris-grafana`, `iris-marina`).
     Iris Hub verifies Cloudflare Access assertions natively in Rust (`CfAccessVerifier`, RS256)
     behind a Traefik Cloudflare IP allowlist (no Cloudflare Tunnel).
   - `grafana.oa.dev` uses domain-only human SSO with an 8h session.
   - `marina.oa.dev` self-hosted Access application (8h session): protects `marina.oa.dev`,
     `echo.oa.dev`, `evaldash.oa.dev`, `applets.marina.oa.dev`, and `filer.marina.oa.dev` under one
     shared `aud` claim with human SSO (`openathena.ai` + explicit allowlist) and Service Token
     policy (`marina-loom`). Public unauthenticated applet hosts
     (`public.applets.marina.oa.dev`, `atlas.oa.dev`) remain outside Cloudflare Access.
   - `openbao.oa.dev` is DNS-only (`proxied=False`) and is not fronted by Cloudflare Access;
     Traefik restricts it to allowlisted HTTPS machine/CLI paths while UI and admin APIs require
     `kubectl port-forward`.
   - Control-plane DNS CNAME records (`openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`,
     `loom.oa.dev`) are **disabled by default** (`enableDnsCutover: false`). `grafana.oa.dev`
     has its own gate, `enableGrafanaCutover`, which is `true` on `cw-us-east-02a`: the proxied
     CNAME was set in the Cloudflare dashboard and imported into the stack state. Marina's 7
     proxied hosts (`marina.oa.dev`, `echo.oa.dev`, `evaldash.oa.dev`, `applets.marina.oa.dev`,
     `filer.marina.oa.dev`, `public.applets.marina.oa.dev`, `atlas.oa.dev`) are independently
     gated by `enableMarinaCutover: false` until explicit cutover.

## Prerequisites & CoreWeave S3 State Backend

`Pulumi.yaml` stores state in the dedicated CoreWeave S3 bucket
(`s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`), off the legacy
`gs://marin-iac-state` bucket. CoreWeave S3 requires virtual-hosted style requests (do not set
`s3ForcePathStyle=true`). Configure CoreWeave S3 credentials, the OpenBao-backed Pulumi
passphrase, the CoreWeave kubeconfig, and the Cloudflare API token strictly in the operator
environment (never in Pulumi config or state):

```bash
uv sync --all-packages --extra deploy

# CoreWeave S3 Pulumi state backend
export AWS_ENDPOINT_URL_S3="https://cwobject.com"
export AWS_REGION="us-east-02a"
export AWS_ACCESS_KEY_ID="<cw-s3-pulumi-state-access-key-id>"
export AWS_SECRET_ACCESS_KEY="<cw-s3-pulumi-state-secret-access-key>"
export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"

# CoreWeave US-EAST-02A cluster credentials & Cloudflare Zero Trust + DNS token
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
export CLOUDFLARE_API_TOKEN="<cloudflare-zero-trust-and-dns-token>"
```

### Initializing or Migrating Pulumi State to CoreWeave S3

Create the stack on CoreWeave S3 using the passphrase stored in OpenBao (`secret/marin/pulumi`):

```bash
export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"
pulumi -C infra/control-plane stack init cw-us-east-02a --secrets-provider=passphrase
```

If migrating an existing stack snapshot off `gs://marin-iac-state`:

```bash
# 1. Export state from the legacy GCS backend
pulumi stack export --stack <legacy-stack> --file /tmp/state.json

# 2. Point at the CoreWeave S3 backend (with AWS_ENDPOINT_URL_S3 / AWS_* / PULUMI_CONFIG_PASSPHRASE set above) and import
pulumi -C infra/control-plane stack import --stack cw-us-east-02a --file /tmp/state.json
rm -f /tmp/state.json
```

## Deploy Procedure

1. In `Pulumi.cw-us-east-02a.yaml`, list approved directory IDs separately under
   `irisAllowedPrincipals` for Iris and `marinaAllowedPrincipals` for Marina. Each ID
   in either list needs an explicit `user` role in
   [the hub config](../../lib/iris/config/marin.yaml). Preview and apply read the hub's
   synced principal directory using the stack's Kubernetes context. For a fresh cluster,
   leave both lists empty until VSO syncs the directory. Set scheduling limits on the hub
   and grant submission separately on each approved spoke. Iris addresses go only to the
   `iris - Allow external collaborators` policy. Do not add them to the domain policy.
2. Preview and apply with `enableDnsCutover: false`:

```bash
pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff
pulumi -C infra/control-plane up --stack cw-us-east-02a
```

3. Verify the 3 OpenBao pods are running on `cw-use02a-control-plane` nodes:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao get pods -o wide
```

## Day-1 OpenBao Init, Unseal, and Bootstrap

### 1. Initialize with 3-of-5 Shamir keys

Run once on `openbao-0` and distribute the 5 unseal shares to 5 distinct operators (never
store all shares together or commit them):

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- \
  bao operator init -key-shares=5 -key-threshold=3
```

### 2. Unseal `openbao-0`, join and unseal `openbao-1` and `openbao-2`

Run `bao operator unseal` 3 times on `openbao-0`, then repeat on `openbao-1` and `openbao-2`
(the Raft `retry_join` configuration joins them to `openbao-0` automatically once unsealed):

```bash
for pod in openbao-0 openbao-1 openbao-2; do
  echo "Unsealing ${pod} (enter 3 distinct Shamir shares):"
  for _ in 1 2 3; do
    kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it "${pod}" -- bao operator unseal
  done
done

kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- bao operator raft list-peers
```

### 3. Run the Day-0 bootstrap script, then apply `infra/openbao-config`

`openbao/bootstrap.sh` handles only one-time immutable foundation state (base mounts, Root and
Intermediate CAs, `auth/kubernetes/config`, and `auth/oidc/config`). Declarative policies, auth
roles, CoreWeave WIF OIDC roles, and PKI signing roles live in `infra/openbao-config/`:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao port-forward svc/openbao-active 8200:8200 &
export BAO_ADDR="http://127.0.0.1:8200"
export BAO_TOKEN="<initial-root-token>"

export OIDC_DISCOVERY_URL="https://accounts.google.com"
export OIDC_CLIENT_ID="<oidc-client-id>"
export OIDC_CLIENT_SECRET="<oidc-client-secret>"

./infra/control-plane/openbao/bootstrap.sh

export VAULT_ADDR="${BAO_ADDR}"
export VAULT_TOKEN="${BAO_TOKEN}"
pulumi -C infra/openbao-config up --stack cw-us-east-02a
```

After verifying operator OIDC login (`bao login -method=oidc`), revoke the initial root token:

```bash
bao token revoke -self
```

### 4. Provision the R2 backup credential Secret

Create the narrow Kubernetes Secret in namespace `openbao` (or sync it via a VSO
`VaultStaticSecret` backed by an R2 token restricted solely to `marin-na/openbao-snapshots/*`):

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao create secret generic openbao-r2-backup-creds \
  --from-literal=access_key_id="<r2-backup-access-key-id>" \
  --from-literal=secret_access_key="<r2-backup-secret-access-key>"
```

Trigger a test backup and confirm a `.snap` archive lands in R2:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao create job \
  --from=cronjob/openbao-raft-snapshot openbao-raft-snapshot-smoke
kubectl --context marin-gpu_US-EAST-02A -n openbao logs -f job/openbao-raft-snapshot-smoke --all-containers
```

## Explicit DNS Cutover

Once `openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`, and `loom.oa.dev` pass end-to-end
validation against the `cw-us-east-02a` Traefik LoadBalancer:

1. Confirm `marin-control-plane:traefikTarget` matches the `cw-us-east-02a` Traefik LB hostname.
2. Set `marin-control-plane:enableDnsCutover: "true"` in `Pulumi.cw-us-east-02a.yaml`.
3. Run `pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff` and inspect the
   4 protected `cloudflare:DnsRecord` creates (`iris.oa.dev` proxied for Cloudflare Access;
   `openbao.oa.dev`, `finelog.oa.dev`, and `loom.oa.dev` DNS-only).
4. Apply with `pulumi -C infra/control-plane up --stack cw-us-east-02a`.

Grafana (`enableGrafanaCutover`) and Marina (`enableMarinaCutover`) follow the same independent
gating model so each service can cut over on its own schedule.

### Marina DNS Cutover (Import & Rollback)

The 7 Marina hostnames (`marina.oa.dev`, `echo.oa.dev`, `evaldash.oa.dev`,
`applets.marina.oa.dev`, `filer.marina.oa.dev`, `public.applets.marina.oa.dev`, and
`atlas.oa.dev`) have existing Cloudflare CNAME records pointing at `ghs.googlehosted.com`.
Import them into Pulumi state before applying `enableMarinaCutover: "true"` so Pulumi updates
each target in place with zero DNS gap:

1. **Snapshot existing Cloudflare records** (record ID, name, content/target, proxied, TTL) for
   all 7 hosts before touching Pulumi:

   ```bash
   ZONE_ID="169959d6aafcbfd77764b8efafa3a509"
   curl -fsS "https://api.cloudflare.com/client/v4/zones/${ZONE_ID}/dns_records?type=CNAME&per_page=100" \
     -H "Authorization: Bearer ${CLOUDFLARE_API_TOKEN}" \
     | jq -r '.result[] | select(.name | IN(
         "marina.oa.dev","echo.oa.dev","evaldash.oa.dev",
         "applets.marina.oa.dev","filer.marina.oa.dev",
         "public.applets.marina.oa.dev","atlas.oa.dev"
       )) | [.id, .name, .content, .proxied, .ttl] | @tsv'
   ```

2. **Flip `enableMarinaCutover` and import all 7 CNAMEs** into their `cloudflare:index/dnsRecord:DnsRecord`
   resources (`dns-cname-marina`, `dns-cname-marina-echo`, `dns-cname-marina-evaldash`,
   `dns-cname-marina-applets`, `dns-cname-marina-filer`, `dns-cname-marina-public-applets`,
   `dns-cname-marina-atlas`). Set `marin-control-plane:enableMarinaCutover: "true"` in
   `Pulumi.cw-us-east-02a.yaml`, confirm the parent and provider URNs with
   `pulumi -C infra/control-plane stack --stack cw-us-east-02a --show-urns`, and import each
   record (repeat for all 7 `<resource-name>` / `<record-id>` pairs):

   ```bash
   PARENT_URN="urn:pulumi:cw-us-east-02a::marin-control-plane::marin:control-plane:CloudflareAccess::cloudflare-access"
   PROVIDER_URN="urn:pulumi:cw-us-east-02a::marin-control-plane::marin:control-plane:CloudflareAccess\$pulumi:providers:cloudflare::cloudflare"

   # Map each host to its Pulumi resource name and recorded Cloudflare record ID:
   #   marina.oa.dev                -> dns-cname-marina
   #   echo.oa.dev                  -> dns-cname-marina-echo
   #   evaldash.oa.dev              -> dns-cname-marina-evaldash
   #   applets.marina.oa.dev        -> dns-cname-marina-applets
   #   filer.marina.oa.dev          -> dns-cname-marina-filer
   #   public.applets.marina.oa.dev -> dns-cname-marina-public-applets
   #   atlas.oa.dev                 -> dns-cname-marina-atlas
   pulumi -C infra/control-plane import --stack cw-us-east-02a \
     'cloudflare:index/dnsRecord:DnsRecord' '<resource-name>' "${ZONE_ID}/<record-id>" \
     --parent "parent=${PARENT_URN}" \
     --provider "cloudflare=${PROVIDER_URN}" \
     --generate-code=false
   ```

3. **Preview and apply the in-place cutover**:

   ```bash
   pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff
   pulumi -C infra/control-plane up --stack cw-us-east-02a
   ```

   Confirm `preview --diff` shows **7 in-place updates** (`ghs.googlehosted.com` ->
   `traefikTarget`, `proxied=true`, `ttl=1`) with no creates or replaces before running `up`.

4. **Rollback**:
   - **Immediate recovery:** Point all 7 CNAMEs back to `ghs.googlehosted.com` (restoring the
     pre-cutover targets/proxy settings captured in step 1) in the Cloudflare Dashboard or via
     `PATCH /client/v4/zones/${ZONE_ID}/dns_records/${RECORD_ID}`.
   - **If reverting `enableMarinaCutover: "false"` in Pulumi:** Each `dns-cname-marina*` resource
     has `protect=True`, so flipping the flag alone fails `pulumi up` rather than deleting live
     DNS records. Do **not** unprotect and run `pulumi up` (which would delete the Cloudflare
     records). Instead, detach the 7 records from Pulumi state without modifying Cloudflare, then
     set `enableMarinaCutover: "false"` and confirm `pulumi preview --diff` plans no DNS deletes:

     ```bash
     for key in marina marina-echo marina-evaldash marina-applets marina-filer marina-public-applets marina-atlas; do
       URN="urn:pulumi:cw-us-east-02a::marin-control-plane::marin:control-plane:CloudflareAccess\$cloudflare:index/dnsRecord:DnsRecord::dns-cname-${key}"
       pulumi -C infra/control-plane state unprotect --stack cw-us-east-02a --yes "${URN}"
       pulumi -C infra/control-plane state delete --stack cw-us-east-02a --yes "${URN}"
     done
     ```

## Day-2 Migration to KMS Auto-Unseal

To eliminate manual Shamir unsealing after pod restarts without reusing compromised credentials:

1. Provision a dedicated, KMS-only AWS account or GCP project containing only the auto-unseal key.
2. Uncomment the `seal "awskms"` or `seal "gcpckms"` block in `openbao.py` (`build_openbao_raft_hcl`)
   and mount the narrow KMS credential into the OpenBao StatefulSet.
3. Roll the StatefulSet and run `bao operator unseal -migrate` with 3 Shamir shares on each peer.

## Running Tests

```bash
uv run pytest infra/control-plane/tests/
uv run pyrefly check infra/control-plane/
```
