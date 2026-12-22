# Marin CloudNativePG PostgreSQL (`infra/postgres`)

Pulumi project (`marin-postgres`) deploying a 3-node PostgreSQL 16 + `pgvector` cluster
(`marin-postgres`) in namespace `postgres` on CoreWeave `cw-us-east-02a`, with passwordless
dual-CA OpenBao PKI mTLS authentication and continuous WAL archiving + daily backups to
CoreWeave Object Storage (`https://cwobject.com`) via `plugin-barman-cloud`.

## Architecture

- **Namespace & NetworkPolicy ownership:** `infra/control-plane` owns the `postgres` namespace,
  control-plane `NodePool` (`cw-use02a-control-plane`), OpenBao + VSO, and default-deny
  `NetworkPolicy` manifests. `infra/openbao-config` owns the declarative OpenBao ACL policies,
  Kubernetes auth roles (`postgres`, `marina*`, `cert-manager-pg-*`), CoreWeave WIF OIDC roles
  (`cw-marina`, `cw-marina-public-ro`), and PKI signing roles (`pki_int/roles/postgres-server`,
  `pki_pg_client/roles/{postgres-replication,marina,grafana}`).
- **Namespace-scoped dual-CA PKI (zero OpenBao `ClusterIssuer`s):**
  - `infra/postgres` provisions `ServiceAccount/cert-manager-pg-client`
    (`automountServiceAccountToken=false`), a single-SA TokenRequest `Role`/`RoleBinding`
    (`cert-manager-pki-token-request`) for `system:serviceaccount:cert-manager:cert-manager`,
    and two namespace-scoped `Issuer`s:
    - `Issuer/openbao-postgres-server` (`pki_int/sign/postgres-server`, Marin Internal Server CA,
      ServerAuth only) minting `marin-postgres-server-tls` (`72h` / `24h`).
    - `Issuer/openbao-postgres-replication` (`pki_pg_client/sign/postgres-replication`,
      independent Marin Postgres Client CA, ClientAuth only, `CN=streaming_replica`) minting
      `marin-postgres-replication-tls` (`72h` / `24h`).
  - CNPG trusts `marin-postgres-server-tls` as `serverCASecret` and the independent
    `marin-postgres-replication-tls` CA as `clientCASecret`, so no ServerAuth certificate from
    `pki_int/` can authenticate as a Postgres client.
- **Operators:** Namespace-scoped `cloudnative-pg` (`0.29.1`, operator `1.30.1` pinned by digest)
  and namespace-scoped `plugin-barman-cloud` (`0.9.0` / `v0.16.0`, required for virtual-hosted S3
  addressing on `https://cwobject.com` and `WATCH_NAMESPACE=postgres` informer scoping, with
  `rbac.create: false`, a namespace-scoped `Role`/`RoleBinding` in `postgres` limiting Secret
  reads strictly to `postgres-barman-s3`, and digest-pinned plugin and sidecar images), both pinned
  to control-plane nodes.
- **Backups:** Continuous WAL archiving and daily base backups write to the dedicated, versioned
  CoreWeave S3 bucket `marin-postgres-backups` (managed in `infra/buckets` with explicit denies for
  all workload OIDC roles and Belay).
- **Storage:** Data (`500Gi`) and WAL (`50Gi`) PVCs use `shared-vast`. CoreWeave CKS wipes
  node-local NVMe (`/mnt/local`) on every node reboot, so PostgreSQL volumes must never use
  local NVMe storage classes.
- **Availability, mTLS & Databases:** Quorum synchronous replication across 3 control-plane
  nodes, `enableSuperuserAccess: false` (no network superuser login; break-glass admin uses local
  Unix socket peer auth via `kubectl cnpg psql` or `kubectl exec`), `pg_hba` enforcing explicit
  `(database, role)` `cert` rules followed by a default `reject` fallback, Pulumi-protected
  `Cluster` and `Database` resources (`marina` with `pgvector`, `context`, and `grafana`), and
  passwordless non-privileged login roles (`marina`, `marina_public_ro`, `grafana`, `codehealth`,
  `marina_human_ro` — no `SUPERUSER`, `CREATEROLE`, or `CREATEDB`), plus the `NOLOGIN` group role
  `marina_public_reader` (declared before `marina_public_ro` and inherited by `marina_public_ro`
  via `inRoles`, holding only public-applet registry and schema read grants rather than
  cluster-wide read roles). `marina` also inherits the unmanaged `NOLOGIN` group role
  `marina_applets` via `inRoles`; run Marina's administrator provisioning SQL
  (`applet_provisioning_statements`, see `infra/marina/README.md`) before applying `infra/postgres`
  so `marina_applets` exists when CNPG reconciles `inRoles`. Only `postgres-barman-s3` syncs from
  OpenBao KV via VSO (see `cluster.py`).

## Prerequisites

1. Apply `infra/control-plane`, `infra/openbao-config`, and `infra/buckets` so the `postgres`
   namespace, `NetworkPolicy` manifests, `pki_int/sign/postgres-server`,
   `pki_pg_client/sign/postgres-replication`, `cert-manager-pg-postgres`,
   `secret/shared/internal-ca`, and the dedicated `marin-postgres-backups` bucket exist.
2. Build, secret-scan, and push the PostgreSQL 16 + `pgvector` image (`linux/amd64`) via the
   `postgres-pgvector-image` job in `.github/workflows/ops-docker-images.yaml` (runs automatically
   on pushes to `main` touching `infra/postgres/Dockerfile`, or via `workflow_dispatch`), then
   digest-pin `marin-postgres:postgresImage` in `Pulumi.cw-us-east-02a.yaml` to the published
   `ghcr.io/marin-community/postgres-pgvector:16@sha256:...` reference from the job summary:

```bash
# Inspect the pinned ref from the latest successful main push run:
gh run list --workflow ops-docker-images.yaml --branch main --status success --limit 1

# Or build and push manually (requires a GHCR token with write:packages):
docker build --platform linux/amd64 \
  -t ghcr.io/marin-community/postgres-pgvector:16 \
  -f infra/postgres/Dockerfile infra/postgres
docker push ghcr.io/marin-community/postgres-pgvector:16
```

3. Provision a dedicated CoreWeave S3 access key scoped strictly to `marin-postgres-backups` only
   (no access to `marin-iac-state` or shared data buckets), and seed the OpenBao KV v2 secret
   under `secret/postgres/barman-s3` (never commit values; application roles authenticate with
   cert-manager mTLS client certificates and `postgres` superuser login is disabled over the
   network):

```bash
bao kv put secret/postgres/barman-s3 \
  ACCESS_KEY_ID="<cw-s3-postgres-backups-only-key-id>" \
  SECRET_ACCESS_KEY="<cw-s3-postgres-backups-only-secret-key>"
```

## Deploy

Configure the CoreWeave S3 Pulumi state backend and `KUBECONFIG`:

```bash
uv sync --all-packages --extra deploy

export AWS_ENDPOINT_URL_S3="https://cwobject.com"
export AWS_REGION="us-east-02a"
export AWS_ACCESS_KEY_ID="<cw-s3-pulumi-state-access-key-id>"
export AWS_SECRET_ACCESS_KEY="<cw-s3-pulumi-state-secret-access-key>"
export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"
export KUBECONFIG="${HOME}/.kube/coreweave-iris"

# First-time stack initialization
pulumi -C infra/postgres stack init cw-us-east-02a --secrets-provider=passphrase

# Preview and apply
pulumi -C infra/postgres preview --stack cw-us-east-02a --diff
pulumi -C infra/postgres up --stack cw-us-east-02a
```

Verify cluster health, namespace-scoped `Issuer`s, and cert-manager mTLS certificates (client
workloads mint their client certs from their own namespace-scoped `Issuer/openbao-postgres-client`
and sync the public server root CA via VSO from `secret/shared/internal-ca`):

```bash
kubectl --context marin-gpu_US-EAST-02A -n postgres \
  get issuer,certificate,cluster,pods,pvc,objectstore,scheduledbackup -o wide
```

## Storage & Failover Verification

Benchmark `shared-vast` WAL sync latency and verify quorum failover before cutting over workloads:

```bash
# 1. Measure WAL fsync throughput on the primary's shared-vast WAL volume
PRIMARY="$(kubectl --context marin-gpu_US-EAST-02A -n postgres get pod \
  -l cnpg.io/cluster=marin-postgres,cnpg.io/instanceRole=primary -o jsonpath='{.items[0].metadata.name}')"
kubectl --context marin-gpu_US-EAST-02A -n postgres exec "${PRIMARY}" -- \
  pg_test_fsync -f /var/lib/postgresql/wal/pg_test_fsync.out -s 5

# 2. Verify synchronous standby replication status
kubectl --context marin-gpu_US-EAST-02A -n postgres exec "${PRIMARY}" -- \
  psql -U postgres -c "SELECT application_name, state, sync_state FROM pg_stat_replication;"

# 3. Verify plaintext TCP and network superuser logins are rejected by pg_hba (expect non-zero exit)
kubectl --context marin-gpu_US-EAST-02A -n postgres exec "${PRIMARY}" -- \
  psql "host=marin-postgres-rw port=5432 user=postgres sslmode=disable" -c "SELECT 1;"

# 4. Break-glass interactive admin session over local Unix socket peer auth
kubectl --context marin-gpu_US-EAST-02A -n postgres cnpg psql marin-postgres

# 5. Controlled primary switchover / failover check
kubectl --context marin-gpu_US-EAST-02A -n postgres cnpg promote marin-postgres marin-postgres-2
kubectl --context marin-gpu_US-EAST-02A -n postgres cnpg status marin-postgres
```

## Barman S3 Backup & Restore Drill

Trigger an on-demand backup and restore into a scratch CNPG cluster in `namespace: postgres`
(never overwrite `marin-postgres`). Add `recoveryTarget: {targetTime: "<RFC3339 timestamp>"}`
under `bootstrap.recovery` to exercise point-in-time recovery to a specific timestamp:

```bash
# 1. Trigger an immediate backup via the Barman plugin
kubectl --context marin-gpu_US-EAST-02A -n postgres apply -f - <<'EOF'
apiVersion: postgresql.cnpg.io/v1
kind: Backup
metadata:
  name: marin-postgres-drill-manual
  namespace: postgres
spec:
  cluster:
    name: marin-postgres
  method: plugin
  pluginConfiguration:
    name: barman-cloud.cloudnative-pg.io
EOF
kubectl --context marin-gpu_US-EAST-02A -n postgres get backup marin-postgres-drill-manual -w

# 2. Restore into a throwaway single-instance cluster using the deployed cluster's image
POSTGRES_IMAGE="$(kubectl --context marin-gpu_US-EAST-02A -n postgres get cluster marin-postgres \
  -o jsonpath='{.spec.imageName}')"
kubectl --context marin-gpu_US-EAST-02A -n postgres apply -f - <<EOF
apiVersion: postgresql.cnpg.io/v1
kind: Cluster
metadata:
  name: marin-postgres-restore-drill
  namespace: postgres
spec:
  instances: 1
  imageName: ${POSTGRES_IMAGE}
  storage:
    storageClass: shared-vast
    size: 50Gi
  bootstrap:
    recovery:
      source: marin-postgres-backup
  externalClusters:
    - name: marin-postgres-backup
      plugin:
        name: barman-cloud.cloudnative-pg.io
        parameters:
          barmanObjectName: cw-s3-postgres-backups
          serverName: marin-postgres
EOF

# 3. Verify the restored databases exist and inspect key tables, then delete the drill cluster
kubectl --context marin-gpu_US-EAST-02A -n postgres exec marin-postgres-restore-drill-1 -- \
  psql -U postgres -l
kubectl --context marin-gpu_US-EAST-02A -n postgres delete cluster marin-postgres-restore-drill
```

## Migrating Cloud SQL (`marin-metadata`) to CNPG

Run the migration during a short maintenance window (pause Marina writers and Grafana before the
final dump so no writes are missed). Restores stream directly into the primary pod over `kubectl
exec` using local Unix socket peer auth as `postgres` (no network superuser password is enabled):

```bash
# 1. Start Cloud SQL Auth Proxy against hai-gcp-models:us-central1:marin-metadata (localhost:15432)
cloud-sql-proxy hai-gcp-models:us-central1:marin-metadata --port 15432 &

# 2. Identify the current CNPG primary pod
PRIMARY="$(kubectl --context marin-gpu_US-EAST-02A -n postgres get pod \
  -l cnpg.io/cluster=marin-postgres,cnpg.io/instanceRole=primary -o jsonpath='{.items[0].metadata.name}')"

# 3. Dump each database in custom format (--no-owner --no-privileges avoids Cloud SQL IAM role errors)
for db in marina context grafana; do
  pg_dump -h 127.0.0.1 -p 15432 -U pulumi_db_admin -Fc --no-owner --no-privileges \
    -f "/tmp/${db}.dump" "${db}"
done

# 4. Restore into CNPG via local Unix socket peer auth and transfer ownership to each app role
kubectl --context marin-gpu_US-EAST-02A -n postgres exec -i "${PRIMARY}" -- \
  pg_restore -U postgres -d marina --clean --if-exists --no-owner --role=marina < /tmp/marina.dump

kubectl --context marin-gpu_US-EAST-02A -n postgres exec -i "${PRIMARY}" -- \
  pg_restore -U postgres -d context --clean --if-exists --no-owner --role=codehealth < /tmp/context.dump

kubectl --context marin-gpu_US-EAST-02A -n postgres exec -i "${PRIMARY}" -- \
  pg_restore -U postgres -d grafana --clean --if-exists --no-owner --role=grafana < /tmp/grafana.dump

# 5. Clean up local dump files
rm -f /tmp/marina.dump /tmp/context.dump /tmp/grafana.dump
```

## Running Tests

```bash
uv run pytest infra/postgres/tests/
uv run pyrefly check infra/postgres/
```
