# Marin OpenBao Configuration (`infra/openbao-config`)

Pulumi project (`marin-openbao-config`, using `pulumi-vault`) that declaratively manages
OpenBao policies, auth roles, CoreWeave WIF Identity OIDC roles, and short-lived PKI
signing roles on `https://openbao.oa.dev`.

## Ownership Boundary

- **Owned by `infra/openbao-config` (Pulumi):**
  - Static and per-cluster ACL policies (`policies/*.hcl`).
  - Primary-cluster Kubernetes auth roles (`auth/kubernetes/role/*`).
  - Remote spoke CKS stateless JWT auth backends and roles (`auth/k8s-<cluster>/*`).
  - Per-cluster Iris workload-identity EdDSA JWT auth backends (`auth/iris-jwt-<cluster>/*`),
    split between production clusters (`primaryCluster` + `spokes`, reading
    `secret/tasks/users/<email>/*` and `secret/tasks/teams/research/*`) and isolated
    smoke clusters (`smokeClusters`, restricted strictly to
    `secret/tasks/users/<email>/smoke/*` and `secret/tasks/teams/smoke/*`, with no
    spoke CKS auth, CoreWeave WIF OIDC, or production secret access).
  - Human OIDC login roles (`auth/oidc/role/{operator,human-s3}`).
  - OpenBao Identity OIDC config, `coreweave` signing key, and CoreWeave WIF roles.
  - Short-lived PKI signing roles (`pki_int/roles/*`, `pki_pg_client/roles/*`).
- **Kept out of Pulumi (manual Day-0 prerequisites and `infra/control-plane/openbao/bootstrap.sh`):**
  - Manual Shamir init/unseal (`bao operator init` / `unseal`, run before `bootstrap.sh`).
  - Base secrets engines (`secret/`, `pki/`, `pki_int/`, `pki_pg_client/`), immutable Root
    and Intermediate CA private keys, and `secret/shared/internal-ca`.
  - `auth/kubernetes/config` and `auth/oidc/config` (so `oidc_client_secret` never enters
    Pulumi state).

## Operator Workflow

Admin endpoints (`/v1/sys/*`, `/v1/auth/*/role/*`, `/v1/identity/oidc/key/*`) and the UI
are blocked on `https://openbao.oa.dev`. Port-forward `svc/openbao-active` locally and
log in via OIDC as an allowlisted operator (`operator-admin` policy — no root token or
Shamir shares required):

```bash
uv sync --all-packages --extra deploy

kubectl --context marin-gpu_US-EAST-02A -n openbao port-forward svc/openbao-active 8200:8200 &
export BAO_ADDR="http://127.0.0.1:8200"
export VAULT_ADDR="${BAO_ADDR}"
bao login -method=oidc -role=operator
export VAULT_TOKEN="$(bao print token)"

export AWS_ENDPOINT_URL_S3="https://cwobject.com"
export AWS_REGION="us-east-02a"
export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"

pulumi -C infra/openbao-config preview --stack cw-us-east-02a --diff
pulumi -C infra/openbao-config up --stack cw-us-east-02a
```

## Adopting or Replacing an Existing Iris JWT Mount

If an `auth/iris-jwt-<cluster>` mount already exists outside Pulumi, `pulumi up`
fails with a path-in-use error until the mount is replaced or imported.

Because Iris JWT auth mounts are stateless, the cleanest path for a smoke
cluster is to disable the pre-existing mount (dropping any stale group aliases
attached to its old accessor), delete any non-Pulumi policy or group, and let
Pulumi recreate the mount cleanly:

```bash
CLUSTER="<cluster>"
bao auth disable "iris-jwt-${CLUSTER}"
pulumi -C infra/openbao-config preview --stack cw-us-east-02a --diff
pulumi -C infra/openbao-config up --stack cw-us-east-02a
```

To adopt an existing mount in place instead of recreating it, import the JWT
auth backend and `iris-task` role, apply, and remove any non-Pulumi policies or
team groups left on that mount accessor:

```bash
CLUSTER="<cluster>"
PARENT_URN="urn:pulumi:cw-us-east-02a::marin-openbao-config::marin:openbao:ConfigStack::openbao-config"
PROVIDER_URN="openbao=urn:pulumi:cw-us-east-02a::marin-openbao-config::pulumi:providers:vault::openbao"

pulumi -C infra/openbao-config import --stack cw-us-east-02a \
  --parent "${PARENT_URN}" --provider "${PROVIDER_URN}" \
  vault:jwt/authBackend:AuthBackend "jwt-backend-iris-jwt-${CLUSTER}" "iris-jwt-${CLUSTER}"

pulumi -C infra/openbao-config import --stack cw-us-east-02a \
  --parent "${PARENT_URN}" --provider "${PROVIDER_URN}" \
  vault:jwt/authBackendRole:AuthBackendRole "jwt-role-iris-jwt-${CLUSTER}-iris-task" "auth/iris-jwt-${CLUSTER}/role/iris-task"

pulumi -C infra/openbao-config preview --stack cw-us-east-02a --diff
pulumi -C infra/openbao-config up --stack cw-us-east-02a
```

## Running Tests

```bash
uv run --all-packages --extra deploy --group test pytest infra/openbao-config/tests/
uv run --all-packages --extra deploy pyrefly check infra/openbao-config/
```
