#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Idempotent bootstrap script for OpenBao on cw-us-east-02a.
#
# Prerequisites:
#   1. OpenBao 3-node HA Raft cluster is deployed (`pulumi up`) and initialized:
#        kubectl -n openbao exec -it openbao-0 -- bao operator init -key-shares=5 -key-threshold=3
#   2. All 3 Raft nodes are unsealed with 3 of the 5 Shamir key shares.
#   3. Export BAO_ADDR (e.g. https://openbao.oa.dev or http://127.0.0.1:8200 via port-forward)
#      and BAO_TOKEN (initial root token, to be revoked after operator OIDC login is verified).
#
# Optional environment variables:
#   OIDC_DISCOVERY_URL      - OIDC issuer URL (Google Workspace or GitHub OIDC broker)
#   OIDC_CLIENT_ID          - OIDC client ID
#   OIDC_CLIENT_SECRET      - OIDC client secret (kept in operator env, never committed)
#   OIDC_OPERATOR_GROUP     - OIDC group/org claim value for operator-admin (default: Open-Athena:operators)
#   OIDC_MEMBER_GROUP       - OIDC group/org claim value for all Open-Athena users (default: Open-Athena)
#   OPENBAO_PUBLIC_URL      - External OpenBao URL for OIDC redirects & JWT aud (default: https://openbao.oa.dev)
#   K8S_CW_US_EAST_02A_HOST - Optional override for in-cluster K8s API URL (defaults to in-cluster SA config)
#   K8S_<CLUSTER>_OIDC_ISSUER - Spoke CKS public OIDC issuer URL (e.g. K8S_CW_RNO2A_OIDC_ISSUER=https://oidc.cks.coreweave.com/id/<uuid>)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICIES_DIR="${SCRIPT_DIR}/policies"
OPENBAO_PUBLIC_URL="${OPENBAO_PUBLIC_URL:-https://openbao.oa.dev}"
OIDC_OPERATOR_GROUP="${OIDC_OPERATOR_GROUP:-Open-Athena:operators}"
OIDC_MEMBER_GROUP="${OIDC_MEMBER_GROUP:-Open-Athena}"

CERT_MANAGER_NAMESPACE="cert-manager"
CERT_MANAGER_DNS01_ROLE="cert-manager-dns01"
CERT_MANAGER_PG_CLIENT_SA="cert-manager-pg-client"
CERT_MANAGER_PG_GRAFANA_ROLE="cert-manager-pg-grafana"
CERT_MANAGER_PG_MARINA_ROLE="cert-manager-pg-marina"
CERT_MANAGER_PG_POSTGRES_ROLE="cert-manager-pg-postgres"
PKI_ROOT_MOUNT="pki"
PKI_SERVER_INT_MOUNT="pki_int"
PKI_PG_CLIENT_MOUNT="pki_pg_client"
PKI_ROOT_TTL="87600h"
PKI_ROOT_KEY_BITS="384"
PKI_INT_TTL="43800h"
PKI_LEAF_TTL="72h"
PKI_LEAF_MAX_TTL="168h"

PRIMARY_CLUSTER="cw-us-east-02a"
SPOKE_CLUSTERS=(
  "cw-rno2a"
  "cw-us-east-08a"
  "cw-us-west-04a"
)
ALL_CLUSTERS=("${PRIMARY_CLUSTER}" "${SPOKE_CLUSTERS[@]}")

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' not found in PATH" >&2
    exit 1
  fi
}

require_cmd bao
require_cmd jq

: "${BAO_ADDR:?BAO_ADDR must be set (e.g. https://openbao.oa.dev or http://127.0.0.1:8200)}"
: "${BAO_TOKEN:?BAO_TOKEN must be set to an admin/root token}"

echo "==> Checking OpenBao initialization and seal status at ${BAO_ADDR}"
STATUS_JSON="$(bao status -format=json)"
INITIALIZED="$(jq -r '.initialized' <<<"${STATUS_JSON}")"
SEALED="$(jq -r '.sealed' <<<"${STATUS_JSON}")"
if [[ "${INITIALIZED}" != "true" || "${SEALED}" != "false" ]]; then
  echo "error: OpenBao must be initialized (got ${INITIALIZED}) and unsealed (sealed=${SEALED}) before bootstrapping" >&2
  exit 1
fi

enable_secret_engine() {
  local mount_path="$1"
  local engine_type="$2"
  shift 2
  if bao secrets list -format=json | jq -e --arg p "${mount_path}/" 'has($p)' >/dev/null; then
    echo "  [ok] secrets engine ${mount_path}/ already enabled"
  else
    bao secrets enable -path="${mount_path}" "$@" "${engine_type}"
    echo "  [created] secrets engine ${mount_path}/ (${engine_type})"
  fi
}

enable_auth_method() {
  local mount_path="$1"
  local auth_type="$2"
  if bao auth list -format=json | jq -e --arg p "${mount_path}/" 'has($p)' >/dev/null; then
    echo "  [ok] auth method ${mount_path}/ already enabled"
  else
    bao auth enable -path="${mount_path}" "${auth_type}"
    echo "  [created] auth method ${mount_path}/ (${auth_type})"
  fi
}

echo "==> 1. Enabling KV v2 secrets engine at secret/"
# Shared Pulumi passphrase lives at secret/marin/pulumi (field `passphrase`),
# accessible to operators via the `operator-admin` policy (`secret/*`).
enable_secret_engine "secret" "kv-v2"

echo "==> 2. Checking stdout JSON audit device"
if bao audit list -format=json | jq -e 'has("stdout/")' >/dev/null; then
  echo "  [ok] audit device stdout/ already enabled"
else
  # OpenBao >=2.7 prefers declarative HCL audit stanzas (configured in openbao.py);
  # fall back cleanly if runtime audit enable is disabled.
  if bao audit enable -path="stdout" file file_path="stdout" format="json"; then
    echo "  [created] audit device stdout/ (file_path=stdout, format=json)"
  else
    echo "  [note] runtime audit enable unavailable; ensure declarative audit stanza is set in OpenBao HCL"
  fi
fi

echo "==> 3. Enabling authentication mounts (OIDC, Kubernetes, Spoke CKS JWT, GitHub Actions JWT)"
enable_auth_method "oidc" "oidc"
enable_auth_method "kubernetes" "kubernetes"
# CoreWeave CKS public API endpoints sit behind Cloudflare edge auth and reject external
# TokenReview calls, so remote spokes authenticate statelessly via each cluster's CKS OIDC JWT.
for cluster in "${SPOKE_CLUSTERS[@]}"; do
  enable_auth_method "k8s-${cluster}" "jwt"
done
enable_auth_method "github" "jwt"

echo "==> 4. Applying static HCL policies from ${POLICIES_DIR}"
STATIC_POLICIES=(
  "operator-admin"
  "iris-hub"
  "finelog-hub"
  "loom-control-plane"
  "loom-profile-claude"
  "loom-profile-belay"
  "loom-profile-pm"
  "loom-profile-ops-report"
  "grafana"
  "${CERT_MANAGER_DNS01_ROLE}"
  "${CERT_MANAGER_PG_GRAFANA_ROLE}"
  "${CERT_MANAGER_PG_MARINA_ROLE}"
  "${CERT_MANAGER_PG_POSTGRES_ROLE}"
  "ci-main"
  "snapshot-backup"
  "cw-human-s3"
)
for policy in "${STATIC_POLICIES[@]}"; do
  bao policy write "${policy}" "${POLICIES_DIR}/${policy}.hcl"
done

echo "==> 5. Rendering and applying per-cluster spoke HCL policies"
for cluster in "${ALL_CLUSTERS[@]}"; do
  sed "s/{{cluster}}/${cluster}/g" "${POLICIES_DIR}/iris-spoke.hcl" \
    | bao policy write "iris-spoke-${cluster}" -
  sed "s/{{cluster}}/${cluster}/g" "${POLICIES_DIR}/finelog-spoke.hcl" \
    | bao policy write "finelog-spoke-${cluster}" -
done

echo "==> 6. Configuring OIDC auth for human operators (Google Workspace / GitHub Org Open-Athena)"
if [[ -n "${OIDC_DISCOVERY_URL:-}" && -n "${OIDC_CLIENT_ID:-}" && -n "${OIDC_CLIENT_SECRET:-}" ]]; then
  bao write auth/oidc/config \
    oidc_discovery_url="${OIDC_DISCOVERY_URL}" \
    oidc_client_id="${OIDC_CLIENT_ID}" \
    oidc_client_secret="${OIDC_CLIENT_SECRET}" \
    default_role="operator"

  bao write auth/oidc/role/operator \
    role_type="oidc" \
    user_claim="email" \
    groups_claim="groups" \
    bound_claims="{\"groups\":[\"${OIDC_OPERATOR_GROUP}\"]}" \
    allowed_redirect_uris="${OPENBAO_PUBLIC_URL}/ui/vault/auth/oidc/oidc/callback,http://localhost:8250/oidc/callback" \
    oidc_scopes="openid,email,profile" \
    token_policies="operator-admin,cw-human-s3" \
    token_ttl="4h" \
    token_max_ttl="8h"
  echo "  [configured] auth/oidc role 'operator' -> policies 'operator-admin,cw-human-s3'"

  bao write auth/oidc/role/member \
    role_type="oidc" \
    user_claim="email" \
    groups_claim="groups" \
    bound_claims="{\"groups\":[\"${OIDC_MEMBER_GROUP}\"]}" \
    allowed_redirect_uris="${OPENBAO_PUBLIC_URL}/ui/vault/auth/oidc/oidc/callback,http://localhost:8250/oidc/callback" \
    oidc_scopes="openid,email,profile" \
    token_policies="cw-human-s3" \
    token_ttl="4h" \
    token_max_ttl="8h"
  echo "  [configured] auth/oidc role 'member' -> policy 'cw-human-s3'"
else
  echo "  [skipped] auth/oidc/config (set OIDC_DISCOVERY_URL, OIDC_CLIENT_ID, OIDC_CLIENT_SECRET to configure)"
fi

echo "==> 7. Configuring Kubernetes auth for primary cluster (${PRIMARY_CLUSTER}) and spoke stubs"
if [[ -n "${K8S_CW_US_EAST_02A_HOST:-}" ]]; then
  bao write auth/kubernetes/config \
    kubernetes_host="${K8S_CW_US_EAST_02A_HOST}" \
    disable_local_ca_jwt="false"
else
  # Uses the OpenBao pod's mounted service account CA and Kubernetes API endpoint.
  bao write auth/kubernetes/config \
    kubernetes_host="https://kubernetes.default.svc:443" \
    disable_local_ca_jwt="false"
fi

write_k8s_role() {
  local mount="$1"
  local role_name="$2"
  local namespace="$3"
  local service_account="$4"
  local policy="$5"
  bao write "auth/${mount}/role/${role_name}" \
    bound_service_account_names="${service_account}" \
    bound_service_account_namespaces="${namespace}" \
    token_policies="${policy}" \
    token_ttl="30m" \
    token_max_ttl="1h"
}

# Primary cluster (cw-us-east-02a) control-plane and co-located spoke roles.
# Every role is strictly bound to one (namespace, service_account) pair — never '*'.
# Matches live VSO VaultAuth specs in iris-hub (`iris-hub`), finelog-hub (`finelog-hub`,
# policy `finelog-hub` -> secret/data/finelog/hub/*), and grafana (`grafana`,
# policy `grafana` -> secret/data/grafana/*).
write_k8s_role "kubernetes" "snapshot-backup" "openbao" "openbao-backup" "snapshot-backup"
write_k8s_role "kubernetes" "iris-hub" "iris-hub" "iris-hub-controller" "iris-hub"
write_k8s_role "kubernetes" "finelog-hub" "finelog-hub" "finelog-hub" "finelog-hub"
write_k8s_role "kubernetes" "loom-control-plane" "loom" "loom-control-plane" "loom-control-plane"
write_k8s_role "kubernetes" "loom-profile-claude" "loom" "loom-profile-claude" "loom-profile-claude"
write_k8s_role "kubernetes" "loom-profile-belay" "loom" "loom-profile-belay" "loom-profile-belay"
write_k8s_role "kubernetes" "loom-profile-pm" "loom" "loom-profile-pm" "loom-profile-pm"
write_k8s_role "kubernetes" "loom-profile-ops-report" "loom" "loom-profile-ops-report" "loom-profile-ops-report"
write_k8s_role "kubernetes" "grafana" "grafana" "grafana" "grafana"
write_k8s_role "kubernetes" "${CERT_MANAGER_DNS01_ROLE}" "${CERT_MANAGER_NAMESPACE}" "${CERT_MANAGER_DNS01_ROLE}" "${CERT_MANAGER_DNS01_ROLE}"
write_k8s_role "kubernetes" "${CERT_MANAGER_PG_GRAFANA_ROLE}" "grafana" "${CERT_MANAGER_PG_CLIENT_SA}" "${CERT_MANAGER_PG_GRAFANA_ROLE}"
write_k8s_role "kubernetes" "${CERT_MANAGER_PG_MARINA_ROLE}" "marina" "${CERT_MANAGER_PG_CLIENT_SA}" "${CERT_MANAGER_PG_MARINA_ROLE}"
write_k8s_role "kubernetes" "${CERT_MANAGER_PG_POSTGRES_ROLE}" "postgres" "${CERT_MANAGER_PG_CLIENT_SA}" "${CERT_MANAGER_PG_POSTGRES_ROLE}"
write_k8s_role "kubernetes" "iris-spoke-${PRIMARY_CLUSTER}" "iris" "iris-controller" "iris-spoke-${PRIMARY_CLUSTER}"
write_k8s_role "kubernetes" "finelog-spoke-${PRIMARY_CLUSTER}" "iris" "finelog" "finelog-spoke-${PRIMARY_CLUSTER}"

write_spoke_jwt_role() {
  local mount="$1"
  local role_name="$2"
  local namespace="$3"
  local service_account="$4"
  local policy="$5"
  jq -n \
    --arg subject "system:serviceaccount:${namespace}:${service_account}" \
    --arg policy "${policy}" \
    '{
      role_type: "jwt",
      user_claim: "sub",
      bound_audiences: ["vault"],
      bound_subject: $subject,
      token_policies: [$policy],
      token_ttl: "30m",
      token_max_ttl: "1h"
    }' | bao write "auth/${mount}/role/${role_name}" -
}

# Remote spoke clusters: configure stateless CKS OIDC JWT auth when the cluster's
# public OIDC issuer is provided, and always install least-privilege SA-bound roles.
for cluster in "${SPOKE_CLUSTERS[@]}"; do
  mount="k8s-${cluster}"
  env_key="$(tr '[:lower:]-' '[:upper:]_' <<<"${cluster}")"
  issuer_var="K8S_${env_key}_OIDC_ISSUER"
  iris_ns="iris"
  if [[ "${cluster}" == "cw-us-west-04a" ]]; then
    iris_ns="iris-ci"
  fi

  if [[ -n "${!issuer_var:-}" ]]; then
    bao write "auth/${mount}/config" \
      oidc_discovery_url="${!issuer_var}" \
      bound_issuer="${!issuer_var}"
    echo "  [configured] auth/${mount}/config (stateless CKS OIDC JWT) for spoke ${cluster}"
  else
    echo "  [stub] auth/${mount}/ enabled without config (set ${issuer_var} when onboarding ${cluster})"
  fi

  write_spoke_jwt_role "${mount}" "iris-spoke-${cluster}" "${iris_ns}" "iris-controller" "iris-spoke-${cluster}"
  write_spoke_jwt_role "${mount}" "finelog-spoke-${cluster}" "iris" "finelog" "finelog-spoke-${cluster}"
done

echo "==> 8. Configuring GitHub Actions JWT auth at auth/github"
bao write auth/github/config \
  oidc_discovery_url="https://token.actions.githubusercontent.com" \
  bound_issuer="https://token.actions.githubusercontent.com"

# Strictly bound to marin-community/marin on refs/heads/main — never wildcard refs or PR branches.
bao write auth/github/role/ci-main - <<EOF
{
  "role_type": "jwt",
  "user_claim": "actor",
  "bound_audiences": ["${OPENBAO_PUBLIC_URL}"],
  "bound_claims_type": "string",
  "bound_claims": {"repository":"marin-community/marin","ref":"refs/heads/main"},
  "token_policies": ["ci-main"],
  "token_ttl": "15m",
  "token_max_ttl": "30m"
}
EOF

# Strictly bound to marin-community/marin production GitHub Actions environment.
bao write auth/github/role/ci-production - <<EOF
{
  "role_type": "jwt",
  "user_claim": "actor",
  "bound_audiences": ["${OPENBAO_PUBLIC_URL}"],
  "bound_claims_type": "string",
  "bound_claims": {"repository":"marin-community/marin","environment":"production"},
  "token_policies": ["ci-main"],
  "token_ttl": "15m",
  "token_max_ttl": "30m"
}
EOF

echo "==> 9. Configuring OpenBao Identity OIDC provider for CoreWeave WIF"
# OpenBao appends `/v1/identity/oidc` automatically in discovery (`issuer` = base URL).
bao write identity/oidc/config \
  issuer="${OPENBAO_PUBLIC_URL}"

bao write identity/oidc/key/coreweave - <<EOF
{
  "algorithm": "RS256",
  "rotation_period": "24h",
  "verification_ttl": "24h",
  "allowed_client_ids": ["*"]
}
EOF

write_cw_oidc_role() {
  local role_name="$1"
  local client_id="$2"
  local template_json="$3"
  jq -n \
    --arg key "coreweave" \
    --arg ttl "1h" \
    --arg client_id "${client_id}" \
    --arg template "${template_json}" \
    '{key: $key, ttl: $ttl, client_id: $client_id, template: $template}' \
    | bao write "identity/oidc/role/${role_name}" -
}

# Scoped `client_id` (= JWT `aud`) and claims for CoreWeave Organization Access Policies.
# OpenBao forbids overriding the reserved `sub` claim in templates.
write_cw_oidc_role "cw-human" "cwobject-human" '{"role":"human","entity":{{identity.entity.name}}}'
write_cw_oidc_role "cw-finelog-hub" "cwobject-finelog-hub" '{"service":"finelog-hub","cw_role":"cw-finelog-hub"}'
write_cw_oidc_role "cw-finelog-spoke" "cwobject-finelog-spoke" '{"service":"finelog-spoke","cw_role":"cw-finelog-spoke"}'
write_cw_oidc_role "cw-iris-hub" "cwobject-iris-hub" '{"service":"iris-hub","cw_role":"cw-iris-hub"}'
write_cw_oidc_role "cw-iris-spoke" "cwobject-iris-spoke" '{"service":"iris-spoke","cw_role":"cw-iris-spoke"}'
write_cw_oidc_role "cw-openbao-backup" "cwobject-openbao-backup" '{"service":"openbao-backup","cw_role":"cw-openbao-backup"}'
write_cw_oidc_role "cw-task-user" "cwobject-task-user" '{"service":"task-user","cw_role":"cw-task-user"}'
write_cw_oidc_role "cw-task-belay" "cwobject-task-belay" '{"service":"task-belay","cw_role":"cw-task-belay"}'

echo "==> 10. Configuring OpenBao PKI (isolated server CA and Postgres client CA)"
# Two cryptographically independent CA hierarchies:
#   1. pki/ -> pki_int/ ("Marin Internal Server CA"): server-only TLS certificates
#      (client_flag=false, allow_ip_sans=false, allow_localhost=false).
#   2. pki_pg_client/ ("Marin Postgres Client CA"): independent client-only CA
#      (server_flag=false, client_flag=true) with per-namespace roles so no namespace
#      can mint certs for another namespace's DB roles or streaming_replica, and no
#      server certificate from pki_int/ can ever authenticate to PostgreSQL.
#
# All leaf roles use no_store=true and short lifetimes (72h default, 168h max).
# OpenBao cannot revoke unstored certs and openbao.oa.dev sits behind Cloudflare
# Access, so CRL/AIA URLs are intentionally left unset and revocation relies on
# short certificate lifetimes and CA rotation.
enable_secret_engine "${PKI_ROOT_MOUNT}" "pki" -max-lease-ttl="${PKI_ROOT_TTL}"
enable_secret_engine "${PKI_SERVER_INT_MOUNT}" "pki" -max-lease-ttl="${PKI_INT_TTL}"
enable_secret_engine "${PKI_PG_CLIENT_MOUNT}" "pki" -max-lease-ttl="${PKI_ROOT_TTL}"

ensure_internal_root_ca() {
  local mount="$1"
  local common_name="$2"
  local issuer_name="$3"
  local existing_issuer
  existing_issuer="$(bao read -format=json "${mount}/config/issuers" | jq -r '.data.default // empty')"
  if [[ -n "${existing_issuer}" ]]; then
    echo "  [ok] ${mount}/ CA already initialized (${existing_issuer})"
  else
    bao write "${mount}/root/generate/internal" \
      common_name="${common_name}" \
      issuer_name="${issuer_name}" \
      key_type="ec" \
      key_bits="${PKI_ROOT_KEY_BITS}" \
      ttl="${PKI_ROOT_TTL}" >/dev/null
    echo "  [created] ${mount}/ CA (${common_name})"
  fi
}

clear_pki_urls() {
  local mount="$1"
  bao write "${mount}/config/urls" \
    issuing_certificates="" \
    crl_distribution_points="" >/dev/null
}

ensure_internal_root_ca "${PKI_ROOT_MOUNT}" "Marin Internal Root CA" "marin-root-2026"
ensure_internal_root_ca "${PKI_PG_CLIENT_MOUNT}" "Marin Postgres Client CA" "marin-pg-client-root-2026"

# Publish the public root CA certificate to KV so VSO can sync it to clients
# verifying internal server TLS (e.g. Marina and Grafana verifying Postgres).
INTERNAL_ROOT_CA_PEM="$(bao read -field=certificate "${PKI_ROOT_MOUNT}/cert/ca")"
bao kv put secret/shared/internal-ca "ca.crt=${INTERNAL_ROOT_CA_PEM}" >/dev/null

INT_DEFAULT_ISSUER="$(bao read -format=json "${PKI_SERVER_INT_MOUNT}/config/issuers" | jq -r '.data.default // empty')"
if [[ -n "${INT_DEFAULT_ISSUER}" ]]; then
  echo "  [ok] ${PKI_SERVER_INT_MOUNT}/ intermediate CA already initialized (${INT_DEFAULT_ISSUER})"
else
  INT_CSR="$(bao write -field=csr "${PKI_SERVER_INT_MOUNT}/intermediate/generate/internal" \
    common_name="Marin Internal Server CA" \
    issuer_name="marin-server-intermediate-2026" \
    key_type="ec" \
    key_bits="256")"
  SIGNED_BUNDLE="$(bao write -field=certificate "${PKI_ROOT_MOUNT}/root/sign-intermediate" \
    csr="${INT_CSR}" \
    format="pem_bundle" \
    ttl="${PKI_INT_TTL}")"
  bao write "${PKI_SERVER_INT_MOUNT}/intermediate/set-signed" certificate="${SIGNED_BUNDLE}" >/dev/null
  echo "  [created] ${PKI_SERVER_INT_MOUNT}/ intermediate CA signed by ${PKI_ROOT_MOUNT}/ root CA"
fi

for pki_mount in "${PKI_ROOT_MOUNT}" "${PKI_SERVER_INT_MOUNT}" "${PKI_PG_CLIENT_MOUNT}"; do
  clear_pki_urls "${pki_mount}"
done

# Namespace-scoped server-only TLS role for CNPG Postgres (*.postgres.svc[.cluster.local]).
bao write "${PKI_SERVER_INT_MOUNT}/roles/postgres-server" \
  allowed_domains="postgres.svc,postgres.svc.cluster.local" \
  allow_subdomains="true" \
  allow_bare_domains="false" \
  allow_glob_domains="false" \
  allow_ip_sans="false" \
  allow_localhost="false" \
  enforce_hostnames="true" \
  server_flag="true" \
  client_flag="false" \
  ext_key_usage="ServerAuth" \
  key_type="any" \
  no_store="true" \
  ttl="${PKI_LEAF_TTL}" \
  max_ttl="${PKI_LEAF_MAX_TTL}" >/dev/null

write_pg_client_pki_role() {
  local role_name="$1"
  local allowed_cns="$2"
  bao write "${PKI_PG_CLIENT_MOUNT}/roles/${role_name}" \
    allowed_domains="${allowed_cns}" \
    allow_bare_domains="true" \
    allow_subdomains="false" \
    allow_glob_domains="false" \
    allow_ip_sans="false" \
    allow_localhost="false" \
    enforce_hostnames="false" \
    server_flag="false" \
    client_flag="true" \
    ext_key_usage="ClientAuth" \
    key_type="any" \
    no_store="true" \
    ttl="${PKI_LEAF_TTL}" \
    max_ttl="${PKI_LEAF_MAX_TTL}" >/dev/null
}

# Per-namespace PostgreSQL client roles: each namespace can mint only its own DB role CNs.
# streaming_replica (REPLICATION privilege) is isolated exclusively to namespace `postgres`.
write_pg_client_pki_role "postgres-replication" "streaming_replica"
write_pg_client_pki_role "marina" "marina,marina_public_ro"
write_pg_client_pki_role "grafana" "grafana"

echo "==> OpenBao bootstrap complete."
echo "Next steps:"
echo "  1. Verify OIDC login as an operator and revoke the initial root token:"
echo "       bao token revoke -self"
echo "  2. Seed secret/openbao/r2-backup (or create K8s Secret openbao-r2-backup-creds)"
echo "     with a narrow R2 token scoped only to s3://marin-na/openbao-snapshots/."
