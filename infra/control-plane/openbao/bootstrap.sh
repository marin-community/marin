#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Idempotent Day-0 bootstrap script for OpenBao on cw-us-east-02a.
#
# Handles ONLY one-time immutable foundation state that stays out of Pulumi:
#   - Base secret mounts (secret/, pki/, pki_int/, pki_pg_client/)
#   - Root and Intermediate CA private keys + publishing public CA PEM to secret/shared/internal-ca
#   - Enabling stdout JSON audit device
#   - Enabling auth/kubernetes + auth/oidc and writing auth/oidc/config (so oidc_client_secret
#     never enters Pulumi state)
#   - Seeding the initial `operator-admin` policy before the first `pulumi -C infra/openbao-config up`
#     creates the operator OIDC login role, all declarative policies, auth roles, CoreWeave WIF
#     OIDC roles, and PKI signing roles.
#
# Prerequisites:
#   1. OpenBao 3-node HA Raft cluster is deployed (`pulumi -C infra/control-plane up`) and initialized:
#        kubectl -n openbao exec -it openbao-0 -- bao operator init -key-shares=5 -key-threshold=3
#   2. All 3 Raft nodes are unsealed with 3 of the 5 Shamir key shares.
#   3. Port-forward `svc/openbao-active` (`kubectl -n openbao port-forward svc/openbao-active 8200:8200`)
#      and export BAO_ADDR=http://127.0.0.1:8200 and BAO_TOKEN (initial root token).
#
# Optional environment variables:
#   OIDC_DISCOVERY_URL      - OIDC issuer URL (Google Workspace or Cloudflare Access OIDC)
#   OIDC_CLIENT_ID          - OIDC client ID
#   OIDC_CLIENT_SECRET      - OIDC client secret (kept in operator env, never committed or in Pulumi)
#   K8S_CW_US_EAST_02A_HOST - Optional override for in-cluster K8s API URL (default: https://kubernetes.default.svc:443)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPERATOR_POLICY_FILE="${SCRIPT_DIR}/../../openbao-config/policies/operator-admin.hcl"
PKI_ROOT_MOUNT="pki"
PKI_SERVER_INT_MOUNT="pki_int"
PKI_PG_CLIENT_MOUNT="pki_pg_client"
PKI_ROOT_TTL="87600h"
PKI_ROOT_KEY_BITS="384"
PKI_INT_TTL="43800h"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' not found in PATH" >&2
    exit 1
  fi
}

require_cmd bao
require_cmd jq

: "${BAO_ADDR:?BAO_ADDR must be set (port-forward svc/openbao-active and set http://127.0.0.1:8200)}"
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

echo "==> 1. Enabling KV v2 and PKI secret engines"
enable_secret_engine "secret" "kv-v2"
enable_secret_engine "${PKI_ROOT_MOUNT}" "pki" -max-lease-ttl="${PKI_ROOT_TTL}"
enable_secret_engine "${PKI_SERVER_INT_MOUNT}" "pki" -max-lease-ttl="${PKI_INT_TTL}"
enable_secret_engine "${PKI_PG_CLIENT_MOUNT}" "pki" -max-lease-ttl="${PKI_ROOT_TTL}"

echo "==> 2. Checking stdout JSON audit device"
if bao audit list -format=json | jq -e 'has("stdout/")' >/dev/null; then
  echo "  [ok] audit device stdout/ already enabled"
else
  if bao audit enable -path="stdout" file file_path="stdout" format="json"; then
    echo "  [created] audit device stdout/ (file_path=stdout, format=json)"
  else
    echo "  [note] runtime audit enable unavailable; ensure declarative audit stanza is set in OpenBao HCL"
  fi
fi

echo "==> 3. Initializing immutable Root and Intermediate CAs"
ensure_internal_root_ca "${PKI_ROOT_MOUNT}" "Marin Internal Root CA" "marin-root-2026"
ensure_internal_root_ca "${PKI_PG_CLIENT_MOUNT}" "Marin Postgres Client CA" "marin-pg-client-root-2026"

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

echo "==> 4. Configuring base Kubernetes and OIDC auth mounts"
enable_auth_method "kubernetes" "kubernetes"
bao write auth/kubernetes/config \
  kubernetes_host="${K8S_CW_US_EAST_02A_HOST:-https://kubernetes.default.svc:443}" \
  disable_local_ca_jwt="false"

enable_auth_method "oidc" "oidc"
if [[ -n "${OIDC_DISCOVERY_URL:-}" && -n "${OIDC_CLIENT_ID:-}" && -n "${OIDC_CLIENT_SECRET:-}" ]]; then
  bao write auth/oidc/config \
    oidc_discovery_url="${OIDC_DISCOVERY_URL}" \
    bound_issuer="${OIDC_DISCOVERY_URL%/}" \
    oidc_client_id="${OIDC_CLIENT_ID}" \
    oidc_client_secret="${OIDC_CLIENT_SECRET}" \
    default_role="human-s3"
  echo "  [configured] auth/oidc/config"
else
  echo "  [skipped] auth/oidc/config (set OIDC_DISCOVERY_URL, OIDC_CLIENT_ID, OIDC_CLIENT_SECRET to configure)"
fi

echo "==> 5. Seeding Day-0 operator-admin policy for Pulumi handoff"
bao policy write "operator-admin" "${OPERATOR_POLICY_FILE}"

echo "==> Day-0 OpenBao bootstrap complete."
echo "Next steps:"
echo "  1. Apply all declarative OpenBao policies, auth roles, CoreWeave WIF OIDC roles, and PKI roles:"
echo "       export VAULT_TOKEN=\"\${BAO_TOKEN}\""
echo "       pulumi -C infra/openbao-config up --stack cw-us-east-02a"
echo "  2. Verify OIDC login as an operator (\`bao login -method=oidc role=operator\`) and revoke the initial root token."
