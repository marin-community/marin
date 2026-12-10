# Loom control plane (namespace `loom`, SA `loom-control-plane`).
# Read-only access strictly to Loom control-plane runtime secrets, Marina
# Cloudflare Access service-token credentials, and the public internal root CA
# bundle (for Postgres `context` DB mTLS server CA verification); isolated from
# per-profile agent secrets.

path "secret/data/loom/control-plane/env" {
  capabilities = ["read"]
}

path "secret/data/loom/control-plane/marina-cf-access" {
  capabilities = ["read"]
}

path "secret/data/shared/internal-ca" {
  capabilities = ["read"]
}
