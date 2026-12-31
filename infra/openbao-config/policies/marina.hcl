# Marina web runtime (namespace `marina`, SA `marina`).
# Read-only access strictly to Marina runtime secrets, the public internal root CA
# bundle (for `verify-full` against Postgres), and CoreWeave WIF OIDC token.
# Postgres auth uses passwordless mTLS client certificates; `marinmirror` is restricted
# to `marina-hourly`.

path "secret/data/marina/storage-credentials" {
  capabilities = ["read"]
}

path "secret/data/marina/cf-access" {
  capabilities = ["read"]
}

path "secret/data/marina/iris-cf-access" {
  capabilities = ["read"]
}

path "secret/data/marina/finelog" {
  capabilities = ["read"]
}

path "secret/data/shared/internal-ca" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-marina" {
  capabilities = ["read"]
}
