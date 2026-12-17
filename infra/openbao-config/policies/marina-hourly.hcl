# Marina hourly background jobs (namespace `marina`, SA `marina-hourly`).
# Exclusive reader of `secret/data/marina/marinmirror`, plus Marina object storage
# credentials, the public internal root CA bundle (for `verify-full` against Postgres),
# and CoreWeave WIF OIDC token. Postgres auth uses passwordless mTLS.

path "secret/data/marina/marinmirror" {
  capabilities = ["read"]
}

path "secret/data/marina/storage-credentials" {
  capabilities = ["read"]
}

path "secret/data/shared/internal-ca" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-marina" {
  capabilities = ["read"]
}
