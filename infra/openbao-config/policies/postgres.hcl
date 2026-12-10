# CloudNativePG Postgres cluster (namespace `postgres`, SA `postgres`).
# Read-only access strictly to superuser and Barman S3 backup secrets; application
# roles authenticate via passwordless OpenBao PKI mTLS client certificates.

path "secret/data/postgres/superuser" {
  capabilities = ["read"]
}

path "secret/data/postgres/barman-s3" {
  capabilities = ["read"]
}
