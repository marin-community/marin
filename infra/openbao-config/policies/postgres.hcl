# CloudNativePG Postgres cluster (namespace `postgres`, SA `postgres`).
# Read-only access strictly to Barman S3 backup credentials; application roles
# authenticate via passwordless OpenBao PKI mTLS client certificates and
# network superuser login is disabled (`enableSuperuserAccess: false`).

path "secret/data/postgres/barman-s3" {
  capabilities = ["read"]
}
