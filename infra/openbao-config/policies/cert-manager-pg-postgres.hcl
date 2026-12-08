# cert-manager OpenBao PKI Issuers in namespace `postgres`.
# Restricted strictly to CNPG server TLS (*.postgres.svc[.cluster.local]) and
# CNPG streaming_replica replication client certs.

path "pki_int/sign/postgres-server" {
  capabilities = ["create", "update"]
}

path "pki_pg_client/sign/postgres-replication" {
  capabilities = ["create", "update"]
}
