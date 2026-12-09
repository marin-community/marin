# cert-manager OpenBao PKI Issuer in namespace `grafana`.
# Restricted strictly to signing PostgreSQL mTLS client certs for CN=grafana.

path "pki_pg_client/sign/grafana" {
  capabilities = ["create", "update"]
}
