# cert-manager OpenBao PKI Issuer in namespace `loom`.
# Restricted strictly to signing PostgreSQL mTLS client certs for CN=codehealth.

path "pki_pg_client/sign/codehealth" {
  capabilities = ["create", "update"]
}
