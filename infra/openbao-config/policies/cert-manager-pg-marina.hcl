# cert-manager OpenBao PKI Issuer in namespace `marina`.
# Restricted strictly to signing PostgreSQL mTLS client certs for CN=marina / marina_public_ro.

path "pki_pg_client/sign/marina" {
  capabilities = ["create", "update"]
}
