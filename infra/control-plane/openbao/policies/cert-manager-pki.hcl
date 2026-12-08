# cert-manager OpenBao PKI ClusterIssuers (cw-us-east-02a).
# Permitted only to sign CSRs against the two explicit intermediate PKI roles;
# zero KV secret read access and zero access to the root CA.

path "pki_int/sign/marin-internal" {
  capabilities = ["create", "update"]
}

path "pki_int/sign/postgres-client" {
  capabilities = ["create", "update"]
}
