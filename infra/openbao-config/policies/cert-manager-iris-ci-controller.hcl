# cert-manager OpenBao PKI Issuer for Iris CI spoke controller intra-cluster TLS.
# Restricted strictly to signing server certs for iris-ci-controller-svc.iris-ci.svc.cluster.local.

path "pki_int/sign/iris-ci-controller" {
  capabilities = ["create", "update"]
}
