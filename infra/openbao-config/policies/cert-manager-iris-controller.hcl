# cert-manager OpenBao PKI Issuer for Iris production spoke controller intra-cluster TLS.
# Restricted strictly to signing server certs for iris-controller-svc.iris.svc.cluster.local.

path "pki_int/sign/iris-controller" {
  capabilities = ["create", "update"]
}
