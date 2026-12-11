# Finelog Hub server (namespace `finelog-hub`, SA `finelog-hub`).
# Read-only access strictly to Finelog Hub secrets.

path "secret/data/finelog/hub/*" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-finelog-hub" {
  capabilities = ["read"]
}
