# Iris Hub controller (namespace `iris-hub`, SA `iris-hub-controller`).
# Read-only access to Iris Hub secrets and the shared principal directory.

path "secret/data/iris/hub/*" {
  capabilities = ["read"]
}

path "secret/data/shared/principal-directory" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-iris-hub" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-task-user" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-task-belay" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-ood-evals" {
  capabilities = ["read"]
}
