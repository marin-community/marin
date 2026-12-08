# Templated per-cluster policy for an Iris spoke controller.
# Rendered by bootstrap.sh with `{{cluster}}` substituted for each spoke
# (cw-us-east-02a, cw-rno2a, cw-us-east-08a, cw-us-west-04a).

path "secret/data/iris/spokes/{{cluster}}/*" {
  capabilities = ["read"]
}

path "secret/data/shared/principal-directory" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-iris-spoke" {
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
