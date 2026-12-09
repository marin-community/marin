# Templated per-cluster policy for a Finelog regional spoke server.
# Rendered by bootstrap.sh with `{{cluster}}` substituted for each spoke
# (cw-us-east-02a, cw-rno2a, cw-us-east-08a, cw-us-west-04a).

path "secret/data/finelog/spokes/{{cluster}}/*" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-finelog-spoke" {
  capabilities = ["read"]
}
