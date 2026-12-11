# Human CoreWeave S3 access via OpenBao OIDC token exchange.
# Assigned to all authenticated Open-Athena OIDC users.

path "identity/oidc/token/cw-human" {
  capabilities = ["read"]
}
