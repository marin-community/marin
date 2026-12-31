# Marina public applet reader (namespace `marina`, SA `marina-public-applets`).
# Read-only access solely to the dedicated read-only CoreWeave WIF OIDC token
# (zero KV secrets). Postgres access uses a dedicated `marina_public_ro` mTLS
# client certificate.

path "identity/oidc/token/cw-marina-public-ro" {
  capabilities = ["read"]
}
