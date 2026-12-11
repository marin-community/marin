# Raft snapshot backup CronJob (namespace `openbao`, SA `openbao-backup`).
# Read-only access strictly to the Raft snapshot API; cannot read KV secrets.

path "sys/storage/raft/snapshot" {
  capabilities = ["read"]
}

path "identity/oidc/token/cw-openbao-backup" {
  capabilities = ["read"]
}
