# Loom profile: pm (namespace `loom`, SA `loom-profile-pm`).
# Read-only access strictly to the `pm` profile runtime secret leaf.

path "secret/data/loom/profiles/pm/env" {
  capabilities = ["read"]
}
