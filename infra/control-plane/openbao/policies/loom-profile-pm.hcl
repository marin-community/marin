# Loom profile: pm (namespace `loom`, SA `loom-profile-pm`).
# Read-only access strictly to the `pm` profile secret subtree.

path "secret/data/loom/profiles/pm/*" {
  capabilities = ["read"]
}
