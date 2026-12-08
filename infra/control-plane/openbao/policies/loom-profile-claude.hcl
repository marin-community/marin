# Loom profile: claude (namespace `loom`, SA `loom-profile-claude`).
# Read-only access strictly to the `claude` profile secret subtree.

path "secret/data/loom/profiles/claude/*" {
  capabilities = ["read"]
}
