# Loom profile: claude (namespace `loom`, SA `loom-profile-claude`).
# Read-only access strictly to the `claude` profile runtime secret leaf.

path "secret/data/loom/profiles/claude/env" {
  capabilities = ["read"]
}
