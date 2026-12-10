# Loom profile: belay (namespace `loom`, SA `loom-profile-belay`).
# Read-only access strictly to the `belay` profile runtime secret leaf
# (Claude OAuth token, Belay W&B key, and scoped CoreWeave object storage
# credentials).

path "secret/data/loom/profiles/belay/env" {
  capabilities = ["read"]
}
