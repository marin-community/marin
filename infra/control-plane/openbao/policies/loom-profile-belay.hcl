# Loom profile: belay (namespace `loom`, SA `loom-profile-belay`).
# Read-only access strictly to the `belay` profile secret subtree
# (Belay W&B key and scoped CoreWeave object storage credentials).

path "secret/data/loom/profiles/belay/*" {
  capabilities = ["read"]
}
