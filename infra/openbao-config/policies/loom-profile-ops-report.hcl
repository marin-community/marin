# Loom profile: ops-report (namespace `loom`, SA `loom-profile-ops-report`).
# Read-only access strictly to the `ops-report` profile runtime secret leaf.

path "secret/data/loom/profiles/ops-report/env" {
  capabilities = ["read"]
}
