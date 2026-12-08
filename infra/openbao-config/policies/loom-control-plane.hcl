# Loom control plane (namespace `loom`, SA `loom-control-plane`).
# Read-only access strictly to Loom control-plane runtime secrets;
# isolated from per-profile agent secrets.

path "secret/data/loom/control-plane/*" {
  capabilities = ["read"]
}
