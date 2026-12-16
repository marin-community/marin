# Grafana observability stack (namespace `grafana`, SA `grafana`).
# Read-only access strictly to Grafana secrets (including Iris service token).

path "secret/data/grafana/*" {
  capabilities = ["read"]
}

path "secret/data/shared/internal-ca" {
  capabilities = ["read"]
}
