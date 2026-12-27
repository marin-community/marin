# Read-only access to shared smoke/CI team task secrets.

path "secret/data/tasks/teams/smoke/*" {
  capabilities = ["read"]
}
