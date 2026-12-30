# Read-only access to shared research team task secrets.

path "secret/data/tasks/teams/research/*" {
  capabilities = ["read"]
}
