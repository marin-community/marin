# Read-only access to shared research team secrets eligible for Iris tasks.

path "secret/data/teams/research/*" {
  capabilities = ["read"]
}
