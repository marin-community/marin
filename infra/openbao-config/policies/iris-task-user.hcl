# Per-user read-only KV v2 access for Iris tasks authenticated via `iris-jwt-<cluster>`.
# Templated with `{{iris_jwt_accessor}}` (the cluster's Iris JWT auth mount accessor)
# so a task JWT with `sub=<email>` can read only `secret/tasks/users/<email>/*`.

path "secret/data/tasks/users/{{identity.entity.aliases.{{iris_jwt_accessor}}.name}}/*" {
  capabilities = ["read"]
}
