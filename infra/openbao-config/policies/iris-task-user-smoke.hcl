# Per-user read-only KV v2 access for smoke-cluster Iris tasks authenticated via
# `iris-jwt-<cluster>`. Templated with `{{iris_jwt_accessor}}` so a task JWT with
# `sub=<email>` can read only `secret/tasks/users/<email>/smoke/*` and cannot
# read production personal secrets such as `secret/tasks/users/<email>/hf`.

path "secret/data/tasks/users/{{identity.entity.aliases.{{iris_jwt_accessor}}.name}}/smoke/*" {
  capabilities = ["read"]
}
