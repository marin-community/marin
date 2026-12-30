# Per-user isolated KV v2 vault under secret/tasks/users/<email>/*.
# Templated with `{{oidc_accessor}}` (the OIDC auth mount accessor) so each
# authenticated user can manage only their own task secrets.

path "secret/data/tasks/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}/*" {
  capabilities = ["create", "read", "update", "delete", "list"]
}

path "secret/metadata/tasks/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}/*" {
  capabilities = ["create", "read", "update", "delete", "list"]
}

path "secret/metadata/tasks/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}" {
  capabilities = ["list"]
}
