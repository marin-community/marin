# Per-user isolated KV v2 vault under secret/users/<email>/*.
# Templated with `{{oidc_accessor}}` (the OIDC auth mount accessor) so each
# authenticated user can only manage their own personal secrets and mint
# policy-restricted Iris task tokens through the `iris-task` token role.

path "secret/data/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}/*" {
  capabilities = ["create", "read", "update", "delete"]
}

path "secret/metadata/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}/*" {
  capabilities = ["read", "list", "delete"]
}

path "secret/metadata/users/{{identity.entity.aliases.{{oidc_accessor}}.name}}" {
  capabilities = ["list"]
}

path "auth/token/create/iris-task" {
  capabilities = ["create", "update"]
}
