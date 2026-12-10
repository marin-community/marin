# GitHub Actions CI on main/production only (auth/github JWT roles `ci-main` / `ci-production`).
# Bound strictly to repository=marin-community/marin AND ref=refs/heads/main (or environment=production).

path "secret/data/ci/main/*" {
  capabilities = ["read"]
}

path "secret/data/marina/ci-cf-access" {
  capabilities = ["read"]
}
