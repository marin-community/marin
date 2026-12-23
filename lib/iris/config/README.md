# Iris cluster configs

`iris --cluster=<name>` resolves `<name>` against the top-level `*.yaml` files
here (plus `~/.config/marin/clusters`, which wins on conflict). Subdirectories
are not searched.

Naming convention:

- **Live clusters** — bare names. CoreWeave hub: `marin.yaml`; CoreWeave
  spokes: `cw-<region>.yaml` (e.g. `cw-us-east-02a.yaml`, `cw-rno2a.yaml`,
  `cw-us-east-08a.yaml`, `cw-us-west-01a.yaml`, `cw-us-west-04a.yaml`).
- **`ci-*.yaml`** — CI and test-harness configs; not real long-lived clusters.
- **`examples/`** — reference templates. Deliberately outside name resolution;
  pass an explicit path to use one.

`auth.user_roles` assigns roles to verified Cloudflare Access email addresses. An
entry takes precedence over `auth.admin_users` and the default role. Supported
roles are `admin`, `user`, and `dashboard`.

To keep a personal email out of Git, reference its opaque principal ID in
`auth.user_roles`, `auth.admin_users`, `auth.allowed_submitters`, or
`user_budgets[].user_ids`, and mount the principal directory from OpenBao via
Vault Secrets Operator (VSO):

```yaml
auth:
  principal_directory:
    - file:/run/rigging/secrets/IRIS_PRINCIPAL_DIRECTORY
  user_roles:
    "principal:human-NNN": user
```

Replace `human-NNN` with the account's registered principal ID.
The deployed controller image must include `auth.user_roles` support in both
Python and Rust.

CoreWeave spokes declare `controller.coreweave.synced_secrets` so VSO syncs the
signing key, principal directory, and storage credentials from OpenBao into
Kubernetes Secrets, and deployment preflight reads them through the operator's
kubeconfig. Without `synced_secrets`, the deploy operator resolves the configured
references and writes them into the `iris-controller-secrets` Secret. Either way
the rendered config uses controller-only file references that task Pods do not
mount. Operators need cluster Secret access; ordinary submitters do not need it
for login or submission.
Use tracked configs for normal start and restart commands. Preflight rejects a
missing, malformed, or incomplete directory before stopping a controller.
Startup resolves role, admission, and budget identities before persistent-state
changes. ConfigMaps retain the references.

Pass application credentials explicitly through `EnvironmentSpec.secrets`; see
[secret delivery](../docs/secrets.md). Cluster configs have no application secret
defaults. `task_env`, `.marin.yaml` and job `-e` values use environment delivery.
