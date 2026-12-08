# Loom CoreWeave deployment (`marin-loom-cw`)

Clean Kubernetes deployment for `loom.oa.dev` on CoreWeave `cw-us-east-02a` (`namespace: loom`).
This stack replaces the retired GCE host in [`infra/loom`](../loom/README.md) with zero GCP Secret Manager,
VM metadata, or ambient GCP service-account dependencies.

## Security model

- **Control-plane isolation.** The Loom pod is pinned to the tainted control-plane NodePool
  (`marin.oa.dev/control-plane=true:NoSchedule`), sets `automountServiceAccountToken: false`,
  and uses a `NetworkPolicy` (`loom-isolation`) that allows egress only to CoreDNS (`kube-system:53`),
  OpenBao (`openbao:8200`), and public HTTPS (`0.0.0.0/0` excluding RFC1918, CGNAT, and link-local ranges).
  Loom cannot reach the Kubernetes API server or task/worker pods in the `iris` namespace.
- **Scoped OpenBao secrets via VSO.** Vault Secrets Operator syncs six separate Kubernetes Secrets
  using five dedicated `ServiceAccount` + `VaultAuth` pairs backed by declarative least-privilege
  OpenBao policies and Kubernetes auth roles in [`infra/openbao-config/`](../openbao-config/) (note:
  #13074 pruned the five Loom OpenBao roles/policies — including `loom-control-plane` — until Loom's
  rollout PR restores them in [`infra/openbao-config/`](../openbao-config/) with read access to
  `secret/data/loom/control-plane/env` and `secret/data/loom/control-plane/marina-cf-access`):
  - `secret/data/loom/control-plane/env` (role/SA `loom-control-plane`) → `loom-control-plane-secrets`
    (mounted only on the `loom` server container, never on `dind` or session containers).
  - `secret/data/loom/control-plane/marina-cf-access` (role/SA `loom-control-plane`, reusing
    `loom-control-plane-auth`) → `loom-marina-cf-access` (projected via explicit `secretKeyRef`
    env vars `MARINA_CF_ACCESS_CLIENT_ID` and `MARINA_CF_ACCESS_CLIENT_SECRET` only onto the `loom`
    server container, never on `dind` or session containers).
  - `secret/data/loom/profiles/claude/env` (role/SA `loom-profile-claude`) → `/run/rigging/secrets/claude`
  - `secret/data/loom/profiles/belay/env` (role/SA `loom-profile-belay`) → `/run/rigging/secrets/belay`
  - `secret/data/loom/profiles/pm/env` (role/SA `loom-profile-pm`) → `/run/rigging/secrets/pm`
  - `secret/data/loom/profiles/ops-report/env` (role/SA `loom-profile-ops-report`) → `/run/rigging/secrets/ops-report`
- **Remote MCPs (Marina).** `remoteMcps` registers Marina's authenticated Streamable HTTP endpoints
  as `/marina/api` (`https://marina.oa.dev/api/marina/mcp/`) and `/marina-read/api`
  (`https://marina.oa.dev/api/marina/mcp/read/`) using `cf_access_service_token` auth backed by
  `loom-marina-cf-access` (zero plaintext secrets in `Pulumi.cw-us-east-02a.yaml`, Pulumi state,
  or the `loom-deployment-manifest` ConfigMap). The interactive `marina` profile selects only the
  `marina-read` group; every other profile explicitly enumerates its allowed groups rather than
  using `mcpAccess: all`. Activation requires a Loom image supporting `cf_access_service_token`
  remote MCP entries in `/api/deployment/reconcile`.
- **Clean-slate DinD & isolated session homes.** Session containers run inside a `docker:27.5.1-dind`
  sidecar over a pod-local Unix socket (`/var/run/dind/docker.sock`) backed by an ephemeral `emptyDir`
  (`200Gi` limit), with `icc: false` and `no-new-privileges: true`. Loom mounts a fresh `50Gi` PVC
  (`loom-state`) for SQLite metadata only and enables `LOOM_SESSION_ISOLATED_HOME=true` (no shared
  session home volume).
- **Public connector with `/metrics` blocked.** Traefik exposes `https://loom.oa.dev` with
  `letsencrypt-http01-prod` TLS and stamps `X-Loom-Forwarded: 1`, keeping `/mcp`, `/oauth/*`, and
  `/.well-known/oauth-*` reachable for the `claude.ai` connector while a `/metrics` ingress with a
  loopback-only `ipAllowList` middleware blocks external metrics scrapes.

## Shared profile prose

Profile instructions and watch prompts stay in [`infra/loom/profiles/`](../loom/profiles) and
[`infra/loom/watches/`](../loom/watches). `Pulumi.cw-us-east-02a.yaml` references them via
`../loom/profiles/<name>/AGENTS.md` and `../loom/watches/<name>.md` and compiles them into the
`loom-deployment-manifest` ConfigMap.

## Prerequisites

1. `infra/control-plane` deployed on `cw-us-east-02a` (tainted control-plane NodePool, `loom`
   namespace, OpenBao HA unsealed and bootstrapped, VSO running).
2. [`infra/openbao-config/`](../openbao-config/) updated and applied with the five Loom OpenBao
   policies and Kubernetes auth roles (`loom-control-plane` and `loom-profile-*`), which #13074
   pruned until Loom's rollout PR restores them; `loom-control-plane` must grant read access to both
   `secret/data/loom/control-plane/env` and `secret/data/loom/control-plane/marina-cf-access`.
3. OpenBao KV-v2 secrets populated at:
   - `secret/loom/control-plane/env` (`LOOM_OWNER_GITHUB`, `LOOM_GITHUB_APP_ID`, `LOOM_GITHUB_APP_SLUG`,
     `LOOM_GITHUB_APP_PRIVATE_KEY`, `LOOM_GITHUB_WEBHOOK_SECRET`, `LOOM_GITHUB_CLIENT_ID`,
     `LOOM_GITHUB_CLIENT_SECRET`)
   - `secret/loom/control-plane/marina-cf-access` (`MARINA_CF_ACCESS_CLIENT_ID`,
     `MARINA_CF_ACCESS_CLIENT_SECRET` from the `marina-loom` Cloudflare Access service token
     provisioned by `infra/control-plane`)
   - `secret/loom/profiles/claude/env` (`CLAUDE_CODE_OAUTH_TOKEN`)
   - `secret/loom/profiles/belay/env` (`CLAUDE_CODE_OAUTH_TOKEN`, `WANDB_API_KEY`, `CW_KEY_ID`, `CW_KEY_SECRET`)
   - `secret/loom/profiles/pm/env` (`CLAUDE_CODE_OAUTH_TOKEN`, `BOARD_GITHUB_TOKEN`)
   - `secret/loom/profiles/ops-report/env` (`CLAUDE_CODE_OAUTH_TOKEN`)
4. Local kubeconfig with context `marin-gpu_US-EAST-02A`, GHCR push credentials, CoreWeave S3
   credentials for the `s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`
   Pulumi backend, and the Pulumi stack passphrase from OpenBao (`secret/marin/pulumi`).

## Deploy

```bash
export AWS_ENDPOINT_URL_S3="https://cwobject.com"
export AWS_REGION="us-east-02a"
export AWS_ACCESS_KEY_ID="<cw-s3-pulumi-state-access-key-id>"
export AWS_SECRET_ACCESS_KEY="<cw-s3-pulumi-state-secret-access-key>"
export PULUMI_CONFIG_PASSPHRASE="$(bao kv get -field=passphrase secret/marin/pulumi)"
export KUBECONFIG=~/.kube/coreweave-iris
pulumi --cwd infra/loom-cw stack select cw-us-east-02a
pulumi --cwd infra/loom-cw preview
pulumi --cwd infra/loom-cw up
```

To deploy a pre-built digest-pinned image without rebuilding locally:

```bash
pulumi --cwd infra/loom-cw config set image ghcr.io/marin-community/loom@sha256:<digest>
```

To re-apply only the deployment manifest against the running pod:

```bash
LOOM_KUBE_CONTEXT=marin-gpu_US-EAST-02A LOOM_NAMESPACE=loom ./infra/loom-cw/reconcile.sh
```

After verifying ingress, TLS, and Open-Athena GitHub sign-in, cut over DNS via
`infra/control-plane` (`marin-control-plane:enableDnsCutover: "true"`). If deploying standalone
without `infra/control-plane`, set `manageDns: true` on this stack instead:

```bash
export CLOUDFLARE_API_TOKEN="<zone-scoped-token>"
pulumi --cwd infra/loom-cw config set manageDns true
pulumi --cwd infra/loom-cw up
```

Pin the `dindImage` config to a verified `@sha256:...` digest from
`docker buildx imagetools inspect docker:27.5.1-dind` before production cutover.

## Tests

```bash
uv run --package marin-iac --group test --extra deploy pytest infra/loom-cw/tests/
```
