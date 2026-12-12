# Marin deploy

`marin-deploy` is the operator entry point for CoreWeave service rollouts and
Finelog rollbacks. Export the CoreWeave S3 Pulumi backend environment,
`PULUMI_CONFIG_PASSPHRASE`, `KUBECONFIG=~/.kube/coreweave-iris` (and
`CLOUDFLARE_API_TOKEN` when touching Cloudflare) per
[CoreWeave operations](../../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3)
before running any rollout.

## Control-plane and CoreWeave services

```bash
uv run --all-packages --extra deploy marin-deploy control-plane rollout
uv run --all-packages --extra deploy marin-deploy loom-cw rollout
uv run --all-packages --extra deploy marin-deploy openbao-config rollout
```

Run these commands from the repository root with the Pulumi CLI installed. Each
command previews and applies the `cw-us-east-02a` stack from its project under
`infra/`. Pass `--yes` to skip Pulumi confirmation, or repeat
`--config KEY=VALUE` for a one-off update-time override (applied through a
temporary copy of the stack config).

## Finelog rollouts

Roll the hub (`marin-cw`) before regional senders (`cw-us-east-02a`,
`cw-rno2a`, `cw-us-east-08a`):

```bash
uv run --all-packages --extra deploy marin-deploy finelog rollout <cluster>
uv run --all-packages --extra deploy marin-deploy finelog rollback <cluster>
```

A rollout captures the active Deployment revision, runs `pulumi up` in
`infra/finelog`, verifies ingest health, and restores the captured ReplicaSet
on failure. A rollback selects the next older retained Kubernetes revision by
default; use `--to-revision N` to select an exact revision.

## Other Pulumi projects

Run Pulumi directly (always preview first) for cluster substrate, buckets, and
SaaS projects:

- `infra/pulumi` — CoreWeave CKS cluster prerequisites (RBAC, NodePools, Kueue, Traefik)
- `infra/buckets` — shared CoreWeave S3, R2, and Hugging Face buckets
- `infra/pulumi/github` — GitHub repository policy and Actions secret inventory

Iris controllers follow
[CoreWeave operations](../../docs/ops/coreweave-operations.md). Grafana is
turned down (its CoreWeave manifest stays at `infra/grafana/k8s/cw-us-east-02a.yaml`).
The inactive GCP Pulumi projects (`infra/ducky`, `infra/grafana`, `infra/loom`,
`infra/marina`, `infra/xprof`, `infra/cloudsql`, `infra/shellsim`) keep their
state backend disabled (`file:///dev/null/marin-iac-disabled`).
