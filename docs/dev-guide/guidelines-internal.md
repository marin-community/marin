# Internal onboarding

This page is for Marin team members who need access to the shared CoreWeave
infrastructure. External contributors should start with
[Installation](../tutorials/installation.md) and
[Contributing to Marin](contributing.md).

## Ask a coding agent to verify your setup

Marin's commands and infrastructure change often. Use a coding agent from the
repository checkout for setup and infrastructure tasks. The repository's
`AGENTS.md`, skills, and operational guides give the agent the current
procedures and safety constraints.

Ask the agent:

> Onboard me as an internal Marin developer. Verify my local checkout,
> development dependencies, GitHub access, Iris access and any CoreWeave
> storage access my work requires. Fix local setup problems when safe.
> Do not print secrets, change shared infrastructure, or request accelerator
> capacity. Ask before submitting a remote smoke job. Report what is ready
> and which access is missing.

The agent should use the repository's `onboard-marin` skill. Keep the agent in
the Marin checkout so it can read current project instructions.

## Access you will need

Ask a Marin infrastructure maintainer for the access your work requires:

- Write access to `marin-community/marin` on GitHub.
- Access to the Marin Iris hub (`https://iris.oa.dev`) through Cloudflare Access (`openathena.ai` SSO).
- Access to the `marin-community` Weights & Biases entity.
- Access to temporary CoreWeave S3 credentials via `iris --cluster=marin auth cw-s3-creds`
  if you inspect GPU job outputs. Iris authorizes and schedules the GPU job separately.

Create a Hugging Face account and accept the licenses for any gated models or
datasets you need. Follow [Credentials for Iris jobs](../tutorials/installation.md#credentials-for-iris-jobs)
to set up the named W&B and Hugging Face files and keep workstation logins separate.

Iris, CoreWeave storage, GitHub and external services each require separate
access. Request GCP permissions only for work on GCP resources. Ask
your manager or a Marin infrastructure maintainer to route the request.

For CoreWeave jobs, hub login and federation admission are separate checks.
The submitting identity must also match `auth.allowed_submitters` in each
target peer's `lib/iris/config/<cluster>.yaml`. A maintainer must roll out that
peer's controller after changing the allowlist; a successful hub login or
`cluster status` does not verify permission to submit jobs to the peer.

### Pulumi operators

Running `pulumi up` for active CoreWeave infrastructure stacks (`infra/control-plane`,
`infra/openbao-config`, `infra/pulumi`, `infra/finelog`, `infra/loom-cw`,
`infra/buckets`, `infra/pulumi/github`) requires elevated access outside
ordinary developer onboarding:

- CoreWeave kubeconfig (`~/.kube/coreweave-iris`) with contexts for the target CKS clusters.
- CoreWeave S3 access to the `s3://marin-iac-state` Pulumi state bucket.
- OpenBao `operator-admin` access (listed in `operatorEmails` in
  `infra/openbao-config/Pulumi.cw-us-east-02a.yaml`) to read `secret/marin/pulumi`.
- Cloudflare API token for stacks that manage DNS or Zero Trust Access.

See [CoreWeave operations](../ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3)
for exact operator setup. The onboarding agent should verify local Pulumi
tooling and read access only; it must not run `pulumi up` as an access check.

## What humans should read

Ask the onboarding agent to execute the installation and access checks. Read
the product and workflow docs that explain the work you will do:

1. The [project README](https://github.com/marin-community/marin) explains
   Marin's purpose and current work.
2. [First Experiment](../tutorials/first-experiment.md) introduces Marin's
   experiment model through a small run. Ask the agent to run it when you are
   ready to download the tutorial data and create local artifacts.
3. [Experiments](../explanations/experiments.md),
   [Lazy artifacts](../explanations/lazy-artifacts.md), and
   [The language modeling pipeline](../explanations/lm-pipeline.md) explain how
   experiment graphs, artifacts, and the standard pipeline fit together.
4. [Contributing to Marin](contributing.md) defines the development, test, and
   pull-request workflow.

The operational references are primarily for coding agents and infrastructure
work. [Iris operations](https://github.com/marin-community/marin/blob/main/lib/iris/OPS.md)
covers jobs and shared compute. [Marin infrastructure](https://github.com/marin-community/marin/blob/main/infra/README.md)
routes infrastructure changes to the relevant subsystem guide. Neither is
required reading before ordinary experiment development.

Do not start, stop, or restart a shared cluster as part of onboarding.
