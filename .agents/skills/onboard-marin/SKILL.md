---
name: onboard-marin
description: Verify or complete a new internal Marin developer's local setup and access to GitHub, Iris (Cloudflare Access), Weights & Biases, Hugging Face, and CoreWeave storage/Pulumi. Use when a team member asks to onboard, validate onboarding, or diagnose missing development access.
---

# Onboard a Marin developer

Establish which parts of the developer environment are ready, fix local setup
when safe, and identify each missing external grant. Keep secrets out of
command output and the final report.

## Sources

Use these as the current sources of truth:

- Local installation: `docs/tutorials/installation.md`.
- Development workflow: `docs/dev-guide/contributing.md`.
- Internal onboarding: `docs/dev-guide/guidelines-internal.md`.
- Iris authentication and access checks: `lib/iris/OPS.md`, `docs/ops/coreweave-user-migration.md`, and the `use-iris` skill.
- Job secrets (OpenBao `--secret-ref` and Rigging): `lib/iris/docs/secrets.md#openbao-secret-references`.
- CoreWeave credentials and routing: `docs/tutorials/cloud-gpu.md`.
- CoreWeave Pulumi operator setup: `docs/ops/coreweave-operations.md` and `infra/pulumi/README.md`.

Do not copy procedures from `infra/README.md`; it is an infrastructure index.

## Verify

Start with read-only checks. Report each area as ready, missing access, missing
local setup, or not checked.

1. Confirm the command is running from a Marin checkout and inspect the working
   tree without changing user work.
2. Check the required local tools and Python version (`uv`, `gh`, `cloudflared`).
   Check dependency and pre-commit setup against the installation and
   contributing guides. Install or repair local dependencies when the user's
   onboarding request authorizes it.
3. Check GitHub authentication and repository push permission without pushing a
   branch.
4. Check Iris authentication (`uv run iris --cluster=marin cluster status`).
   Use `uv run iris --cluster=marin login` (Cloudflare Access via `cloudflared`)
   only for an interactive human session so the browser flow runs with the user.
5. Check short-lived CoreWeave S3 access through the Marin hub
   (`uv run iris --cluster=marin auth cw-s3-creds --duration 300 >/dev/null`)
   when the user needs to inspect GPU job outputs. Do not print the returned
   credentials, and do not treat storage credentials as proof of GPU scheduling
   access; Iris controls compute access separately via `auth.allowed_submitters`.
6. Set up or verify job credentials for Hugging Face (`HF_TOKEN`) and W&B (`WANDB_API_KEY`).
   For CoreWeave Iris jobs, prefer personal OpenBao secrets under
   `secret/tasks/users/<your-email>/*` referenced at submission time via
   `--secret-ref` (see `lib/iris/docs/secrets.md#openbao-secret-references`).
   One-time login requires `bao` (`brew install openbao`) in an interactive human
   session; `put` and `list` talk directly to OpenBao over HTTPS, and subsequent
   job submissions do not need `bao` or `BAO_TOKEN`:

   ```bash
   uv run iris --cluster=marin secret login
   uv run iris --cluster=marin secret put hf HF_TOKEN         # prompts (hidden) for the HF_TOKEN value
   uv run iris --cluster=marin secret put wandb WANDB_API_KEY # prompts (hidden) for the WANDB_API_KEY value
   # Or non-interactively (inline KEY=VALUE is rejected): --from-file KEY=/path or --stdin KEY
   uv run iris --cluster=marin secret list --keys
   ```

   For local runs, non-Kubernetes backends, or standalone workstation launchers
   that read local Rigging secrets, check what the current shell exposes via
   plain `uv run` (substitute `WANDB_API_KEY` for W&B; Rigging reads the named
   file first and falls back to the environment variable):

   ```bash
   uv run python -c 'from rigging.secrets import require_secret; require_secret("HF_TOKEN")'
   ```

   If a required key is missing, point the developer to the [credential setup](../../../docs/tutorials/installation.md#credentials-for-iris-jobs).
   Report presence only. When useful, perform a read-only identity check with the
   service's CLI and confirm access to the `marin-community` W&B entity. Do not
   persist a token outside the user's chosen credential store.
7. When the user will operate CoreWeave Pulumi stacks:
   - Check that `kubectl`, `helm`, `bao`, and `pulumi` CLIs plus repository
     deploy dependencies (`uv sync --all-packages --extra deploy`) are present.
   - Verify `~/.kube/coreweave-iris` defines the contexts for the target clusters
     listed in [operator prerequisites](../../../docs/ops/coreweave-operations.md#1-operator-prerequisites).
   - Verify OpenBao operator access and CoreWeave S3 Pulumi state access with a
     read-only export (`pulumi -C infra/pulumi stack export --stack cw-us-east-02a >/dev/null`)
     without printing state or secret contents.
   Do not run `pulumi up` as an onboarding check.

Distinguish local configuration failures from permissions that a maintainer
must grant. Iris hub access, CoreWeave peer admission (`allowed_submitters`),
GitHub access, Weights & Biases, Hugging Face, and CoreWeave Pulumi/OpenBao
operator access are independent.

## Smoke tests

Run local import or CPU checks when they are cheap and do not download a large
dataset. A remote Iris job changes shared state: submit one only when the user
explicitly authorizes the smoke job. Keep it CPU-only, small, and bounded. Never
request a GPU during onboarding.

Do not start, stop, restart, deploy, or otherwise mutate a shared cluster.

## Report

Give the user a compact checklist of verified capabilities and remaining
actions. Include the failing command category and error summary without secret
values. Distinguish grants the user can request from local fixes.
