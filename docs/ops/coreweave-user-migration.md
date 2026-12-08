# Migrating to the CoreWeave Control Plane

**TL;DR:** Log in through Cloudflare Access (`uv run iris --cluster=marin login`), delete static `CW_KEY_ID`/`CW_KEY_SECRET` keys from your shell and job configs, and mint short-lived local CoreWeave S3 credentials with `iris --cluster=marin auth cw-s3-creds`.

## 1. Re-authenticate to Iris (`https://iris.oa.dev`)

Cloudflare Access replaces Google IAP at `https://iris.oa.dev`. `--cluster=marin` (`lib/iris/config/marin.yaml`) now targets the CoreWeave hub directly.

Install `cloudflared` if it is missing (`brew install cloudflared` on macOS), then authenticate with your `@openathena.ai` account:

```bash
uv run iris --cluster=marin login
```

`iris login` runs `cloudflared access login https://iris.oa.dev`, opens browser SSO, and caches the Access JWT under `~/.cloudflared/`. Verify connectivity:

```bash
uv run iris --cluster=marin cluster status
```

For unattended callers (CI, agents, Loom), skip `iris login` and provide a Cloudflare Access service token in `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` (via environment variables or `/run/rigging/secrets`).

## 2. Remove static `CW_KEY_ID` and `CW_KEY_SECRET`

Delete static `CW_KEY_ID` and `CW_KEY_SECRET` exports from `~/.zshrc`, `~/.bashrc`, `.marin.yaml`, and `-e` or `--secret` job flags.

On every non-sandbox job submitted to `marin`, `iris-hub` strips caller-supplied `CW_KEY_ID` and `CW_KEY_SECRET` and provisions short-lived 1-hour CoreWeave S3 credentials through OpenBao OIDC and CoreWeave Workload Identity Federation (WIF). The hub rotates per-role leases every 30 minutes and pushes them to execution spokes over `FederationSync`; spokes stamp fresh credentials at task dispatch/retry and patch active pod Secrets in place. Task pods receive:

- `/run/rigging/secrets/CW_KEY_ID`, `/run/rigging/secrets/CW_KEY_SECRET`, and `/run/rigging/secrets/.aws-credential-process.json` (kept fresh in place by kubelet Secret projection)
- `AWS_SHARED_CREDENTIALS_FILE` configured with `credential_process` reading `.aws-credential-process.json` so long-lived boto3, s3fs/aiobotocore, TensorStore, vLLM, and `outputship` clients refresh automatically before expiry
- `AWS_ENDPOINT_URL=http://cwlota.com` and `FSSPEC_S3` for CoreWeave in-cluster LOTA object storage

Submit jobs with zero S3 environment variables or storage secrets:

```bash
uv run iris --cluster=marin job run --target-cluster cw-us-east-02a -- \
  python -c "from rigging.filesystem.storage_path import StoragePath; print(len(StoragePath('s3://marin-us-east-02a/').ls()))"
```

Sandbox jobs (`--container-profile sandbox`) receive no auto-minted storage credentials.

## 3. Local CoreWeave S3 access (`fsutil` and scripts)

Mint short-lived CoreWeave S3 credentials through `iris auth cw-s3-creds` (`lib/iris/src/iris/cli/auth.py`). The command prints standard AWS `credential_process` JSON (`Version`, `AccessKeyId`, `SecretAccessKey`, `Expiration`) to stdout and logs CLI status to stderr. Pass `--duration <seconds>` to set the lifetime (`0` uses the controller broker default of 3600s / 1h).

Export temporary keys into your current shell for `fsutil` or local Python scripts:

```bash
eval "$(
  uv run iris --cluster=marin auth cw-s3-creds --duration 3600 \
    | jq -r '"export CW_KEY_ID=\(.AccessKeyId | @sh)\nexport CW_KEY_SECRET=\(.SecretAccessKey | @sh)"'
)"
uv run fsutil ls s3://marin-us-east-02a/
```

For `fsutil`, the `aws` CLI, or boto3, configure `credential_process` in `~/.aws/config`:

```ini
[profile coreweave]
credential_process = uv run --project /path/to/marin iris --cluster=marin auth cw-s3-creds --duration 3600
endpoint_url = https://cwobject.com
region = US-EAST-02A
```

Use `https://cwobject.com` from laptops. `http://cwlota.com` resolves only inside CoreWeave clusters.

## 4. What changed and troubleshooting

### Active regions and spoke targeting

`marin` is a federation hub backed by three CoreWeave spokes. GCP TPU clusters in `hai-gcp-models` remain offline until a clean `iris-gcp` leaf is attached.

| Peer (`--target-cluster`) | Region (`--region`) | Hardware | Primary bucket |
| --- | --- | --- | --- |
| `cw-us-east-02a` | `US-EAST-02A` | H100 8x + Genoa CPU | `s3://marin-us-east-02a` |
| `cw-rno2a` | `RNO2A` | H100 8x + Turin CPU | `s3://marin-rno2a` |
| `cw-us-east-08a` | `US-EAST-08A` | GB200 NVL72 + Emerald Rapids CPU | `s3://marin-us-east-02a` |

Pin a spoke with `--target-cluster <peer>` (for example `--target-cluster cw-rno2a`) or constrain placement with `--region <REGION>`.

### `https://finelog.oa.dev` returns `403` from laptops

This `403` is intentional. `finelog.oa.dev` accepts authenticated cluster forwarders and internal services; direct laptop access is blocked. Read task logs and query Finelog through the Iris UI (`https://iris.oa.dev`), the read-only Finelog web UI at `https://iris.oa.dev/proxy/system.log-server/` (same Cloudflare Access login), Grafana, or `uv run iris --cluster=marin job logs <job_id>`.

### Stale IAP or Cloudflare Access tokens

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Unable to find token for provided application` or `cached Cloudflare Access token has expired` | Missing or expired `cloudflared` session | Run `uv run iris --cluster=marin login` (or `cloudflared access login https://iris.oa.dev`) |
| `cloudflared CLI not found on PATH` | `cloudflared` binary is missing | Install `cloudflared` (`brew install cloudflared`) and re-run `iris --cluster=marin login` |
| `IapCredentialsUnavailable` or Google OAuth prompt | Stale checkout or cached IAP credentials from before the cutover | Pull latest `main` (so `lib/iris/config/marin.yaml` uses Cloudflare Access) and remove stale `marin` entries from `~/.config/marin/credentials.json` |
| Authenticated as a service token (`iris-ci`, `iris-loom`, or `iris-grafana`) instead of your email | `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` are set in the shell and take precedence over `cloudflared` | `unset CF_ACCESS_CLIENT_ID CF_ACCESS_CLIENT_SECRET` |
| Local `fsutil` or boto3 fails to resolve `cwlota.com` | `AWS_ENDPOINT_URL=http://cwlota.com` carried over into a laptop shell | `unset AWS_ENDPOINT_URL FSSPEC_S3` (or set `AWS_ENDPOINT_URL=https://cwobject.com`) |

For operator cutover procedures, see [CoreWeave Control-Plane Cutover & Containment Runbook](coreweave-cutover.md).
