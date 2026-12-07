# Migrating to the CoreWeave Control Plane

**TL;DR:** Switch Iris CLI commands from `--cluster=marin` to `--cluster=marin-cw`, log in through Cloudflare Access (`https://iris.oa.dev`), delete static `CW_KEY_ID`/`CW_KEY_SECRET` keys from your shell and job configs, and mint short-lived local CoreWeave S3 credentials with `iris --cluster=marin-cw auth cw-s3-creds`.

## 1. Re-authenticate to Iris (`https://iris.oa.dev`)

Cloudflare Access replaces Google IAP at `https://iris.oa.dev`. Use `--cluster=marin-cw` (`lib/iris/config/marin-cw.yaml`), which targets the CoreWeave hub. The legacy `--cluster=marin` config (`lib/iris/config/marin.yaml`) points to the retired GCP IAP deployment in `hai-gcp-models`.

Install `cloudflared` if it is missing (`brew install cloudflared` on macOS), then authenticate with your `@openathena.ai` account:

```bash
uv run iris --cluster=marin-cw login
```

`iris login` runs `cloudflared access login https://iris.oa.dev`, opens browser SSO, and caches the Access JWT under `~/.cloudflared/`. Verify connectivity:

```bash
uv run iris --cluster=marin-cw cluster status
```

For unattended callers (CI, agents, Loom), skip `iris login` and provide a Cloudflare Access service token in `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` (via environment variables or `/run/rigging/secrets`).

## 2. Remove static `CW_KEY_ID` and `CW_KEY_SECRET`

Delete static `CW_KEY_ID` and `CW_KEY_SECRET` exports from `~/.zshrc`, `~/.bashrc`, `.marin.yaml`, and `-e` or `--secret` job flags.

On every non-sandbox job submitted to `marin-cw`, `iris-hub` strips caller-supplied `CW_KEY_ID` and `CW_KEY_SECRET` and mints temporary 12-hour CoreWeave S3 credentials through OpenBao OIDC and CoreWeave Workload Identity Federation (WIF). Task pods receive:

- `/run/rigging/secrets/CW_KEY_ID` and `/run/rigging/secrets/CW_KEY_SECRET`
- `AWS_SHARED_CREDENTIALS_FILE` for native AWS SDK, boto3, and TensorStore clients
- `AWS_ENDPOINT_URL=http://cwlota.com` and `FSSPEC_S3` for CoreWeave in-cluster LOTA object storage

Submit jobs with zero S3 environment variables or storage secrets:

```bash
uv run iris --cluster=marin-cw job run --target-cluster cw-us-east-02a -- \
  python -c "from rigging.filesystem.storage_path import StoragePath; print(len(StoragePath('s3://marin-us-east-02a/').ls()))"
```

Sandbox jobs (`--container-profile sandbox`) receive no auto-minted storage credentials.

## 3. Local CoreWeave S3 access (`fsutil` and scripts)

Mint short-lived CoreWeave S3 credentials through `iris auth cw-s3-creds` (`lib/iris/src/iris/cli/auth.py`). The command prints standard AWS `credential_process` JSON (`Version`, `AccessKeyId`, `SecretAccessKey`, `Expiration`) to stdout and logs CLI status to stderr. Pass `--duration <seconds>` to set the lifetime (`0` uses the controller broker default of 43200s / 12h).

Export temporary keys into your current shell for `fsutil` or local Python scripts:

```bash
eval "$(
  uv run iris --cluster=marin-cw auth cw-s3-creds --duration 3600 \
    | jq -r '"export CW_KEY_ID=\(.AccessKeyId | @sh)\nexport CW_KEY_SECRET=\(.SecretAccessKey | @sh)"'
)"
uv run fsutil ls s3://marin-us-east-02a/
```

For the `aws` CLI or boto3, configure `credential_process` in `~/.aws/config`:

```ini
[profile coreweave]
credential_process = uv run --project /path/to/marin iris --cluster=marin-cw auth cw-s3-creds --duration 3600
endpoint_url = https://cwobject.com
region = US-EAST-02A
```

Use `https://cwobject.com` from laptops. `http://cwlota.com` resolves only inside CoreWeave clusters.

## 4. What changed and troubleshooting

### Active regions and spoke targeting

`marin-cw` is a federation hub backed by three CoreWeave spokes. GCP TPU clusters in `hai-gcp-models` remain offline until a clean `iris-gcp` leaf is attached.

| Peer (`--target-cluster`) | Region (`--region`) | Hardware | Primary bucket |
| --- | --- | --- | --- |
| `cw-us-east-02a` | `US-EAST-02A` | H100 8x + Genoa CPU | `s3://marin-us-east-02a` |
| `cw-rno2a` | `RNO2A` | H100 8x + Turin CPU | `s3://marin-rno2a` |
| `cw-us-east-08a` | `US-EAST-08A` | GB200 NVL72 + Emerald Rapids CPU | `s3://marin-us-east-02a` |

Pin a spoke with `--target-cluster <peer>` (for example `--target-cluster cw-rno2a`) or constrain placement with `--region <REGION>`.

### `https://finelog.oa.dev` returns `403` from laptops

This `403` is intentional. `finelog.oa.dev` accepts authenticated cluster forwarders and internal services; direct laptop access is blocked. Read task logs and query Finelog through the Iris UI (`https://iris.oa.dev`), the read-only Finelog web UI at `https://iris.oa.dev/proxy/system.log-server/` (same Cloudflare Access login), Grafana, or `uv run iris --cluster=marin-cw job logs <job_id>`.

### Stale IAP or Cloudflare Access tokens

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Unable to find token for provided application` or `cached Cloudflare Access token has expired` | Missing or expired `cloudflared` session | Run `uv run iris --cluster=marin-cw login` (or `cloudflared access login https://iris.oa.dev`) |
| `cloudflared CLI not found on PATH` | `cloudflared` binary is missing | Install `cloudflared` (`brew install cloudflared`) and re-run `iris --cluster=marin-cw login` |
| `IapCredentialsUnavailable` or Google OAuth prompt | Invoked legacy `--cluster=marin` instead of `--cluster=marin-cw` | Pass `--cluster=marin-cw`; remove stale `marin` entries from `~/.config/marin/credentials.json` if old scripts still hit IAP |
| Authenticated as a service token (`iris-ci`, `iris-loom`, or `iris-grafana`) instead of your email | `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` are set in the shell and take precedence over `cloudflared` | `unset CF_ACCESS_CLIENT_ID CF_ACCESS_CLIENT_SECRET` |
| Local `fsutil` or boto3 fails to resolve `cwlota.com` | `AWS_ENDPOINT_URL=http://cwlota.com` carried over into a laptop shell | `unset AWS_ENDPOINT_URL FSSPEC_S3` (or set `AWS_ENDPOINT_URL=https://cwobject.com`) |

For operator cutover procedures, see [CoreWeave Control-Plane Cutover & Containment Runbook](coreweave-cutover.md).
