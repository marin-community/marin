# Image Push Architecture

## Overview

Iris images are pushed directly to **GHCR** (`ghcr.io/marin-community/`) as the
single source of truth. CoreWeave clusters pull directly from `ghcr.io`.

```text
Developer / CI → docker buildx build --push → ghcr.io/marin-community/iris-{controller,task}:<tag>
                                                        │
                                                        ▼
                                            CoreWeave CKS clusters
```

Publish multi-architecture indexes (`linux/amd64` and `linux/arm64`) for mixed
CoreWeave fleets (x86_64 H100/CPU nodes and ARM64 GB200 nodes). Pin deployed
images by index digest (`@sha256:...`) so nodes cannot drift on mutable tags.

## Authentication

To push images to GHCR, log in with a **classic** personal access token (PAT) that has the
`write:packages` scope:

```bash
docker login ghcr.io -u USERNAME --password-stdin < /path/to/registry-token
```

Keep this workstation registry token outside `RIGGING_SECRETS_DIR`. Iris rejects classic
tokens in job submissions.

In CI (GitHub Actions), use the automatic `GITHUB_TOKEN` secret with `packages: write`
permission — see `.github/workflows/ops-docker-images.yaml`.

## Secret scanning

GHCR images are public. Iris image builds (`iris build`, `iris cluster start`,
`iris cluster controller restart`, and `iris cluster worker-restart`) export a
clean `HEAD` checkout via `git archive` into a temporary directory rather than
sending the developer's live working tree as the Docker build context, so
untracked files in the working tree cannot enter the image. When protobuf
regeneration runs (`iris build`), it executes inside that temporary checkout
without modifying the working tree. Publishing (`--push` and cluster deploy
commands) rejects uncommitted tracked changes and cannot be combined with
`--context`.

In addition, `lib/iris/Dockerfile.dockerignore` admits only the paths the
Dockerfile copies, and drops hidden files and credential-shaped files such as
`*.pem` and `*credentials*.json` within them.

The Iris and Finelog publishing paths run Trivy's secret scanner
(`rigging.image_scan`) and stop before pushing when it reports a finding:

- `iris build --push`, cluster start and restart, and `finelog build-image` scan
  the build context Docker would send.
- `iris build push` scans every layer and the configuration of the local image
  before pushing it.
- `ops-docker-images.yaml` builds each Iris image to a local OCI layout and scans
  every layer and the configuration before pushing.

Image scans extract each layer and scan it as a directory, because Trivy's image
mode skips layers it attributes to a base image. Trivy's built-in exemptions for
test paths, `examples/`, and Markdown are disabled. Installed Python packages
under `site-packages/` and `dist-packages/` are exempt, since they come from
public package indexes.

When the scan reports a file, remove it from the checkout or exclude it in the
Dockerfile's ignore file. Committed test fixtures that look like secrets belong
in `CONTEXT_SCAN_ALLOWED_PATHS` in `lib/iris/src/iris/cli/build.py` or
`lib/finelog/src/finelog/deploy/build.py`.

## Image architecture mismatch

An image built for the wrong CPU architecture fails at exec. The pod log shows
`exec /usr/local/bin/python: exec format error` and the container exits 255 in under a
second. The `ArchMismatchImageExecuted` alert reports an `evidence` column on
`/k8s/arch_mismatch`: `message` means the kubelet captured that text and the mismatch is
confirmed, `signature` means only the exit-255-in-under-a-second pattern matched and the
kubelet recorded no message, which an unrelated instant failure also produces. Confirm a
`signature` row before acting.

Only containers set to `terminationMessagePolicy: FallbackToLogsOnError` yield `message`
evidence — Iris sets it on `task` and `stage-workdir`. Everything else reports `signature`.

Confirm the tag really lost the architecture. A multi-arch tag is an index listing every
platform:

```bash
TOK=$(curl -s "https://ghcr.io/token?scope=repository%3Amarin-community%2Firis-task%3Apull&service=ghcr.io" \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['token'])")
curl -s -H "Authorization: Bearer $TOK" \
  -H "Accept: application/vnd.oci.image.index.v1+json" \
  https://ghcr.io/v2/marin-community/iris-task/manifests/latest \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print([m.get('platform') for m in d.get('manifests',[])] or 'SINGLE-ARCH')"
```

A `platform: unknown` entry holds buildx provenance. If `linux/arm64`
is missing, the tag itself is broken — rebuild and push a two-platform index before
touching any node. Evicting first only re-pulls the same broken image.

Then check what the node actually cached, since `imagePullPolicy: IfNotPresent` means a
node never refreshes a tag it already holds:

```bash
kubectl --context <ctx> -n iris debug node/<node> --image=busybox --profile=sysadmin \
  --attach=false -- chroot /host crictl inspecti ghcr.io/marin-community/iris-task:latest
```

Once the registry is confirmed good, drop the stale copy so the node re-pulls:

```bash
kubectl --context <ctx> -n iris debug node/<node> --image=busybox --profile=sysadmin \
  --attach=false -- chroot /host crictl rmi ghcr.io/marin-community/iris-task:latest
```

Keep working cached images until the registry has a valid multi-platform index. Pin an index digest to prevent tag drift.
