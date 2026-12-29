# Loom on CoreWeave (`marin-loom-cw`)

This stack runs one [Loom](https://github.com/marin-community/loom) for each owner in the `loom`
namespace on `cw-us-east-02a`. An owner opens it in a browser, for example at
<https://loom-rav.oa.dev>, and signs in to Claude, Codex, and Antigravity (`agy`) there with a
personal subscription. Owners need no Kubernetes access. The stack holds no login or access token.
It has no GitHub App or Slack integration.

## Security model

- **Web access.** Each Loom has its own Cloudflare Access application, which admits only the owner's
  email address. In the pod, a proxy ([`access_proxy.py`](access_proxy.py)) checks the token that
  Cloudflare signs for that application, and rejects writes from other websites. Loom listens on
  loopback and trusts each request from the proxy as the owner.
- **One VM per owner.** Each pod runs in a Kata VM (`cw-kata-qemu`) with its own kernel and home
  volume. The VM is the boundary: sessions of one owner share its files and logins. Do not put a
  credential in the VM that the owner's agents must not read.
- **No root.** The pod runs as `app` with no capabilities. `bubblewrap` cannot mount its own `/proc`
  there, so commands in an agent's sandbox can see the other processes in the VM. That sandbox limits
  mistakes, and an agent can turn it off.
- **Network.** `infra/control-plane` owns the `NetworkPolicy` of the namespace. Loom pods accept
  connections only from Traefik, to the proxy. They reach only DNS and public HTTPS. Services with a
  public name, such as `iris.oa.dev`, stay reachable and depend on their own authentication.
- **Iris.** Agents use Iris only after the owner signs in. They then have the owner's Iris role, which is
  `admin` for `openathena.ai` accounts, and their jobs run outside the VM.
- **Cluster admins** can use every Loom and read its logins through `kubectl exec`.

## Limits

- Pods run on the CPU nodes outside the control plane, which are few. When they are down or full,
  Loom waits. Production Iris jobs can evict a Loom.
- All sessions of one owner share 16 GiB of memory. Loom's limit for each session does not work in
  Kata.
- Only `/home/app` survives a pod restart. It is
  [CoreWeave Distributed File Storage](https://docs.coreweave.com/products/storage/distributed-file-storage/about),
  which encrypts data at rest but not between the node and the storage. It also holds Loom's SQLite
  database. Push the work that you want to keep.
- `/home/app/.snapshot/` holds a snapshot for every 6 hours of the last 72 hours. Snapshots are on the
  same storage, so they are not a backup. They also keep deleted logins for that time.
- Agents cannot use `sudo`.

## Use your Loom

1. Open `https://loom-<owner>.oa.dev` and sign in to Cloudflare Access with the owner's email address.
2. For the first use, open **Shell** and sign in to the agents. The logins stay on the home volume:

   ```bash
   claude auth login
   codex login --device-auth
   agy login --no-browser
   ```

   Claude's sandbox is off by default. If you turn it on, also set `sandbox.enableWeakerNestedSandbox`
   to `true` in `~/.claude/settings.json`.

Loom does not start a session on a GitHub repository, even a public one, before you give it a GitHub
credential. Add a fine-grained personal token for the repositories that you use under **Settings →
Account**, with an expiry date. Your agents can read it. This stack has no GitHub App, so select a
local checkout, for example `/home/app/marin`, and not a repository name.

To let the agents use Iris, sign in from **Shell** and open the link that the command prints. The
sign-in ends after 24 hours, and jobs continue to run:

```bash
cloudflared access login https://iris.oa.dev
```

Agents run Iris from a Marin checkout with `uv run iris --cluster=marin`. Codex's sandbox blocks the
Iris CLI, so give a Codex session that uses Iris full access.

After a pod restart, open each session and select **Adopt** to resume it. Keep the
`server.auto_adopt` setting off: Loom then resumes sessions before it answers requests, but Claude's
start hook waits for an answer from Loom. Each Claude session delays the start by 30 seconds and does
not resume.

Claude shows the end date of its sign-in with `claude auth status --text`. Update Antigravity with
`agy update`. The Loom image pins the other two.

## Deploy

Set up the Pulumi environment with
[CoreWeave operations](../../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3),
and run `docker login ghcr.io` with permission to push packages. Set `CLOUDFLARE_API_TOKEN` to a token
that can edit the DNS records and Access applications of `oa.dev`. Run the commands from the
repository root.

1. Compare the live network policies with the ones in `infra/control-plane`. The diff must be empty:

   ```bash
   PYTHONPATH=infra/control-plane uv run --all-packages --extra deploy python -c '
   import json, substrate
   items = substrate.build_control_plane_network_policies()["loom"]
   print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
   ' > /tmp/loom-policies.json
   kubectl --context marin-gpu_US-EAST-02A diff -f /tmp/loom-policies.json
   ```

   If it is not empty, deploy `infra/control-plane` first, or run `kubectl apply` with the same file.

2. List all policies in the namespace. Kubernetes joins them, so only `loom-allow-ingress-egress` can
   allow traffic to or from Loom:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n loom get networkpolicy \
     -o custom-columns=NAME:.metadata.name,EGRESS:.spec.egress
   ```

3. For the first deployment only, create the stack, add the email address of each owner, and push the
   image. Then set the `ghcr.io/marin-community/loom` package to public, because the pods have no
   registry credentials. Pulumi encrypts the addresses. Commit the changed stack file:

   ```bash
   pulumi -C infra/loom-cw stack init cw-us-east-02a --secrets-provider=passphrase
   pulumi -C infra/loom-cw config set --stack cw-us-east-02a --secret email-rav
   pulumi -C infra/loom-cw up --stack cw-us-east-02a --target '**loom-image'
   ```

4. Preview and apply. Pulumi builds the image from `loomRevision`:

   ```bash
   uv run --all-packages --extra deploy marin-deploy loom-cw rollout
   ```

To add an owner, add a line to `owners` in
[`Pulumi.cw-us-east-02a.yaml`](Pulumi.cw-us-east-02a.yaml), set the `email-<owner>` secret, and deploy. To upgrade Loom, change
`loomRevision`. A change to the image or to the pod restarts every Loom.

To remove an owner:

1. Sign out of the three tools.
2. Unprotect the home volume with `pulumi state unprotect`.
3. Delete the line from `owners` and the `email-<owner>` secret, and deploy.
4. Delete the released `PersistentVolume`. Its reclaim policy is `Retain`, so it still holds the
   logins.
