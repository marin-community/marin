# Loom on CoreWeave (`marin-loom-cw`)

This stack runs one private [Loom](https://github.com/marin-community/loom) for each owner in the
`loom` namespace on `cw-us-east-02a`. An owner signs in to Claude, Codex, and Antigravity (`agy`)
with a personal subscription. The stack holds no credentials.

## Security model

- **One VM per owner.** Each pod runs in a Kata VM (`cw-kata-qemu`) with its own kernel and its own
  home volume. Sessions of one owner are not isolated from each other: they share the VM, the
  logins, and the Loom owner authority. Do not put a credential in the VM that the owner's agents
  must not read.
- **No privileges after startup.** [`start.sh`](start.sh) starts as root with `SYS_ADMIN`, unmounts
  the `/proc` masks so that `bubblewrap` works, and then drops root and every capability.
- **Network.** `infra/control-plane` owns the `NetworkPolicy` of the namespace. Loom pods accept no
  connections, and reach only DNS and public HTTPS. Services with a public name, such as
  `iris.oa.dev`, stay reachable and depend on their own authentication.
- **Access.** Loom listens on loopback in the VM and trusts loopback callers as the owner. A person
  who can `exec` into pods in the `loom` namespace can use every Loom there and read its logins.

There is no public endpoint, GitHub App, Slack integration, or Iris access.

## Use your Loom

Set `KUBECONFIG=~/.kube/coreweave-iris`. The examples use the owner `rav`.

1. Sign in once. The logins stay on the home volume:

   ```bash
   alias loom-exec='kubectl --context marin-gpu_US-EAST-02A -n loom exec -it loom-rav-0 -- runuser -u app --'
   loom-exec claude auth login
   loom-exec codex login --device-auth
   loom-exec agy login --no-browser
   ```

2. Open Loom at <http://127.0.0.1:7878>. Keep the tunnel open while you work:

   ```bash
   python3 infra/loom-cw/connect.py rav
   ```

Claude asks for a new sign-in about once a month. After a pod restart, Loom resumes the sessions
that were running.

## Deploy

Set up the Pulumi environment with
[CoreWeave operations](../../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3),
and run `docker login ghcr.io` with permission to push packages.

1. Make sure that the live `NetworkPolicy` is the one in `infra/control-plane`. Its egress must list
   only `kube-system` port 53 and public port 443:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n loom get networkpolicy loom-allow-ingress-egress -o yaml
   ```

2. Preview and apply. Pulumi builds the image from `loomRevision` and pushes it:

   ```bash
   uv run --all-packages --extra deploy marin-deploy loom-cw rollout
   ```

3. After the first push, set the `ghcr.io/marin-community/loom` package to public. The pods have no
   registry credentials.

To add an owner, add a line to `owners` in
[`Pulumi.cw-us-east-02a.yaml`](Pulumi.cw-us-east-02a.yaml) and deploy. To upgrade Loom, change
`loomRevision`. A change to the image or to `start.sh` restarts every Loom.

The home volumes are protected in Pulumi. To remove an owner, sign out of the three tools, unprotect
the volume with `pulumi state unprotect`, and then delete the line and deploy.
