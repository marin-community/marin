# Loom on CoreWeave (`marin-loom-cw`)

This stack runs one [Loom](https://github.com/marin-community/loom) for each owner in the `loom`
namespace on `cw-us-east-02a`. An owner signs in to Claude, Codex, and Antigravity (`agy`) with a
personal subscription. The stack holds no credentials. It has no public endpoint, GitHub App, Slack
integration, or Iris access.

## Security model

- **Access.** Every cluster admin can use every Loom and read its logins. Loom trusts loopback
  callers in its VM as the owner, and `kubectl exec` gives that access. Owners need `exec` too, so
  today each owner must be a cluster admin.
- **One VM per owner.** Each pod runs in a Kata VM (`cw-kata-qemu`) with its own kernel and home
  volume. The VM is the boundary: sessions of one owner share its files and logins. Do not put a
  credential in the VM that the owner's agents must not read.
- **No root.** The pod runs as `app` with no capabilities. `bubblewrap` cannot mount its own `/proc`
  there, so commands in an agent's sandbox can see the other processes in the VM. That sandbox limits
  mistakes, and an agent can turn it off.
- **Network.** `infra/control-plane` owns the `NetworkPolicy` of the namespace. Loom pods accept no
  connections, and reach only DNS and public HTTPS. Services with a public name, such as
  `iris.oa.dev`, stay reachable and depend on their own authentication.

## Limits

- Pods run on the CPU nodes outside the control plane. `cw-us-east-02a` has one such node. When it
  is down or full, Loom waits. Production Iris jobs can evict a Loom.
- All sessions of one owner share 16 GiB of memory. Loom's limit for each session does not work in
  Kata.
- The home volume is network storage without a backup, and it holds Loom's SQLite database. Push the
  work that you want to keep.
- Agents cannot use `sudo`.

## Use your Loom

Set `KUBECONFIG=~/.kube/coreweave-iris`. The examples use the owner `rav`.

1. Sign in once. The logins stay on the home volume:

   ```bash
   alias loom-exec='kubectl --context marin-gpu_US-EAST-02A -n loom exec -it loom-rav-0 --'
   loom-exec claude auth login
   loom-exec codex login --device-auth
   loom-exec agy login --no-browser
   loom-exec loom config set server.auto_adopt true
   ```

   The last command lets Loom resume sessions after a pod restart. Loom keeps it on the home volume.
   Claude's sandbox is off by default. If you turn it on, also set `sandbox.enableWeakerNestedSandbox`
   to `true` in `~/.claude/settings.json`.

2. Open Loom at <http://127.0.0.1:7878>. Keep the tunnel open while you work:

   ```bash
   python3 infra/loom-cw/connect.py rav
   ```

Claude shows the end date of its sign-in with `loom-exec claude auth status --text`. Update
Antigravity with `loom-exec agy update`. The Loom image pins the other two.

After a pod restart, Loom resumes the sessions that were running. An agent that needs more than 30
seconds to start leaves its session `orphaned`. Resume it with
`loom-exec loom sessions recover <session>`.

## Deploy

Set up the Pulumi environment with
[CoreWeave operations](../../docs/ops/coreweave-operations.md#2-running-pulumi-against-coreweave-s3),
and run `docker login ghcr.io` with permission to push packages. Run the commands from the repository
root.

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
   allow egress:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n loom get networkpolicy \
     -o custom-columns=NAME:.metadata.name,EGRESS:.spec.egress
   ```

3. For the first deployment only, create the stack, push the image, and set the
   `ghcr.io/marin-community/loom` package to public. The pods have no registry credentials:

   ```bash
   pulumi -C infra/loom-cw stack init cw-us-east-02a --secrets-provider=passphrase
   pulumi -C infra/loom-cw up --stack cw-us-east-02a --target '**loom-image'
   ```

4. Preview and apply. Pulumi builds the image from `loomRevision`:

   ```bash
   uv run --all-packages --extra deploy marin-deploy loom-cw rollout
   ```

To add an owner, add a line to `owners` in
[`Pulumi.cw-us-east-02a.yaml`](Pulumi.cw-us-east-02a.yaml) and deploy. To upgrade Loom, change
`loomRevision`. A change to the image or to the pod restarts every Loom.

To remove an owner:

1. Sign out of the three tools.
2. Unprotect the home volume with `pulumi state unprotect`.
3. Delete the line from `owners` and deploy.
4. Delete the released `PersistentVolume`. Its reclaim policy is `Retain`, so it still holds the
   logins.
