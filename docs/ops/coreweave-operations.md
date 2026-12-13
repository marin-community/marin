# CoreWeave Control-Plane Operations

Operator runbook for deploying and maintaining the CoreWeave control plane on `cw-us-east-02a` (`openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`, `loom.oa.dev`) and the CoreWeave Iris/Finelog spokes (`cw-us-east-02a`, `cw-rno2a`, `cw-us-east-08a`, `cw-us-west-04a`).

For end-user CLI login and job submission, see [CoreWeave User Migration](coreweave-user-migration.md). For cluster-level node, Kueue, and networking details, see `lib/iris/docs/coreweave.md` and `infra/pulumi.md`.

## 1. Operator Prerequisites

Operators need:

1. **CoreWeave kubeconfig** at `~/.kube/coreweave-iris` with contexts:
   - `marin-gpu_US-EAST-02A` (`cw-us-east-02a` — hosts control plane + spoke)
   - `marin-rn02a_RNO2A` (`cw-rno2a` spoke)
   - `marin-us-east-08a_US-EAST-08A` (`cw-us-east-08a` spoke)
   - `marin_US-WEST-04A` (`cw-us-west-04a` CI spoke, namespace `iris-ci`)
2. **Cloudflare Access CLI** (`brew install cloudflared`) for `iris.oa.dev`, and an `@openathena.ai` account listed in `operatorEmails` in `infra/openbao-config/Pulumi.cw-us-east-02a.yaml` for OpenBao operator administration.
3. **OpenBao CLI** (`brew install openbao`) and **Pulumi CLI** (`brew install pulumi`).

Authenticate to Iris and OpenBao (OpenBao UI and admin APIs are blocked on `https://openbao.oa.dev`; operators connect over a `kubectl port-forward` to `svc/openbao-active`):

```bash
cloudflared access login https://iris.oa.dev

# Port-forward OpenBao locally for admin CLI / UI / Pulumi openbao-config
kubectl --context marin-gpu_US-EAST-02A -n openbao port-forward svc/openbao-active 8200:8200 &
export BAO_ADDR="http://127.0.0.1:8200"
export VAULT_ADDR="${BAO_ADDR}"
bao login -method=oidc -role=operator
```

## 2. Running Pulumi Against CoreWeave S3

Active Pulumi projects (`infra/control-plane`, `infra/loom-cw`, `infra/finelog`, `infra/pulumi`, `infra/pulumi/github`, `infra/buckets`) store state in CoreWeave S3 (`s3://marin-iac-state?endpoint=https://cwobject.com&region=us-east-02a&awssdk=v2`) using virtual-hosted addressing and passphrase encryption. The shared passphrase lives in OpenBao at `secret/marin/pulumi`.

Export operator credentials into your shell before running `pulumi preview` or `pulumi up`:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
export AWS_REGION="us-east-02a"
export AWS_ENDPOINT_URL_S3="https://cwobject.com"

# Mint short-lived CoreWeave S3 credentials through Iris
CREDS="$(uv run iris --cluster=marin auth cw-s3-creds --duration 3600)"
export AWS_ACCESS_KEY_ID="$(python3 -c 'import sys,json; print(json.load(sys.stdin)["AccessKeyId"])' <<< "$CREDS")"
export AWS_SECRET_ACCESS_KEY="$(python3 -c 'import sys,json; print(json.load(sys.stdin)["SecretAccessKey"])' <<< "$CREDS")"

# Fetch the Pulumi passphrase from OpenBao (requires `operator-admin`)
export PULUMI_CONFIG_PASSPHRASE="$(
  kubectl --context marin-gpu_US-EAST-02A -n openbao exec openbao-0 -- \
    env BAO_ADDR=http://127.0.0.1:8200 BAO_TOKEN="$(cat ~/.vault-token)" \
    bao kv get -field=passphrase secret/marin/pulumi
)"

# Required only for stacks that touch Cloudflare DNS or Zero Trust Access
export CLOUDFLARE_API_TOKEN="<cloudflare-api-token>"
```

Preview and apply a stack (always preview first):

```bash
uv sync --all-packages --extra deploy
pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff
pulumi -C infra/control-plane up --stack cw-us-east-02a
```

To initialize a fresh stack on CoreWeave S3:

```bash
pulumi -C <project-dir> stack init <stack-name> --secrets-provider=passphrase
```

## 3. Rolling Out `iris-controller` and `iris-node-agent`

Task pods launch their `log-shipper` sidecar from `controller.image`, so roll
every spoke that runs a controller, then the hub.

### Spokes

Each spoke config names the Secrets that VSO syncs from OpenBao under
`controller.coreweave.synced_secrets`. The deploy mounts them and reads them
from the cluster, so the operator needs Kubernetes access but no Secret Manager
access. Follow the [controller rollout procedure](https://github.com/marin-community/marin/blob/main/.agents/skills/use-iris/references/controller-rollout.md)
one spoke at a time. To deploy images that CI already built and pushed for both
`linux/amd64` and `linux/arm64`:

```bash
uv run --package marin-iris --extra controller iris \
  --cluster=cw-rno2a cluster controller restart --prebuilt-tag <tag>
```

`--prebuilt-tag` digest-pins `iris-controller` and `iris-task` and writes the
pins into `cm/iris-cluster-config`. Without it, the restart builds and pushes
both images from the working tree.

### Hub

`infra/control-plane` defines the hub (`deploy/iris-hub-controller` and
`cm/iris-hub-config` in namespace `iris-hub` on `marin-gpu_US-EAST-02A`). Never
run `iris --cluster=marin cluster start`, `stop`, `restart`, or
`controller restart`: they target objects the hub does not use and can delete
its Service. Update the hub image with the multi-arch digest from the spoke
rollout:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
IMG="ghcr.io/marin-community/iris-controller@sha256:<digest>"

IMG="$IMG" uv run python - <<'PY'
import json, os, subprocess
from iris.cluster.config import load_config

config = load_config("lib/iris/config/marin.yaml")
config.controller.image = os.environ["IMG"]
patch = {"data": {"config.json": config.model_dump_json(exclude_none=True)}}
subprocess.run(
    ["kubectl", "--context", "marin-gpu_US-EAST-02A", "-n", "iris-hub",
     "patch", "cm", "iris-hub-config", "--type=merge", "-p", json.dumps(patch)],
    check=True,
)
PY

kubectl --context marin-gpu_US-EAST-02A -n iris-hub \
  set image deploy/iris-hub-controller iris-controller="$IMG"
kubectl --context marin-gpu_US-EAST-02A -n iris-hub \
  rollout status deploy/iris-hub-controller --timeout=180s
```

### Post-rollout smoke check

Run an unpinned CPU smoke job with no local S3 credentials and verify logs stream back through `iris.oa.dev`:

```bash
unset CW_KEY_ID CW_KEY_SECRET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_ENDPOINT_URL AWS_ENDPOINT_URL_S3
uv run iris --cluster=marin job run --cpu 1 --memory 2GB -- \
  python3 -c 'import os; print("ROLLOUT_OK", os.environ.get("IRIS_TASK_ID"))'
```

## 4. Finelog Hub Operations (and Turned-Down Grafana)

- **Finelog hub** runs on `marin-gpu_US-EAST-02A` in namespace `finelog-hub` (`deploy/finelog-marin-hub`, config `lib/finelog/config/marin-cw.yaml`).
- **Finelog spokes** run in namespace `iris` on each spoke (`finelog-cw-use02a`, `finelog-cw-rno2a`, `finelog-cw-use08a`) and forward to `https://finelog.oa.dev` using Ed25519 JWTs.
- **Grafana** is turned down; its CoreWeave Kubernetes manifest (`infra/grafana/k8s/cw-us-east-02a.yaml`, OpenBao VSO secrets, Cloudflare Access) is retained for future bring-up.

Check Finelog hub health:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
kubectl --context marin-gpu_US-EAST-02A -n finelog-hub get pods
```

## 5. OpenBao HA Operations (`namespace: openbao`)

OpenBao runs as a 3-node Raft cluster (`openbao-0`, `openbao-1`, `openbao-2`) pinned to the `cw-use02a-control-plane` Genoa node pool, with Vault Secrets Operator syncing `secret/*` into K8s Secrets. Unseal is Shamir 3-of-5, so each pod start needs 3 share holders.

Each pod keeps its Raft data on a `local` PersistentVolume in `/mnt/local/openbao-raft`, the node's NVMe, not on `shared-vast`. One VAST NFS fault can stop two pods at the same time, and then Raft loses quorum ([#13269](https://github.com/marin-community/marin/issues/13269)). The PVC `data-openbao-<N>` (StorageClass `openbao-raft-local`) binds to the volume of one node, and the pod always runs on that node. The data stays when the pod is deleted. When the node is lost, the replica on it is lost too, and [Replacing a lost replica](#replacing-a-lost-replica) makes a new one. The `openbao-raft-snapshot` CronJob protects against the loss of all three replicas.

Check cluster health and seal status:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
for pod in openbao-0 openbao-1 openbao-2; do
  echo "=== $pod ==="
  kubectl --context marin-gpu_US-EAST-02A -n openbao exec "$pod" -- \
    env BAO_ADDR=http://127.0.0.1:8200 bao status
done
```

Check Raft membership and replication with an operator token (port-forward from [Section 1](#1-operator-prerequisites)). Each voter must show `Healthy: true` and a `Last Index` near the leader's:

```bash
bao operator raft list-peers
bao operator raft autopilot state
```

### Unsealing after a pod restart

A restarted or recreated pod keeps its Raft data, and it starts sealed. Three share holders unseal it. Each of them runs:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-<N> -- \
  env BAO_ADDR=http://127.0.0.1:8200 bao operator unseal
```

The pod then catches up from the leader. The StatefulSet uses `podManagementPolicy: OrderedReady`, and a sealed pod is not Ready. Thus, when two or more pods are missing, the StatefulSet makes `openbao-<N>` only after each pod with a lower number is unsealed. Unseal the pods in number order.

To restart pods (for example, after a `helm upgrade`, because `updateStrategy: OnDelete` keeps the running pods), delete one pod at a time, unseal it, and wait for `Failure Tolerance: 1` in `bao operator raft autopilot state` before you delete the next pod. A PodDisruptionBudget does not stop `kubectl delete pod`.

If a pod stays `Pending` with a `volume node affinity conflict` event, the node of its volume is gone. Use [Replacing a lost replica](#replacing-a-lost-replica).

### Preparing a node-local Raft volume

A `local` volume needs its directory before a pod can mount it. A prepare Job makes `/mnt/local/openbao-raft` on the node, owned by the `openbao` user (uid 100), and fails if the directory is not empty. Kubernetes binds a PVC to a volume without regard to the Job. Thus, apply the volume of a node only after its Job completes.

For each control-plane node that gets Raft data:

1. Find the node names:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A get nodes -l marin.oa.dev/control-plane=true
   ```

2. Make sure that no PersistentVolume names the node. This command must show `NotFound`:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A get pv openbao-raft-<node>
   ```

3. Run the prepare Job and wait until it completes:

   ```bash
   uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py raft-prepare --node <node> \
     | kubectl --context marin-gpu_US-EAST-02A apply -f -
   kubectl --context marin-gpu_US-EAST-02A -n openbao wait --for=condition=complete --timeout=5m \
     job/openbao-raft-prepare-<node> \
     && kubectl --context marin-gpu_US-EAST-02A -n openbao delete job openbao-raft-prepare-<node>
   ```

   The Job is deleted only when it completes. If it fails, do not apply the volume. Read its log, then delete the failed Job:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao logs job/openbao-raft-prepare-<node>
   kubectl --context marin-gpu_US-EAST-02A -n openbao delete job openbao-raft-prepare-<node>
   ```

   A failure with `is not empty` means that the directory has Raft data of an earlier peer. If you do not need that data, do step 3 again with `raft-prepare --node <node> --existing-data erase`. Step 2 makes sure that no pod mounts the directory while the Job erases it.

4. Apply the volume:

   ```bash
   uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py raft-volume --node <node> \
     | kubectl --context marin-gpu_US-EAST-02A apply -f -
   ```

### Replacing a lost replica

Use this procedure when the node of a pod is lost, or when the Raft data of one pod is damaged. Replace one replica at a time. The other two pods must be unsealed and healthy.

The `remove-peer` step makes the new replica join as a non-voter, and autopilot promotes it after it is caught up (about 15 seconds). Without that step, the empty replica rejoins as a voter with an empty log. If a second pod fails during that time, a committed write can be lost.

1. If `openbao-<N>` is the active node (`bao status` shows `HA Mode: active`), make a different pod the leader:

   ```bash
   bao operator step-down
   ```

2. Remove the old Raft peer:

   ```bash
   bao operator raft remove-peer openbao-<N>
   ```

3. Delete the PVC and the PersistentVolume of the lost replica. The PVC stays `Terminating` until its pod is gone. If the node is unreachable, the pod can stay `Terminating` too. Then, because step 2 removed its Raft peer, delete it with `--grace-period=0 --force`:

   ```bash
   pv="$(kubectl --context marin-gpu_US-EAST-02A -n openbao get pvc data-openbao-<N> -o jsonpath='{.spec.volumeName}')"
   kubectl --context marin-gpu_US-EAST-02A -n openbao delete pvc data-openbao-<N> --wait=false
   kubectl --context marin-gpu_US-EAST-02A -n openbao delete pod openbao-<N>
   kubectl --context marin-gpu_US-EAST-02A delete pv "${pv}"
   ```

4. Prepare a volume on the node that gets the new replica, with [Preparing a node-local Raft volume](#preparing-a-node-local-raft-volume). This is the replacement node, or the same node with `--existing-data erase`.
5. The StatefulSet makes a new PVC, which binds to the new volume. If `openbao-<N>` stays `Pending` for more than 1 minute with a PVC event, delete the pod once more.
6. Three share holders unseal `openbao-<N>` (as in [Unsealing after a pod restart](#unsealing-after-a-pod-restart)). The unseal lets the pod answer the join challenge of the leader. After the third share, `Sealed: true` with `Unseal Progress: 0/3` is normal: the join continues, and `bao status` shows `Sealed: false` some seconds later.
7. Wait until `bao operator raft autopilot state` shows `openbao-<N>` as a healthy voter and `Failure Tolerance: 1` (about 15 to 30 seconds). Only then replace the next replica.

### Raft snapshots

The `openbao-raft-snapshot` CronJob runs every 15 minutes on the control-plane nodes:

1. The `take-snapshot` init container (the server image) logs in with the `openbao-backup` ServiceAccount (OpenBao role `snapshot-backup`), saves a Raft snapshot, and reads a JWT from `identity/oidc/token/cw-openbao-backup`.
2. The `upload-snapshot` container exchanges the JWT with CoreWeave for temporary S3 credentials and uploads `openbao-raft-<UTC time>.snap` to `s3://marin-us-east-02a/openbao-snapshots/`.

Only the init container gets a ServiceAccount token, and no static S3 key exists. The `openbao-snapshots-30d` lifecycle rule (`infra/buckets`) deletes snapshots after 30 days. A snapshot holds the Raft data encrypted by the OpenBao barrier, so a restore also needs 3 of the 5 original unseal shares.

Check the newest snapshot (the `aws` command needs CoreWeave S3 credentials and a profile with `s3 = addressing_style = virtual`):

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao get cronjob openbao-raft-snapshot \
  -o jsonpath='{.status.lastSuccessfulTime}{"\n"}'
aws s3 ls s3://marin-us-east-02a/openbao-snapshots/ --endpoint-url https://cwobject.com | tail -n 3
```

Take a snapshot now, for example before a risky change:

```bash
kubectl --context marin-gpu_US-EAST-02A -n openbao create job \
  --from=cronjob/openbao-raft-snapshot "openbao-snapshot-manual-$(date +%Y%m%d%H%M)"
```

The live objects were applied with the Helm CLI and `kubectl`, not by `pulumi up`. To apply a change to the OpenBao Helm values, the Raft StorageClass, or the snapshot CronJob, render the objects that `infra/control-plane/openbao.py` declares:

```bash
uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py helm-values > /tmp/openbao-values.json
helm upgrade openbao openbao --repo https://openbao.github.io/openbao-helm --version 0.30.8 \
  --kube-context marin-gpu_US-EAST-02A -n openbao -f /tmp/openbao-values.json
uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py manifests \
  | kubectl --context marin-gpu_US-EAST-02A apply -f -
```

`updateStrategy: OnDelete` keeps the running pods after a `helm upgrade`. Restart each pod as in [Unsealing after a pod restart](#unsealing-after-a-pod-restart).

### Restoring from a snapshot

Use this procedure when Raft cannot get quorum again, for example after two or three replicas are lost. The restore must not depend on OpenBao: `iris auth cw-s3-creds` and the Pulumi passphrase both come from OpenBao.

You need:

- 3 holders of the original unseal shares.
- A CoreWeave access key that does not come from OpenBao. Create a temporary key in the CoreWeave Console (organization `208261`, Object Storage access keys), and revoke it after the restore.

1. Download the newest snapshot with the break-glass key. CoreWeave S3 rejects path-style requests, so the AWS CLI profile sets virtual addressing:

   ```bash
   export AWS_ACCESS_KEY_ID="<break-glass-key-id>" AWS_SECRET_ACCESS_KEY="<break-glass-secret>"
   printf '[default]\nregion = us-east-02a\ns3 =\n  addressing_style = virtual\n' > /tmp/cw-break-glass.aws-config
   export AWS_CONFIG_FILE=/tmp/cw-break-glass.aws-config
   SNAP="$(aws s3 ls s3://marin-us-east-02a/openbao-snapshots/ --endpoint-url https://cwobject.com | sort | tail -n 1 | awk '{print $4}')"
   aws s3 cp "s3://marin-us-east-02a/openbao-snapshots/${SNAP}" "/tmp/${SNAP}" --endpoint-url https://cwobject.com
   ```

2. Make the three replicas empty. For each `<N>`, delete the PVC, the pod, and the PersistentVolume (as in step 3 of [Replacing a lost replica](#replacing-a-lost-replica)). Then prepare an empty volume on each control-plane node with [Preparing a node-local Raft volume](#preparing-a-node-local-raft-volume), with `--existing-data erase` where the Job reports data.
3. The StatefulSet (`podManagementPolicy: OrderedReady`) starts `openbao-0` with empty data. It makes `openbao-1` only after `openbao-0` is Ready (unsealed), and `openbao-2` only after `openbao-1` is Ready.
4. Initialize `openbao-0` with one temporary key, and unseal it with that key:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- \
     bao operator init -key-shares=1 -key-threshold=1
   kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- \
     bao operator unseal  # the temporary unseal key
   ```

   `openbao-0` becomes Ready, so the StatefulSet makes `openbao-1`. Do not unseal `openbao-1` yet: its `retry_join` waits for unseal keys, so it does not join the temporary cluster. But it can read the temporary seal configuration (`Total Shares 1`, `Threshold 1`) from `openbao-0`.

5. Copy the snapshot into the pod as a stream (`kubectl cp` makes a file that the `openbao` user cannot read), then restore it with the temporary root token:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao exec -i openbao-0 -- \
     sh -c 'cat > /tmp/restore.snap' < "/tmp/${SNAP}"
   kubectl --context marin-gpu_US-EAST-02A -n openbao exec -it openbao-0 -- \
     env BAO_TOKEN="<temporary-root-token>" bao operator raft snapshot restore -force /tmp/restore.snap
   ```

   The restore keeps the current Raft membership (only `openbao-0`), and `openbao-0` seals itself about 5 seconds later.

6. Restart `openbao-0`. Until its process restarts, it rejects the original shares. The local volume keeps the restored data:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao delete pod openbao-0
   ```

7. Three share holders unseal `openbao-0` with the original shares. Log in with `bao login -method=oidc -role=operator` (port-forward from [Section 1](#1-operator-prerequisites)). The temporary root token no longer works.
8. Restore `openbao-1`, and then `openbao-2`. Do all of these steps for one pod before you start the next pod:
   1. Wait until the pod exists, and until it shows the original seal configuration. A follower can keep the temporary configuration for some time after step 7, and then it rejects the original shares with `crypto/aes: invalid key size`:

      ```bash
      kubectl --context marin-gpu_US-EAST-02A -n openbao exec openbao-<N> -- \
        env BAO_ADDR=http://127.0.0.1:8200 bao status | grep -E 'Total Shares|Threshold'
      ```

      Continue only when the pod shows `Total Shares 5` and `Threshold 3`. If a share was entered too early, clear it with `bao operator unseal -reset` in that pod.

   2. Three share holders unseal the pod with the original shares. It joins and receives the data from the leader.
   3. Wait until the pod is Ready (`kubectl get pod openbao-<N>` shows `1/1`). The StatefulSet then makes the next pod.
9. Wait until `bao operator raft autopilot state` shows `Failure Tolerance: 1`.
10. Make sure that the secrets are present (for example, `bao kv get secret/shared/principal-directory`), take a new snapshot, and revoke the break-glass key in the CoreWeave Console.

Writes after the snapshot are lost. Tokens that OpenBao issued after the snapshot are not valid, so their clients must log in again.

### Migrating Raft data off `shared-vast` (one time, #13269)

Before this migration, the pods kept Raft data on the PVCs `data-openbao-{0,1,2}` (`shared-vast`). The new PVCs have the same names. The StatefulSet field `volumeClaimTemplates` cannot change, so the StatefulSet must be recreated. The running pods stay, and each pod moves to a node-local volume when its old PVC is deleted.

1. Deploy the Raft StorageClass and the snapshot CronJob (`render_openbao.py manifests`, see [Raft snapshots](#raft-snapshots)). Run the CronJob once, and make sure that a new `.snap` object is in `s3://marin-us-east-02a/openbao-snapshots/`. This also proves the WIF upload path. Keep a local copy too:

   ```bash
   bao operator raft snapshot save "/tmp/openbao-pre-migration-$(date -u +%Y%m%dT%H%M%SZ).snap"
   ```

2. Prepare a volume on each of the three control-plane nodes with [Preparing a node-local Raft volume](#preparing-a-node-local-raft-volume).
3. Record the old PersistentVolumes. Their reclaim policy is `Retain`, so step 7 deletes them:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao get pvc \
     -o custom-columns=NAME:.metadata.name,VOLUME:.spec.volumeName,CLASS:.spec.storageClassName
   ```

4. Delete the StatefulSet object but keep its pods, then let Helm recreate it with the node-local PVC template:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao delete statefulset openbao --cascade=orphan
   uv run --package marin-iac --extra deploy python infra/control-plane/render_openbao.py helm-values > /tmp/openbao-values.json
   helm upgrade openbao openbao --repo https://openbao.github.io/openbao-helm --version 0.30.8 \
     --kube-context marin-gpu_US-EAST-02A -n openbao -f /tmp/openbao-values.json
   ```

5. Move the two followers, then the leader, one at a time. For each `<N>`:
   1. If `openbao-<N>` is the active node, run `bao operator step-down`. Then run `bao operator raft remove-peer openbao-<N>`.
   2. Delete the old PVC and the pod:

      ```bash
      kubectl --context marin-gpu_US-EAST-02A -n openbao delete pvc data-openbao-<N> --wait=false
      kubectl --context marin-gpu_US-EAST-02A -n openbao delete pod openbao-<N>
      ```

   3. Make sure that the new PVC uses `openbao-raft-local`. If `openbao-<N>` stays `Pending` for more than 1 minute with a PVC event, delete the pod once more.
   4. Do steps 6 and 7 of [Replacing a lost replica](#replacing-a-lost-replica).
6. Make sure that no PVC in the namespace uses `shared-vast`:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A -n openbao get pvc \
     -o custom-columns=NAME:.metadata.name,CLASS:.spec.storageClassName,NODE:.metadata.annotations.volume\\.kubernetes\\.io/selected-node
   ```

7. Delete the old PersistentVolumes that you recorded in step 3:

   ```bash
   kubectl --context marin-gpu_US-EAST-02A delete pv <old-pv-0> <old-pv-1> <old-pv-2>
   ```

## 6. Managing Operators and Service Tokens

- **Add/remove OpenBao operators:** update `marin-openbao-config:operatorEmails` in `infra/openbao-config/Pulumi.cw-us-east-02a.yaml` and run `pulumi -C infra/openbao-config up --stack cw-us-east-02a` over a local port-forward to `svc/openbao-active`.
- **Add/rotate Iris service tokens:** create the service token in Cloudflare Zero Trust, map its `<client-id>.access` to `{ user_id: <friendly-name>, role: user|dashboard }` in `lib/iris/config/marin.yaml`, add `<friendly-name>` to `auth.allowed_submitters` in `lib/iris/config/cw-*.yaml` (if it submits jobs), and roll the ConfigMaps as in Section 3.

## 7. Pulumi State Adoption & Remaining Cutover Items

Export the Section 2 operator environment (`KUBECONFIG`, `AWS_*`, `PULUMI_CONFIG_PASSPHRASE`, and `CLOUDFLARE_API_TOKEN` when touching Cloudflare) before running any adoption command below. Always run `pulumi preview --diff` and stop on unexpected creates, replacements, or deletions.

### Adopting `marin-control-plane/cw-us-east-02a`

The live `cw-us-east-02a` control-plane resources were bootstrapped during cutover and need to be adopted into `s3://marin-iac-state` before flipping `enableDnsCutover`:

```bash
# 1. Initialize the stack on CoreWeave S3 if not yet created
pulumi -C infra/control-plane stack init cw-us-east-02a --secrets-provider=passphrase

# 2. Preview to enumerate existing resources that need import (NodePool, namespaces,
#    NetworkPolicies, OpenBao & VSO Helm releases, VaultConnection, snapshot CronJob,
#    and Cloudflare Access applications/policies)
pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff

# 3. Import live resources (individually or with --file <import-manifest.json>)
pulumi -C infra/control-plane import --stack cw-us-east-02a <type> <name> <provider-id>
```

Once `pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff` is clean with `enableDnsCutover: "false"`:

1. Set `marin-control-plane:enableDnsCutover: "true"` in `infra/control-plane/Pulumi.cw-us-east-02a.yaml`.
2. Import the four live Cloudflare DNS CNAME records (`openbao.oa.dev`, `iris.oa.dev`, `finelog.oa.dev`, `loom.oa.dev`) under `marin-control-plane` so Pulumi adopts them without recreating records.
3. Verify `pulumi -C infra/control-plane preview --stack cw-us-east-02a --diff` shows zero unintended diffs, then run `pulumi -C infra/control-plane up --stack cw-us-east-02a`.

### Reconciling `infra/finelog` and `infra/buckets` on CoreWeave S3

- **`infra/finelog`** (`marin-cw` hub plus `cw-us-east-02a`, `cw-rno2a`, and `cw-us-east-08a` spokes):
  1. Initialize each stack on CoreWeave S3 with `--secrets-provider=passphrase` (or export from legacy GCS state and re-encrypt with `pulumi stack change-secrets-provider passphrase` so the stacks drop the old `gcpkms://` provider):

     ```bash
     for stack in marin-cw cw-us-east-02a cw-rno2a cw-us-east-08a; do
       pulumi -C infra/finelog stack init "$stack" --secrets-provider=passphrase
     done
     ```

  2. For stacks whose live Kubernetes Deployment/Service/PVC already exist in the cluster (such as `infra/finelog/Pulumi.marin-cw.yaml`), set `finelog:import=true` for the adoption pass, confirm `pulumi -C infra/finelog preview --stack <stack> --diff` shows adoption without replacing PVCs or Deployments, apply, and remove `finelog:import`.

- **`infra/buckets`** (`marin-buckets`, including `marin-iac-state`):
  1. Migrate or initialize `marin-buckets` on CoreWeave S3 with `--secrets-provider=passphrase` (export `COREWEAVE_API_TOKEN` and `CLOUDFLARE_API_TOKEN` per `infra/buckets/README.md`).
  2. Import the live `marin-iac-state` bucket, versioning configuration, and bucket policy into the `CoreweaveIacStateBucket` component (`iac-state` in `infra/buckets/__main__.py`) using provider ID `marin-iac-state`:

     ```bash
     pulumi -C infra/buckets import --stack marin-buckets \
       coreweave:index/objectStorageBucket:ObjectStorageBucket bucket-marin-iac-state marin-iac-state \
       --parent <iac-state-component-urn> --provider <coreweave-provider-urn>
     pulumi -C infra/buckets import --stack marin-buckets \
       coreweave:index/objectStorageBucketVersioning:ObjectStorageBucketVersioning versioning-marin-iac-state marin-iac-state \
       --parent <iac-state-component-urn> --provider <coreweave-provider-urn>
     pulumi -C infra/buckets import --stack marin-buckets \
       coreweave:index/objectStorageBucketPolicy:ObjectStorageBucketPolicy policy-marin-iac-state marin-iac-state \
       --parent <iac-state-component-urn> --provider <coreweave-provider-urn>
     ```

  3. Preview and reconcile `pulumi -C infra/buckets up --stack marin-buckets`, confirming `marin-iac-state` is protected (`protect=True`, `retain_on_delete=True`), versioned, and carries the restrictive policy.

### Remaining One-Time Manual Follow-Ups

1. **Rotate `cloudflare-oa-dns-token`:** after `infra/pulumi` applies ambient `CLOUDFLARE_API_TOKEN` (removing the token from Pulumi state), revoke the legacy `cloudflare-oa-dns-token` in Cloudflare Dashboard and mint a replacement scoped only to zone `169959d6aafcbfd77764b8efafa3a509` (DNS Edit) and account `74981a43be0de7712369306c7b19133d` (Zero Trust Access Edit). Store the replacement in OpenBao.
2. **Tighten the `marin-iac-state` bucket policy:** apply the explicit-deny policy from `infra/pulumi/src/iac/buckets/coreweave.py` via `infra/buckets` (or CoreWeave Console if needed ahead of `infra/buckets` reconciliation) so Belay and all workload OIDC roles (`cw-task-user`, `cw-task-belay`, `cw-iris-hub`, `cw-iris-spoke`, `cw-finelog-hub`, `cw-finelog-spoke`, `cw-openbao-backup`) are explicitly denied `s3:*` on `marin-iac-state` and `marin-iac-state/*`, overriding CoreWeave's org-wide `admin-use-bucket-go-fast` policy. Once active, operators running Pulumi should mint S3 credentials with `cw-human` (`eval "$(uv run python -m rigging.cw_oidc --role cw-human --format env)"`) or direct operator credentials rather than `iris auth cw-s3-creds` (which mints `cw-task-user`).
3. **Bring up Grafana (deferred):** Grafana is currently turned down. When ready to bring it back up, apply `infra/grafana/k8s/cw-us-east-02a.yaml`, point the `grafana.oa.dev` CNAME at the `cw-us-east-02a` Traefik LoadBalancer (`control-plane.208261-marin-gpu.coreweave.app`), and verify Cloudflare Access gates it.
4. **Migrate control-plane pods off the temporary static S3 key onto OpenBao OIDC WIF:** move `iris-hub` and `finelog-hub` onto short-lived S3 credentials minted through OpenBao Identity OIDC (`cw-iris-hub`, `cw-finelog-hub`), as `openbao-raft-snapshot` does with `cw-openbao-backup`, confirm state writes succeed, and revoke the temporary static S3 key in CoreWeave Console.
5. **Revoke the OpenBao root token:** once every operator in `marin-openbao-config:operatorEmails` verifies `bao login -method=oidc -role=operator` grants `operator-admin` over port-forward, revoke the initial bootstrap root token (`bao token revoke -self`).
