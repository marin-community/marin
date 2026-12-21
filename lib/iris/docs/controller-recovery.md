# Controller checkpoint recovery

Use this procedure for a CoreWeave Kubernetes controller whose database causes
repeated OOMs or startup failure. Restoring an older checkpoint discards newer
jobs and state. Obtain recovery authorization first. For a reachable spoke
controller, prefer the recorded
[deployment rollback](../OPS.md#rolling-back-a-controller-deploy-migration-aware).

Read these values from the target cluster config (`lib/iris/config/<cluster>.yaml`):

- `KUBE_CONTEXT` — `platform.coreweave.kube_context` (e.g. `marin-gpu_US-EAST-02A`).
- `NAMESPACE` — `platform.coreweave.namespace` (`iris-hub` for `marin`, `iris` for spokes).
- `DEPLOYMENT` — `iris-hub-controller` for `marin`, `iris-controller` for spokes.
- `REMOTE` — `storage.remote_state_dir` (e.g. `s3://marin-us-east-02a/iris/marin-hub/state`).
  Checkpoints live at `$REMOTE/controller-state/<epoch_ms>/{controller.sqlite3.zst,auth.sqlite3.zst}`.

Because CoreWeave controllers keep SQLite state on node-local ephemeral storage
(`emptyDir`) and restore from the newest checkpoint in `storage.remote_state_dir`
on startup (see [controller storage and placement](coreweave.md#controller-state)),
recovery selects a known-good checkpoint in S3 before restarting the Deployment:

```bash
export KUBECONFIG="${HOME}/.kube/coreweave-iris"
export KUBE_CONTEXT="<kube_context>"
export NAMESPACE="<namespace>"
export DEPLOYMENT="<deployment>"
export REMOTE="s3://<bucket>/iris/<cluster>/state"

# 1. Inspect available checkpoints and sizes. A checkpoint much larger than its
#    neighbors may already be bloated — pick an earlier, smaller `<epoch_ms>`.
uv run fsutil ls -l "$REMOTE/controller-state/"

# 2. Scale the controller down so it stops writing new checkpoints.
kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" scale "deploy/$DEPLOYMENT" --replicas=0
kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" wait --for=delete pod -l "app=$DEPLOYMENT" --timeout=120s

# 3. Preserve any bloated newer checkpoint prefixes by moving them aside in S3
#    (never delete them so the recovery stays reversible) until `<epoch_ms>` is
#    the newest entry under `$REMOTE/controller-state/`.
uv run fsutil mv -r \
  "$REMOTE/controller-state/<bloated_epoch_ms>" \
  "$REMOTE/controller-state-quarantine/<bloated_epoch_ms>"

# 4. Scale the controller back up so startup downloads `<epoch_ms>` into fresh
#    local storage, then verify readiness.
kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" scale "deploy/$DEPLOYMENT" --replicas=1
kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" rollout status "deploy/$DEPLOYMENT" --timeout=180s
```

**Rollback cost.** Jobs and state created *after* the chosen checkpoint are
dropped. Running task Pods on CoreWeave are reconciled when the controller
restarts.

If recovery fails, scale the Deployment back to `0`, move the quarantined
checkpoint prefix back under `$REMOTE/controller-state/` with `uv run fsutil mv -r`,
and scale back to `1`.
