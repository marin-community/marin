# Launch environment for every Snowball phase on the Vultr 2x8 MI355X cluster. Source it from a Slurm batch script
# at the checkout root, before the first srun:
#   source experiments/amd/june_67b_a2b/vultr/launch_env.sh
# It sets PY (the pinned JAX stack), PYTHONPATH, the RCCL, XLA and JAX settings, W&B paths and the open-file limit,
# and defines sync_logs and srun_with_hang_recovery. rehearsal.py validates the settings marked "checked" below.

WORK=${WORK:-/work/openathena-ihodes/asartran}

# Pinned stack: JAX 0.12.0 on ROCm 10.1 (the `rocm` extra). The settings below were tested on it.
# jax-rocm10-plugin 0.12.1 (and 0.12.1.post1) has an exact, deterministic embedding scatter-add; it is not adopted.
PY=$WORK/rocm-extra-test/.venv/bin/python
pp=$PWD
for d in "$PWD"/lib/*/src; do pp=$pp:$d; done
export PYTHONPATH=$pp
# The venv ships its own ROCm libraries; the system ROCm 7.2 ones on the module path would shadow them.
export LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/opt/rocm' | paste -sd: -)

# Checkpoints keep many files open at once. The compute nodes refuse raising the soft limit past the hard limit.
ulimit -n "$(ulimit -Hn)"
# Cap glibc malloc arenas so background checkpoint threads do not steadily grow host RSS across saves.
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}

# Checked. With Tree or LL, a cross-node all-reduce can read a peer's input before it is written, which doubles
# the loss on some steps. Simple costs about 21% step time on the 67B step; NCCL_ALGO=Ring hangs at startup.
export NCCL_PROTO=Simple
# Checked. Command buffers (HIP graphs) corrupt device memory during training on this stack. XLA takes the last
# assignment of a flag, so this goes after any inherited one.
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer="
# RCCL warns that it runs slower without this.
export HSA_NO_SCRATCH_RECLAIM=1
# A preallocated pool is one fixed range that fragments into OOMs after a few steps; growing by region does not.
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export RAGGED_DOT_IMPL=triton JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/$USER/triton-$SLURM_JOB_ID XDG_CACHE_HOME=/tmp/$USER/xdg-$SLURM_JOB_ID

# Use the venv's bundled RCCL native Ionic GDA transport directly rather than system ROCm 7.2's librccl-anp.so.
# Under NCCL_PROTO=Simple, in-tree RCCL is ~26% faster on the 2x8 67B step (3.14 s vs 3.97 s) and avoids ANP clique hangs.
unset NCCL_NET_PLUGIN
export NCCL_DEBUG=${NCCL_DEBUG:-WARN} NCCL_DEBUG_SUBSYS=INIT,NET

# requeue_slurm_job: requeue the current Slurm allocation onto healthy nodes and exit 0. Returns 126 outside Slurm,
# once the job has been requeued MAX_REQUEUES times, or when scontrol refuses the requeue.
MAX_REQUEUES=${MAX_REQUEUES:-2}
requeue_slurm_job() {
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt "$MAX_REQUEUES" ] &&
    command -v scontrol >/dev/null 2>&1; then
    scontrol requeue "$SLURM_JOB_ID" && exit 0
  fi
  return 126
}
# If Slurm refuses step creation because an allocated node is wedged, fail fast so the batch script can requeue.
STEP_CREATION_TIMEOUT=${STEP_CREATION_TIMEOUT:-120}
# A requeue reruns the batch script under the same job ID; REQUEUE_SUFFIX gives each rerun its own log directories.
REQUEUE_SUFFIX=
[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && REQUEUE_SUFFIX=.r$SLURM_RESTART_COUNT

# A training process's log writes to /work block while a checkpoint commits to the same mount, stalling training for
# minutes per save, so srun output, levanter logs and W&B files go to node-local LOCAL_LOGS; sync_logs copies them.
LOCAL_LOGS=${LOCAL_LOGS:-/tmp/$USER/logs-$SLURM_JOB_ID$REQUEUE_SUFFIX}
# This is the job's first step, so a wedged node stops it here; requeue, or exit 126 if the requeue is refused.
timeout "$STEP_CREATION_TIMEOUT" srun --ntasks-per-node=1 mkdir -p "$LOCAL_LOGS/wandb" || requeue_slurm_job || exit 126

# W&B's run files are synced with the logs; its cache and staging stay node-local and are not. /home is over quota.
export WANDB_API_KEY=${WANDB_API_KEY:-$(cat "$WORK/secrets/wandb_api_key")} WANDB_ENTITY=marin-community WANDB_RESUME=allow
WANDB_LOCAL=${WANDB_LOCAL:-/tmp/$USER/wandb-$SLURM_JOB_ID}
export WANDB_DIR=$LOCAL_LOGS/wandb WANDB_CACHE_DIR=$WANDB_LOCAL/cache WANDB_CONFIG_DIR=$WORK/wandb/config \
  WANDB_DATA_DIR=$WANDB_LOCAL/data
mkdir -p "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"

# sync_logs: copy every node's LOCAL_LOGS to LOG_SYNC_DIR/<host> on /work.
LOG_SYNC_DIR=$PWD/logs/$SLURM_JOB_ID$REQUEUE_SUFFIX
sync_logs() {
  srun --overlap --ntasks-per-node=1 -N"$SLURM_JOB_NUM_NODES" bash -c \
    "mkdir -p $LOG_SYNC_DIR/\$(hostname) && cp -ru $LOCAL_LOGS/. $LOG_SYNC_DIR/\$(hostname)/"
}

# RCCL communicator creation can occasionally stall in XLA's "Initialize clique" rendezvous, logging "may be stuck".
STUCK_TIMEOUT=${STUCK_TIMEOUT:-300}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-3600}
STARTUP_RETRIES=${STARTUP_RETRIES:-2}
WEDGED_STEP_PATTERN='step creation (temporarily|still) disabled|Requested nodes are busy|Unable to create step'
POLL_INTERVAL=${POLL_INTERVAL:-10}
STOP_GRACE=${STOP_GRACE:-30}

# A collective can also hang mid-run, with no abort and no non-finite value. The longest gap between two logged
# steps of a healthy 67B run is a checkpoint save plus an eval; HANG_TIMEOUT must exceed it.
HANG_TIMEOUT=${HANG_TIMEOUT:-2700}
# entity/project/run-id of a W&B run to post an alert to when a hang is detected; unset, the alert is only logged.
HANG_ALERT_WANDB=${HANG_ALERT_WANDB:-}

# rank_logs NAME: print the existing logs NAME-<task>.log of tasks 0..SLURM_JOB_NUM_NODES-1, in LOCAL_LOGS on this
# node and in every node's sync_logs copy.
rank_logs() {
  local name=$1 n=${SLURM_JOB_NUM_NODES:-1} t f
  for ((t = 0; t < n; t++)); do
    for f in "$LOCAL_LOGS/$name-$t.log" "$LOG_SYNC_DIR"/*/"$name-$t.log"; do
      [ -e "$f" ] && printf '%s\n' "$f"
    done
  done
}

# last_logged_step LOG...: the highest step logged in the last 1 MB of any of the logs, empty if none.
last_logged_step() {
  [ "$#" -gt 0 ] || return 0
  tail -qc 1000000 "$@" 2>/dev/null | grep -o '"event": "log", "step": [0-9]*' | grep -o '[0-9]*$' | sort -n | tail -1
}

# hang_alert TEXT: log TEXT and, with HANG_ALERT_WANDB set, post it as a W&B alert on that run.
hang_alert() {
  echo "=== ALERT $1 at $(date -u +%FT%T)"
  [ -n "$HANG_ALERT_WANDB" ] || return 0
  timeout 180 "$PY" - "$HANG_ALERT_WANDB" "$1" <<'PYEOF'
import sys

import wandb

entity, project, run_id = sys.argv[1].split("/")
run = wandb.init(entity=entity, project=project, id=run_id, resume="allow")
run.alert(title="MI355X run hung", text=sys.argv[2], level=wandb.AlertLevel.WARN)
run.finish()
PYEOF
}

# stop_srun PID: stop an srun step, killing its tasks if they ignore SIGTERM for STOP_GRACE s.
stop_srun() {
  local pid=$1 waited=0
  kill -TERM "$pid" 2>/dev/null
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$STOP_GRACE" ]; do
    sleep 1
    waited=$((waited + 1))
  done
  kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
}

# srun_with_hang_recovery NAME ARGS...: srun one process per node with all 8 GPUs, writing each task's output to
# LOCAL_LOGS/NAME-<task>.log on its node and srun's own messages to LOCAL_LOGS/NAME.srun.err on this node. Task 0 runs
# on this node; the other tasks' logs are read from their sync_logs copies.
# Step creation: if srun reports wedged/busy nodes for STEP_CREATION_TIMEOUT seconds before any task starts, or exits
# with such a report before any task starts, it returns 126 so the caller can requeue the job onto healthy nodes.
# Startup: if no task logs a step within STUCK_TIMEOUT seconds of the first "Initialize clique ... may be stuck"
# warning, or within STARTUP_TIMEOUT seconds of launch, it kills the step and launches again, up to STARTUP_RETRIES
# times, writing retry N's output to NAME.retryN-<task>.log.
# Mid-run: once a step is logged, if no later step is logged within HANG_TIMEOUT seconds, it raises hang_alert,
# kills the step and returns 125, so the caller restarts from the latest checkpoint. Otherwise returns srun's status.
srun_with_hang_recovery() {
  local name=$1; shift
  local retry=0 pid start stuck_since wedged_since step last_step progress_at rc out=$name srun_err
  local -a logs
  while :; do
    srun_err=$LOCAL_LOGS/$out.srun.err
    : > "$srun_err"
    srun --ntasks-per-node=1 --gpus-per-node=8 --kill-on-bad-exit=1 --output="$LOCAL_LOGS/$out-%t.log" "$@" 2>"$srun_err" &
    pid=$!
    start=$SECONDS
    stuck_since=
    wedged_since=
    last_step=
    while kill -0 "$pid" 2>/dev/null; do
      sleep "$POLL_INTERVAL"
      logs=()
      while IFS= read -r f; do logs+=("$f"); done < <(rank_logs "$out")
      step=$(last_logged_step "${logs[@]}")
      if [ -n "$step" ]; then
        if [ "$step" != "$last_step" ]; then
          last_step=$step
          progress_at=$SECONDS
        elif [ $((SECONDS - progress_at)) -ge "$HANG_TIMEOUT" ]; then
          hang_alert "job ${SLURM_JOB_ID:-local} ($out) logged no step after step $last_step for $((SECONDS - progress_at)) s; killing it to resume from the latest checkpoint"
          stop_srun "$pid"
          cat "$srun_err" >&2
          return 125
        fi
        continue
      fi
      if [ "${#logs[@]}" -gt 0 ]; then
        wedged_since=
      elif [ -z "$wedged_since" ] && grep -qE "$WEDGED_STEP_PATTERN" "$srun_err"; then
        wedged_since=$SECONDS
      fi
      if [ -n "$wedged_since" ] && [ $((SECONDS - wedged_since)) -ge "$STEP_CREATION_TIMEOUT" ]; then
        hang_alert "job ${SLURM_JOB_ID:-local} ($out) step creation wedged for $((SECONDS - wedged_since)) s; returning 126 for requeue"
        stop_srun "$pid"
        cat "$srun_err" >&2
        return 126
      fi
      if [ -z "$stuck_since" ] && [ "${#logs[@]}" -gt 0 ] && grep -qs 'Initialize clique.*may be stuck' "${logs[@]}"; then
        stuck_since=$SECONDS
      fi
      if { [ -n "$stuck_since" ] && [ $((SECONDS - stuck_since)) -ge "$STUCK_TIMEOUT" ]; } ||
        [ $((SECONDS - start)) -ge "$STARTUP_TIMEOUT" ]; then
        hang_alert "job ${SLURM_JOB_ID:-local} ($out) startup hang after $((SECONDS - start)) s (retry $retry of $STARTUP_RETRIES)"
        stop_srun "$pid"
        cat "$srun_err" >&2
        retry=$((retry + 1))
        out=$name.retry$retry
        [ "$retry" -gt "$STARTUP_RETRIES" ] && return 124
        continue 2
      fi
    done
    wait "$pid"
    rc=$?
    cat "$srun_err" >&2
    if [ "$rc" -ne 0 ] && [ -z "$(rank_logs "$out")" ] && grep -qE "$WEDGED_STEP_PATTERN" "$srun_err"; then
      return 126
    fi
    return "$rc"
  done
}
