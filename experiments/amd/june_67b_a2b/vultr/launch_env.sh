# Launch environment for every Snowball phase on the Vultr 2x8 MI355X cluster. Source it from a Slurm batch script
# at the checkout root, before the first srun:
#   source experiments/amd/june_67b_a2b/vultr/launch_env.sh
# It sets PY (the pinned JAX stack), PYTHONPATH, the RCCL, XLA and JAX settings, W&B paths and the open-file limit,
# and defines sync_logs and srun_with_startup_retry. rehearsal.py validates the settings marked "checked" below.

WORK=/work/openathena-ihodes/asartran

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

# Pensando ANP RCCL net plugin (about 1.45x the all-reduce bandwidth). Only the plugin is put on the library path,
# not the rest of the system ROCm 7.2 libraries.
export NCCL_NET_PLUGIN=librccl-anp.so NCCL_IB_TC=104 NCCL_MIN_NCHANNELS=32 HSA_FORCE_FINE_GRAIN_PCIE=1 \
  NCCL_GDR_FLUSH_DISABLE=1 NCCL_GDRCOPY_ENABLE=0 NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_IGNORE_CPU_AFFINITY=1 \
  RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING=0
ANP_DIR=/tmp/$USER/anp-$SLURM_JOB_ID
# A training process's log writes to /work block while a checkpoint commits to the same mount, stalling training for
# minutes per save, so srun output, levanter logs and W&B files go to node-local LOCAL_LOGS; sync_logs copies them.
LOCAL_LOGS=/tmp/$USER/logs-$SLURM_JOB_ID
srun --ntasks-per-node=1 bash -c \
  "mkdir -p $ANP_DIR $LOCAL_LOGS/wandb && ln -sf /opt/rocm-7.2.0/lib/librccl-anp.so $ANP_DIR/"
export LD_LIBRARY_PATH=$ANP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN} NCCL_DEBUG_SUBSYS=INIT,NET

# /home is over quota; keep W&B's cache, config and staging on /work.
export WANDB_API_KEY=$(cat $WORK/secrets/wandb_api_key) WANDB_ENTITY=marin-community WANDB_RESUME=allow
export WANDB_DIR=$LOCAL_LOGS/wandb WANDB_CACHE_DIR=$WORK/wandb/cache WANDB_CONFIG_DIR=$WORK/wandb/config \
  WANDB_DATA_DIR=$WORK/wandb/data
mkdir -p "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"

# sync_logs: copy every node's LOCAL_LOGS to LOG_SYNC_DIR/<host> on /work.
LOG_SYNC_DIR=$PWD/logs/$SLURM_JOB_ID
sync_logs() {
  srun --overlap --ntasks-per-node=1 -N"$SLURM_JOB_NUM_NODES" bash -c \
    "mkdir -p $LOG_SYNC_DIR/\$(hostname) && cp -ru $LOCAL_LOGS/. $LOG_SYNC_DIR/\$(hostname)/"
}

# With the ANP plugin, RCCL communicator creation sometimes never completes: two ranks never join XLA's
# "Initialize clique" rendezvous and the others wait forever, logging that they "may be stuck".
STUCK_TIMEOUT=${STUCK_TIMEOUT:-300}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-3600}
STARTUP_RETRIES=${STARTUP_RETRIES:-2}

# srun_with_startup_retry NAME ARGS...: srun one process per node with all 8 GPUs, writing each task's output to
# LOCAL_LOGS/NAME-<task>.log on its node. If no task logs step 0 within STUCK_TIMEOUT seconds of the first
# "Initialize clique ... may be stuck" warning, or within STARTUP_TIMEOUT seconds of launch, it kills the step and
# launches again, up to STARTUP_RETRIES times, writing retry N's output to NAME.retryN-<task>.log. Task 0 runs on
# this node; the other tasks' logs are read from their sync_logs copies. Returns srun's status.
srun_with_startup_retry() {
  local name=$1; shift
  local retry=0 pid start stuck_since rc out=$name
  while :; do
    srun --ntasks-per-node=1 --gpus-per-node=8 --kill-on-bad-exit=1 --output="$LOCAL_LOGS/$out-%t.log" "$@" &
    pid=$!
    start=$SECONDS
    stuck_since=
    while kill -0 "$pid" 2>/dev/null; do
      sleep 10
      grep -qs '"event": "log", "step": 0,' "$LOCAL_LOGS/$out"-[0-9].log "$LOG_SYNC_DIR"/*/"$out"-[0-9].log && break
      if [ -z "$stuck_since" ] &&
        grep -qs 'Initialize clique.*may be stuck' "$LOCAL_LOGS/$out"-[0-9].log "$LOG_SYNC_DIR"/*/"$out"-[0-9].log; then
        stuck_since=$SECONDS
      fi
      if { [ -n "$stuck_since" ] && [ $((SECONDS - stuck_since)) -ge "$STUCK_TIMEOUT" ]; } ||
        [ $((SECONDS - start)) -ge "$STARTUP_TIMEOUT" ]; then
        echo "=== startup hang after $((SECONDS - start)) s (retry $retry of $STARTUP_RETRIES) at $(date -u +%FT%T)"
        kill -TERM "$pid"
        sleep 30
        kill -KILL "$pid" 2>/dev/null
        wait "$pid"
        retry=$((retry + 1))
        out=$name.retry$retry
        [ "$retry" -gt "$STARTUP_RETRIES" ] && return 124
        continue 2
      fi
    done
    wait "$pid"
    rc=$?
    return $rc
  done
}
