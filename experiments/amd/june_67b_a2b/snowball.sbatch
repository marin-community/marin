#!/bin/bash
# One phase (A, B or C) of the June 67B-A2B snowball run (snowball.py) on any Slurm cluster of 8-GPU MI355X nodes,
# one process per node. Restarts the phase from its latest checkpoint after a failure or a hang, up to MAX_RESTARTS
# times. Submit from the checkout root, with the node count dividing 64:
#
#   PY=/path/to/venv/bin/python PHASE=A RUN_ID=snowball-A CACHES_JSON=/data/caches.json \
#     VALIDATION_ROOT=/data/validation OUTPUT_ROOT=/data/runs \
#     sbatch -N 16 -t 48:00:00 -J snowball-A -o logs/snowball/%x-%j.out experiments/amd/june_67b_a2b/snowball.sbatch
#
# Phases B and C also need INIT_FROM: phase A's <OUTPUT_ROOT>/<run id>/checkpoints/step-15000 for B, phase B's
# .../step-39000 for C. Optional: SITE_ENV, a file sourced first for the site's network plugin and library paths;
# WANDB_API_KEY (W&B runs offline without it); CAPACITY_FACTOR and TRANSPORT_CAPACITY_FACTOR (default 2.0, no
# dropped tokens at 67B); COOLDOWN_UPWEIGHT (phase C, default 1.0); MAX_RESTARTS (default 3); HIDDEN_DIM
# (default 2560; smaller widths run snowball.py's scaled-down phases).
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
: "${PY:?}" "${PHASE:?}" "${RUN_ID:?}" "${CACHES_JSON:?}" "${VALIDATION_ROOT:?}" "${OUTPUT_ROOT:?}"
[ -n "${SITE_ENV:-}" ] && source "$SITE_ENV"
source experiments/amd/june_67b_a2b/launch_env.sh
LOGS=$PWD/logs/snowball/$SLURM_JOB_ID
MAX_RESTARTS=${MAX_RESTARTS:-3}
mkdir -p "$OUTPUT_ROOT" "$LOGS"

export XLA_FLAGS="$XLA_FLAGS --xla_gpu_deterministic_ops=true \
--xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_NO_UNROLL \
--xla_gpu_experimental_enable_collective_multi_streaming=true \
--xla_gpu_experimental_parallel_collective_overlap_limit=2 \
--xla_gpu_collective_domain_assignment=scale_up_fabric \
--xla_gpu_experimental_parallel_scale_up_collective_overlap_limit=2 \
--xla_gpu_all_reduce_combine_threshold_bytes=1073741824 \
--xla_gpu_reduce_scatter_combine_threshold_bytes=1073741824 \
--xla_gpu_all_gather_combine_threshold_bytes=1073741824 \
--xla_gpu_memory_limit_slop_factor=200 \
--xla_gpu_nccl_split_share=false \
--xla_gpu_enable_while_loop_sink_broadcast_constants=true \
--xla_gpu_while_loop_sink_broadcast_skip_unfusible=true \
--xla_gpu_enable_dus_accumulator_zero_init_elimination=true \
--xla_gpu_dus_accumulator_zero_init_shared_init=true \
--xla_gpu_dynamic_slice_fusion_legacy_custom_calls=true \
--xla_gpu_dynamic_slice_fusion_triton_calls=true \
--xla_gpu_dynamic_slice_fusion_forward_stores=true \
--xla_gpu_enable_while_loop_duplicate_stack_elimination=true \
--xla_gpu_execution_terminate_timeout=900s \
--xla_gpu_device_execution_terminate_timeout=900s \
--xla_gpu_autotune_flush_l2_cache=false \
--xla_gpu_autotune_num_timed_runs=1"
export JAX_OPTIMIZATION_LEVEL=O1 GPU_MAX_HW_QUEUES=8 DEBUG_HIP_DYNAMIC_QUEUES=0 DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 \
  ROCPROFILER_QUEUE_INTERPOSITION=0
export WANDB_RESUME=allow
[ -n "${WANDB_API_KEY:-}" ] || export WANDB_MODE=offline

commit=$(git rev-parse HEAD 2>/dev/null || cat COMMIT)
echo "commit $commit nodes $SLURM_JOB_NODELIST phase $PHASE run $RUN_ID start $(date -u +%FT%T)"
attempt=0
while :; do
  echo "=== $RUN_ID attempt $attempt start $(date -u +%FT%T)"
  srun_with_hang_recovery "$LOGS/$RUN_ID.attempt$attempt" \
    "$PY" -m experiments.amd.june_67b_a2b.snowball --phase "$PHASE" --run-id "$RUN_ID" --nodes "$SLURM_NNODES" \
      --caches-json "$CACHES_JSON" --validation-root "$VALIDATION_ROOT" --output-root "$OUTPUT_ROOT" \
      --capacity-factor "${CAPACITY_FACTOR:-2.0}" --transport-capacity-factor "${TRANSPORT_CAPACITY_FACTOR:-2.0}" \
      --cooldown-upweight "${COOLDOWN_UPWEIGHT:-1.0}" --log-dir "$LOGS/jsonlogs" --hidden-dim "${HIDDEN_DIM:-2560}" \
      ${INIT_FROM:+--initialize-from "$INIT_FROM"} </dev/null
  rc=$?
  echo "=== $RUN_ID attempt $attempt exit $rc end $(date -u +%FT%T)"
  [ $rc -eq 0 ] && exit 0
  attempt=$((attempt + 1))
  [ $attempt -gt "$MAX_RESTARTS" ] && exit $rc
done
