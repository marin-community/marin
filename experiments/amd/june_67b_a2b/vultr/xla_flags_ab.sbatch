#!/bin/bash
# Paired step-time A/B of the June 67B-A2B soak setup (soak.py) on the 2-node Vultr MI355X cluster: the
# launch_env.sh settings (base) against the same plus the AMD fork's XLA flags and HIP queue settings that this
# stack recognises (marco). ORDER gives the arm order, e.g. "base marco base". Each arm is a fresh STEPS-step run
# from the same seed with no checkpoint saves and no evals, so the arms see the same batches.
# Submit from the checkout root:
#   ORDER="base marco base" STEPS=45 sbatch -A openathena-ihodes -N2 -t 1:50:00 -J xla-flags-ab \
#     -o logs/xla_flags_ab/%x-%j.out experiments/amd/june_67b_a2b/vultr/xla_flags_ab.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
CACHES_JSON=${CACHES_JSON:?set CACHES_JSON to the caches.json written by build_caches.py}
VAL=$WORK/snowball-data/validation
OUT=$WORK/xla-flags-ab/$SLURM_JOB_ID
STEPS=${STEPS:-45}
LOGS=logs/xla_flags_ab/$SLURM_JOB_ID
# A startup or step that hangs fails the arm quickly rather than holding both nodes for an hour.
STARTUP_TIMEOUT=1500 STARTUP_RETRIES=1 HANG_TIMEOUT=900
mkdir -p "$OUT" "$LOGS"
BASE_XLA_FLAGS=$XLA_FLAGS
MARCO_XLA_FLAGS="--xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_NO_UNROLL \
--xla_gpu_experimental_enable_collective_multi_streaming=true \
--xla_gpu_experimental_parallel_collective_overlap_limit=2 \
--xla_gpu_collective_domain_assignment=scale_up_fabric \
--xla_gpu_experimental_parallel_scale_up_collective_overlap_limit=2 \
--xla_gpu_all_reduce_combine_threshold_bytes=1073741824 \
--xla_gpu_reduce_scatter_combine_threshold_bytes=1073741824 \
--xla_gpu_all_gather_combine_threshold_bytes=1073741824 \
--xla_gpu_memory_limit_slop_factor=200 \
--xla_gpu_enable_dus_accumulator_zero_init_elimination=true \
--xla_gpu_execution_terminate_timeout=900s \
--xla_gpu_device_execution_terminate_timeout=900s"
echo "commit $(cat COMMIT) nodes $SLURM_JOB_NODELIST order $ORDER steps $STEPS start $(date -u +%FT%T)"
i=0
for arm in $ORDER; do
  if [ "$arm" = marco ]; then
    export XLA_FLAGS="$BASE_XLA_FLAGS $MARCO_XLA_FLAGS" JAX_OPTIMIZATION_LEVEL=O1 GPU_MAX_HW_QUEUES=8 \
      DEBUG_HIP_DYNAMIC_QUEUES=0 DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 ROCPROFILER_QUEUE_INTERPOSITION=0
  else
    export XLA_FLAGS="$BASE_XLA_FLAGS"
    unset JAX_OPTIMIZATION_LEVEL GPU_MAX_HW_QUEUES DEBUG_HIP_DYNAMIC_QUEUES DEBUG_HIP_IGNORE_STREAM_PRIORITY \
      ROCPROFILER_QUEUE_INTERPOSITION
  fi
  run_id=amd_mi355x_xla_flags_ab_67b_${arm}${i}_$SLURM_JOB_ID
  export HANG_ALERT_WANDB=marin-community/marin_moe/$run_id
  echo "=== arm $arm$i run $run_id start $(date -u +%FT%T)"
  env | grep -E '^XLA_FLAGS|^JAX_OPT|^GPU_MAX|^DEBUG_HIP|^ROCPROF' | sort
  srun_with_hang_recovery "$LOGS/$arm$i" \
    $PY -m experiments.amd.june_67b_a2b.soak --run-id "$run_id" --steps "$STEPS" --horizon-steps 5600 \
      --checkpoint-minutes 100000 --milestone-every 100000 --eval-every 100000 --caches-json "$CACHES_JSON" \
      --validation-root "$VAL" --output-root "$OUT/$arm$i" --log-dir "$LOGS/jsonlogs-$arm$i" --microbatches 16 \
      --benchmark
  echo "=== arm $arm$i exit $? end $(date -u +%FT%T)"
  i=$((i + 1))
done
