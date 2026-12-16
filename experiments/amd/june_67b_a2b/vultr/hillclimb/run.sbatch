#!/bin/bash
# MFU hill-climb A/B of the June 67B-A2B soak step on the 2-node Vultr MI355X cluster with AMD build 642
# (jax 0.12.2.dev20261201), deterministic ops in every arm. ARMS_FILE defines one bash function arm_<name> per arm;
# ORDER lists the arms to run, in order. Each arm is a fresh STEPS-step run from seed 0 with no saves or evals, so
# all arms see the same batches and their losses can be compared step by step.
#
# An arm function may set:
#   ARM_CODE   checkout to run from (default: the submit directory)
#   ARM_FLAGS  "marco" (default: launch_env.sh plus the 23 AMD-fork XLA flags and HIP env) or "base"
#   ARM_XLA    extra XLA flags appended last
#   ARM_ARGS   extra soak.py arguments (default microbatches: 16)
# With SHARED_AUTOTUNE=1 every arm reads and writes one per-fusion autotune cache in the job's output directory, so
# fusions that two arms share get the same kernels and the arms differ only in what the arm changes.
# and export any other environment variable; every arm starts from the same environment.
# Submit from the checkout root:
#   ARMS_FILE=experiments/amd/june_67b_a2b/vultr/hillclimb/arms.sh ORDER="best mb8" STEPS=15 \
#     sbatch -A openathena-ihodes -N2 -w aihpc-[02,04] -t 1:10:00 -J mfu-hc \
#     -o logs/mfu_hillclimb/%x-%j.out experiments/amd/june_67b_a2b/vultr/hillclimb/run.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
SUBMIT_DIR=$PWD
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
PY=$WORK/amd-wheels-642/venv-642/bin/python
CACHES_JSON=${CACHES_JSON:?set CACHES_JSON to the caches.json written by build_caches.py}
VAL=$WORK/snowball-data/validation
OUT=$WORK/mfu-hillclimb/$SLURM_JOB_ID
STEPS=${STEPS:-15}
LOGS=$SUBMIT_DIR/logs/mfu_hillclimb/$SLURM_JOB_ID
STARTUP_TIMEOUT=1500 STARTUP_RETRIES=1 HANG_TIMEOUT=900
mkdir -p "$OUT" "$LOGS"
cp "$ARMS_FILE" "$LOGS/arms.sh"
BASE_XLA_FLAGS="$XLA_FLAGS --xla_gpu_deterministic_ops=true"
MARCO_XLA_FLAGS="--xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_NO_UNROLL \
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
MARCO_ENV="JAX_OPTIMIZATION_LEVEL=O1 GPU_MAX_HW_QUEUES=8 DEBUG_HIP_DYNAMIC_QUEUES=0 DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 \
ROCPROFILER_QUEUE_INTERPOSITION=0"
echo "nodes $SLURM_JOB_NODELIST order $ORDER steps $STEPS start $(date -u +%FT%T)"
$PY -c "import jax, jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__)"
i=0
for arm in $ORDER; do
  (
    source "$LOGS/arms.sh"
    ARM_CODE=$SUBMIT_DIR ARM_FLAGS=marco ARM_XLA= ARM_ARGS=
    "arm_$arm"
    if [ "${SHARED_AUTOTUNE:-0}" = 1 ]; then
      mkdir -p "$OUT/autotune"
      ARM_XLA="--xla_gpu_per_fusion_autotune_cache_dir=$OUT/autotune $ARM_XLA"
    fi
    if [ "$ARM_FLAGS" = marco ]; then
      export XLA_FLAGS="$BASE_XLA_FLAGS $MARCO_XLA_FLAGS $ARM_XLA"
      export $MARCO_ENV
    else
      export XLA_FLAGS="$BASE_XLA_FLAGS $ARM_XLA"
    fi
    cd "$ARM_CODE" || exit 1
    pp=$PWD
    for d in "$PWD"/lib/*/src; do pp=$pp:$d; done
    export PYTHONPATH=$pp
    run_id=amd_mi355x_mfu_hc_${arm}${i}_$SLURM_JOB_ID
    export HANG_ALERT_WANDB=marin-community/marin_moe/$run_id
    echo "=== arm $arm$i run $run_id code $ARM_CODE ($(cat COMMIT 2>/dev/null)) args [$ARM_ARGS] start $(date -u +%FT%T)"
    env | grep -E '^XLA_FLAGS|^JAX_|^GPU_MAX|^DEBUG_HIP|^ROCPROF|^NCCL_PROTO|^NCCL_ALGO|^HILLCLIMB|^RAGGED' | sort
    srun_with_hang_recovery "$LOGS/$arm$i" \
      $PY -m experiments.amd.june_67b_a2b.soak --run-id "$run_id" --steps "$STEPS" --horizon-steps 5600 \
        --checkpoint-minutes 100000 --milestone-every 100000 --eval-every 100000 --caches-json "$CACHES_JSON" \
        --validation-root "$VAL" --output-root "$OUT/$arm$i" --log-dir "$LOGS/jsonlogs-$arm$i" --microbatches 16 \
        --benchmark $ARM_ARGS
    echo "=== arm $arm$i exit $? end $(date -u +%FT%T)"
  )
  i=$((i + 1))
done
