#!/bin/bash
# Research: run proxy arms of the MuonH optimizer sweep (optimizer_sweep.py) one after another on one MI355X node,
# with AMD build 642 and the hill-climb launch environment (Marco's XLA flags, JAX_OPTIMIZATION_LEVEL=O1,
# GPU_MAX_HW_QUEUES=8, deterministic ops, one per-fusion autotune cache per job).
# ARMS_FILE has one arm per line: a name, then optimizer_sweep.py arguments (no --run-id, --data-root or --log-dir);
# blank lines and lines starting with # are skipped. Submit from the checkout root:
#   ARMS_FILE=path/arms.txt sbatch -A openathena-ihodes -N1 -w aihpc-02 -t 2:00:00 -J opt-sweep \
#     -o logs/opt_sweep/%x-%j.out experiments/amd/snowball_ladder/optimizer_sweep.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
PY=$WORK/amd-wheels-642/venv-642/bin/python
DATA=$WORK/snowball-data/snowball_v2
OUT=$WORK/opt-sweep/$SLURM_JOB_ID
LOGS=$PWD/logs/opt_sweep/$SLURM_JOB_ID
STARTUP_TIMEOUT=1200 STARTUP_RETRIES=1 HANG_TIMEOUT=600
mkdir -p "$OUT/autotune" "$LOGS"
cp "$ARMS_FILE" "$LOGS/arms.txt"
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
--xla_gpu_autotune_num_timed_runs=1 \
--xla_gpu_per_fusion_autotune_cache_dir=$OUT/autotune"
export JAX_OPTIMIZATION_LEVEL=O1 GPU_MAX_HW_QUEUES=8 DEBUG_HIP_DYNAMIC_QUEUES=0 DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 \
  ROCPROFILER_QUEUE_INTERPOSITION=0
pp=$PWD
for d in "$PWD"/lib/*/src; do pp=$pp:$d; done
export PYTHONPATH=$pp
echo "commit $(cat COMMIT) node $SLURM_JOB_NODELIST start $(date -u +%FT%T)"
while read -r arm args; do
  case "$arm" in '' | '#'*) continue ;; esac
  run_id=amd_optsweep_${arm}_$SLURM_JOB_ID
  export HANG_ALERT_WANDB=marin-community/marin_moe/$run_id
  echo "=== arm $arm run $run_id args [$args] start $(date -u +%FT%T)"
  # shellcheck disable=SC2086
  srun_with_hang_recovery "$LOGS/$arm" \
    $PY -m experiments.amd.snowball_ladder.optimizer_sweep --run-id "$run_id" --data-root "$DATA" \
      --log-dir "$LOGS/jsonlogs-$arm" $args </dev/null
  echo "=== arm $arm exit $? end $(date -u +%FT%T)"
done <"$LOGS/arms.txt"
echo "done $(date -u +%FT%T)"
