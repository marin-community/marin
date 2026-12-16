#!/bin/bash
# Research: one phase of the scaled-down Snowball rehearsal (rehearsal.py) per job on one or two Vultr MI355X
# nodes (one replica per node), with AMD build 642 and the hill-climb launch environment (Marco's XLA flags, JAX_OPTIMIZATION_LEVEL=O1,
# GPU_MAX_HW_QUEUES=8, deterministic ops). Restarts the phase from its latest checkpoint up to MAX_RESTARTS times.
# PHASE is pretrain, double or cooldown; RUN_ID names the run; INIT_FROM is the source checkpoint of double and
# cooldown. Submit from the checkout root:
#   PHASE=pretrain RUN_ID=zl-P sbatch -A openathena-ihodes -N2 -w aihpc-[02,04] -t 3:30:00 -J zl-pretrain \
#     -o logs/rehearsal_stage/%x-%j.out experiments/amd/june_67b_a2b/vultr/rehearsal_stage.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
PY=$WORK/amd-wheels-642/venv-642/bin/python
CACHES_JSON=${CACHES_JSON:?set CACHES_JSON to the caches.json written by build_caches.py}
VAL=$WORK/snowball-data/validation
OUT=$WORK/rehearsal-stage/runs
LOGS=$PWD/logs/rehearsal_stage/$SLURM_JOB_ID
MAX_RESTARTS=${MAX_RESTARTS:-1}
STARTUP_TIMEOUT=1200 STARTUP_RETRIES=1 HANG_TIMEOUT=900
mkdir -p "$OUT" "$LOGS"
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
pp=$PWD
for d in "$PWD"/lib/*/src; do pp=$pp:$d; done
export PYTHONPATH=$pp
echo "commit $(cat COMMIT) nodes $SLURM_JOB_NODELIST phase $PHASE run $RUN_ID start $(date -u +%FT%T)"
attempt=0
while :; do
  echo "=== $RUN_ID attempt $attempt start $(date -u +%FT%T)"
  srun_with_hang_recovery "$LOGS/$RUN_ID.attempt$attempt" \
    $PY -m experiments.amd.june_67b_a2b.rehearsal --phase "$PHASE" --run-id "$RUN_ID" --caches-json "$CACHES_JSON" \
      --validation-root "$VAL" --output-root "$OUT" --log-dir "$LOGS/jsonlogs" --nodes "$SLURM_NNODES" \
      ${INIT_FROM:+--initialize-from "$INIT_FROM"} </dev/null
  rc=$?
  echo "=== $RUN_ID attempt $attempt exit $rc end $(date -u +%FT%T)"
  [ $rc -eq 0 ] && exit 0
  attempt=$((attempt + 1))
  [ $attempt -gt "$MAX_RESTARTS" ] && exit $rc
done
