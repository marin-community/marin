# Runtime settings of the June 67B-A2B MI355X benchmark: RCCL, HIP, JAX and XLA. benchmark.sbatch sources this file;
# to run benchmark.py another way, source it before launching. Site-specific network settings are not here; see
# benchmark.sbatch.

# Multi-node runs need the Simple protocol: with Tree or LL a cross-node all-reduce on this stack can read a peer's
# input before it is written. benchmark.py refuses to start on more than one node without it.
export NCCL_PROTO=Simple
# RCCL warns that it runs slower without this.
export HSA_NO_SCRATCH_RECLAIM=1

# One preallocated pool fragments into out-of-memory errors after a few steps; growing the allocation does not.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

export RAGGED_DOT_IMPL=triton
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export JAX_OPTIMIZATION_LEVEL=O1
export PYTHONUNBUFFERED=1

export GPU_MAX_HW_QUEUES=8
export DEBUG_HIP_DYNAMIC_QUEUES=0
export DEBUG_HIP_IGNORE_STREAM_PRIORITY=0
export ROCPROFILER_QUEUE_INTERPOSITION=0

# Command buffers (HIP graphs) stay off: they corrupt device memory during training on this stack, and benchmark.py
# refuses to start without this flag. Deterministic ops make reruns bitwise identical, so a timing change can be told
# apart from a numerics change.
XLA_FLAGS="--xla_gpu_enable_command_buffer= --xla_gpu_deterministic_ops=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_NO_UNROLL"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_experimental_enable_collective_multi_streaming=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_experimental_parallel_collective_overlap_limit=2"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_collective_domain_assignment=scale_up_fabric"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_experimental_parallel_scale_up_collective_overlap_limit=2"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_all_reduce_combine_threshold_bytes=1073741824"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_reduce_scatter_combine_threshold_bytes=1073741824"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_all_gather_combine_threshold_bytes=1073741824"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_memory_limit_slop_factor=200"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_nccl_split_share=false"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_while_loop_sink_broadcast_constants=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_while_loop_sink_broadcast_skip_unfusible=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_dus_accumulator_zero_init_elimination=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_dus_accumulator_zero_init_shared_init=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_dynamic_slice_fusion_legacy_custom_calls=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_dynamic_slice_fusion_triton_calls=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_dynamic_slice_fusion_forward_stores=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_while_loop_duplicate_stack_elimination=true"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_execution_terminate_timeout=900s"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_device_execution_terminate_timeout=900s"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_flush_l2_cache=false"
XLA_FLAGS="$XLA_FLAGS --xla_gpu_autotune_num_timed_runs=1"
export XLA_FLAGS
