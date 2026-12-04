#!/bin/bash
# June 67B-A2B training-step benchmark on MI355X nodes with 8 GPUs each, on synthetic tokens (see README.md).
#
# Submit from the repository root, passing your own account, partition, node count, time limit and paths:
#   sbatch -A <account> -p <partition> -N 2 -t 0:45:00 -o <output dir>/%x-%j.out \
#     experiments/amd/june_67b_a2b/amd_benchmark/benchmark.sbatch <venv python> <output dir>
#
# Arguments:
#   <venv python>  the Python of the venv built as README.md describes, e.g. /path/to/venv/bin/python
#   <output dir>   a directory on a file system every node can reach; the run writes its logs there
# Optional environment variables:
#   STEPS                 training steps (default 15; steps 3 onwards are timed)
#   RCCL_NET_PLUGIN_LIB   path to an RCCL network plugin library on the nodes (site-specific; see below)
#SBATCH --job-name=june67b-benchmark
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
set -euo pipefail
PY=${1:?usage: benchmark.sbatch <venv python> <output dir>}
OUT=${2:?usage: benchmark.sbatch <venv python> <output dir>}
STEPS=${STEPS:-15}
cd "$SLURM_SUBMIT_DIR"
mkdir -p "$OUT"
RUN_ID=june67b-mi355x-benchmark-$SLURM_JOB_ID

source experiments/amd/june_67b_a2b/amd_benchmark/env.sh
# All processes share one per-fusion autotune cache, created fresh for each job, so the replicas pick the same kernels.
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_per_fusion_autotune_cache_dir=$OUT/autotune-$SLURM_JOB_ID"
export TRITON_CACHE_DIR=/tmp/$USER/triton-$SLURM_JOB_ID XDG_CACHE_HOME=/tmp/$USER/xdg-$SLURM_JOB_ID

pp=$PWD
for d in "$PWD"/lib/*/src; do pp=$pp:$d; done
export PYTHONPATH=$pp
# The venv ships its own ROCm libraries; a system ROCm on the library path would shadow them.
export LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/opt/rocm' | paste -sd: - || true)
ulimit -n "$(ulimit -Hn)"

# Site-specific: the inter-node network. The reference numbers in README.md used the AMD Pensando ANP RCCL plugin
# over RoCE with the settings below. Set RCCL_NET_PLUGIN_LIB to the plugin library on your nodes, and adjust or drop
# NCCL_IB_TC and the other NCCL_* settings for your fabric. Only the plugin itself is put on the library path.
if [ -n "${RCCL_NET_PLUGIN_LIB:-}" ]; then
  plugin_dir=/tmp/$USER/rccl-net-plugin-$SLURM_JOB_ID
  srun --ntasks-per-node=1 bash -c "mkdir -p $plugin_dir && ln -sf $RCCL_NET_PLUGIN_LIB $plugin_dir/"
  export LD_LIBRARY_PATH=$plugin_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export NCCL_NET_PLUGIN=$(basename "$RCCL_NET_PLUGIN_LIB")
  export NCCL_IB_TC=104 NCCL_MIN_NCHANNELS=32 HSA_FORCE_FINE_GRAIN_PCIE=1 NCCL_GDR_FLUSH_DISABLE=1 \
    NCCL_GDRCOPY_ENABLE=0 NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_IGNORE_CPU_AFFINITY=1 \
    RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING=0
fi
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

echo "nodes $SLURM_JOB_NODELIST steps $STEPS run $RUN_ID start $(date -u +%FT%T)"
"$PY" -c "import jax, jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__)"
srun --ntasks-per-node=1 --gpus-per-node=8 --kill-on-bad-exit=1 --output="$OUT/$RUN_ID-%t.log" \
  "$PY" -m experiments.amd.june_67b_a2b.amd_benchmark.benchmark --steps "$STEPS" --run-id "$RUN_ID" --log-dir "$OUT"
echo "end $(date -u +%FT%T)"
grep -h "median step over steps\|peak" "$OUT/$RUN_ID-0.log" || true
