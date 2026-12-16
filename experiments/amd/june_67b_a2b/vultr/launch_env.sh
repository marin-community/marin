# Launch environment for every Snowball phase on the Vultr 2x8 MI355X cluster. Source it from a Slurm batch script
# at the checkout root, before the first srun:
#   source experiments/amd/june_67b_a2b/vultr/launch_env.sh
# It sets PY (the pinned JAX stack), the Pensando ANP network plugin and W&B paths, and sources ../launch_env.sh for
# the RCCL, XLA and JAX settings and srun_with_hang_recovery.

WORK=/work/openathena-ihodes/asartran

# Pinned stack: JAX 0.12.0 on ROCm 10.1 (the `rocm` extra). The 2x-loss and memory-corruption studies ran on it.
# jax-rocm10-plugin 0.12.1 (and 0.12.1.post1) has an exact, deterministic embedding scatter-add; it is not adopted.
PY=$WORK/rocm-extra-test/.venv/bin/python
# The venv ships its own ROCm libraries; the system ROCm 7.2 ones on the module path would shadow them.
export LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/opt/rocm' | paste -sd: -)

source experiments/amd/june_67b_a2b/launch_env.sh

# Pensando ANP RCCL net plugin (about 1.45x the all-reduce bandwidth). Only the plugin is put on the library path,
# not the rest of the system ROCm 7.2 libraries.
export NCCL_NET_PLUGIN=librccl-anp.so NCCL_IB_TC=104 NCCL_MIN_NCHANNELS=32 HSA_FORCE_FINE_GRAIN_PCIE=1 \
  NCCL_GDR_FLUSH_DISABLE=1 NCCL_GDRCOPY_ENABLE=0 NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_IGNORE_CPU_AFFINITY=1 \
  RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING=0
ANP_DIR=/tmp/$USER/anp-$SLURM_JOB_ID
srun --ntasks-per-node=1 bash -c "mkdir -p $ANP_DIR && ln -sf /opt/rocm-7.2.0/lib/librccl-anp.so $ANP_DIR/"
export LD_LIBRARY_PATH=$ANP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN} NCCL_DEBUG_SUBSYS=INIT,NET

# /home is over quota; keep W&B's files on /work.
export WANDB_API_KEY=$(cat $WORK/secrets/wandb_api_key) WANDB_ENTITY=marin-community WANDB_RESUME=allow
export WANDB_DIR=$WORK/wandb/files WANDB_CACHE_DIR=$WORK/wandb/cache WANDB_CONFIG_DIR=$WORK/wandb/config \
  WANDB_DATA_DIR=$WORK/wandb/data
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"
