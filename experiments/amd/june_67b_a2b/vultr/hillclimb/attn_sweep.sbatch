#!/bin/bash
# Pallas-Triton flash-attention tile sweep at the 67B soak's per-GPU attention shape (4 sequences of 8,192 tokens,
# 20 query heads, 5 KV heads, head_dim 128; window-2048 and causal masks) on build 642. One process per GPU; the
# (kernel, mask, block_q) tasks are split across the job's nodes, at most 8 at a time per node.
#   sbatch -A openathena-ihodes -N2 -w aihpc-[02,04] -t 0:40:00 -J attn-sweep -o logs/mfu_hillclimb/%x-%j.out \
#     experiments/amd/june_67b_a2b/vultr/hillclimb/attn_sweep.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
export PY=$WORK/amd-wheels-642/venv-642/bin/python OUT=logs/mfu_hillclimb/attn-sweep-$SLURM_JOB_ID
mkdir -p "$OUT"
srun --ntasks-per-node=1 bash -c '
  i=0
  for part in fwd dq dkv; do
    for mask in window causal; do
      if [ $part = dkv ]; then bqs="32 64 128"; else bqs="64 128 256"; fi
      for bq in $bqs; do
        [ $((i % SLURM_NNODES)) = $SLURM_NODEID ] && echo "$part $mask $bq"
        i=$((i + 1))
      done
    done
  done > /tmp/$USER-attn-tasks-$SLURM_JOB_ID
  n=0
  while read part mask bq; do
    g=$((n % 8))
    HIP_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=/tmp/$USER/triton-attn-$g $PY lib/levanter/scripts/bench/bench_grug_attention_amd.py \
      --sweep --sweep-part $part --masks $mask --block-q $bq --num-stages 1 2 3 --batch 4 --seq-len 8192 \
      > $OUT/$part-$mask-$bq.log 2>&1 &
    n=$((n + 1))
    [ $((n % 8)) = 0 ] && wait
  done < /tmp/$USER-attn-tasks-$SLURM_JOB_ID
  wait'
echo "sweep done $(date -u +%FT%T)"
