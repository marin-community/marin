#!/bin/bash
# Tile-map ragged_dot block-config sweep at the 67B soak's expert GEMM shapes (32 local experts, 131,072 routed rows
# per GPU per 4-sequence microbatch) on build 642, one process per GPU, the grid split across every GPU of the job.
#   sbatch -A openathena-ihodes -N2 -w aihpc-[02,04] -t 0:50:00 -J rd-sweep -o logs/mfu_hillclimb/%x-%j.out \
#     experiments/amd/june_67b_a2b/vultr/hillclimb/ragged_sweep.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
PY=$WORK/amd-wheels-642/venv-642/bin/python
OUT=logs/mfu_hillclimb/rd-sweep-$SLURM_JOB_ID
mkdir -p "$OUT"
ROWS=${ROWS:-131072}
srun --ntasks-per-node=1 bash -c '
  n=$((SLURM_NNODES * 8))
  for g in 0 1 2 3 4 5 6 7; do
    i=$((SLURM_NODEID * 8 + g))
    HIP_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=/tmp/$USER/triton-sweep-$g MARIN_COMMIT=$(cat COMMIT) \
      '"$PY"' lib/levanter/scripts/bench/bench_ragged_dot_triton.py --sweep --shard $i/$n --rows '"$ROWS"' \
      --num-stages 1 2 3 --group-m 1 4 --warmup-seconds 0.5 --repeats 5 \
      --output '"$OUT"'/shard-$i.jsonl > '"$OUT"'/shard-$i.log 2>&1 &
  done
  wait'
echo "sweep done $(date -u +%FT%T)"
