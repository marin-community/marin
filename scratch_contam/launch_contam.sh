#!/bin/bash
# Launch one contaminated ladder SFT on Reno at production priority (1 node), from the rung's 65K checkpoint.
# Usage: launch_contam.sh <size> <arm> <jax-port>   arm = tot | num25 | num50 | num75 | num100
# Run from the dml/contam-hinted worktree root; credentials come from lce_env.sh.
set -euo pipefail
size=$1 arm=$2 port=$3
case $size in
  d512) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267 ;;
  d768) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303 ;;
  *) echo "unknown size $size"; exit 1 ;;
esac
case $arm in
  tot) extra=(--leak-url s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1/leak16.jsonl --leak-tokens 5669264) ;;
  num*) p=$(python3 -c "print(int('${arm#num}') / 100)"); extra=(--number-corruption "$p") ;;
  *) echo "unknown arm $arm"; exit 1 ;;
esac
run_id="contam-${size}-${arm}"
uv run iris --cluster=marin job run --no-wait \
  --target-cluster cw-rno2a \
  --priority production \
  --cpu 1 --memory 3g \
  --max-retries 3 \
  --job-name "${run_id}-coord" \
  -e WANDB_API_KEY "$WANDB_API_KEY" \
  -e IRIS_PORT_JAX "$port" \
  -- python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft \
    --run-id "$run_id" --size "$size" --initialize-from-checkpoint "$init" --nodes 1 "${extra[@]}" \
    --version 2026.12.02 --run
