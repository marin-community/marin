#!/bin/bash
# Launch one clean ladder SFT seed replicate on Reno at production priority: same recipe, checkpoint and layout as
# the clean SFTs, with only the data order reseeded (--data-seed). Usage: launch_seed.sh <size> <seed> <jax-port>
# Run from this branch's worktree root; credentials come from lce_env.sh.
set -euo pipefail
size=$1 seed=$2 port=$3
case $size in
  d512) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267 ;;
  d768) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303 ;;
  d1024) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941 ;;
  *) echo "unknown size $size"; exit 1 ;;
esac
case $size in d512|d768) layout=(--nodes 1) ;; *) layout=(--nodes 4 --context-axis-size 4) ;; esac
run_id="seed-${size}-s${seed}"
uv run iris --cluster=marin job run --no-wait \
  --target-cluster cw-rno2a \
  --priority production \
  --cpu 1 --memory 3g \
  --max-retries 3 \
  --job-name "${run_id}-coord" \
  -e WANDB_API_KEY "$WANDB_API_KEY" \
  -e IRIS_PORT_JAX "$port" \
  -- python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft \
    --run-id "$run_id" --size "$size" --initialize-from-checkpoint "$init" "${layout[@]}" \
    --data-seed "$seed" --version 2026.12.02 --run
