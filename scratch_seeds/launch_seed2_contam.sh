#!/bin/bash
# Second seed of one contamination arm: the same config as scratch_contam/launch_contam.sh on dml/contam-hinted,
# with the SFT data order reseeded (--data-seed 1) and, for corruption arms, a new corruption seed (1).
# Usage: launch_seed2_contam.sh <size> <arm> <jax-port>   arm = tot | tot1x | tot4x | poison16x | num25..num100
set -euo pipefail
size=$1 arm=$2 port=$3
L=s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1
case $size in
  d512) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267 ;;
  d768) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303 ;;
  d1024) init=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941 ;;
  *) echo "unknown size $size"; exit 1 ;;
esac
case $arm in
  tot) extra=(--leak-url $L/leak16.jsonl --leak-tokens 5669264) ;;
  tot1x) extra=(--leak-url $L/leak1.jsonl --leak-tokens 393216) ;;
  tot4x) extra=(--leak-url $L/leak4.jsonl --leak-tokens 1417316) ;;
  poison16x) extra=(--leak-url $L/poison16.jsonl --leak-tokens 5678016) ;;
  num*) p=$(python3 -c "print(int('${arm#num}') / 100)"); extra=(--number-corruption "$p" --corruption-seed 1) ;;
  *) echo "unknown arm $arm"; exit 1 ;;
esac
case $size in d512|d768) layout=(--nodes 1) ;; *) layout=(--nodes 4 --context-axis-size 4) ;; esac
run_id="seed2-contam-${size}-${arm}"
uv run iris --cluster=marin job run --no-wait \
  --target-cluster cw-rno2a \
  --priority production \
  --cpu 1 --memory 3g \
  --max-retries 3 \
  --job-name "${run_id}-coord" \
  -e WANDB_API_KEY "$WANDB_API_KEY" \
  -e IRIS_PORT_JAX "$port" \
  -- python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft \
    --run-id "$run_id" --size "$size" --initialize-from-checkpoint "$init" "${layout[@]}" "${extra[@]}" \
    --data-seed 1 --version 2026.12.02 --run
