#!/bin/bash
# Serve a Hugging Face (or s3://) GrugMoE checkpoint on Reno at production priority with the proven Mix25 settings.
# Usage: serve.sh <name-prefix> <model> <replicas> [gpus-per-replica] [first index]  -> /serve/<name-prefix>-rK...
# One GPU per replica serves a Snowflake rung; 8 GPUs (TP1, DP8, expert parallel) serve Snowball.
# Run from the dml/snowflake-olympiadbench worktree root (marin-serve --priority).
prefix=$1 model=$2 replicas=$3 gpus=${4:-1} first=${5:-1}
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
if [ "$gpus" = 1 ]; then
  extra=(--gpu H100x1 --max-num-batched-tokens 16384 "--vllm-arg=--max-num-seqs=1024")
else
  extra=(--gpu "H100x$gpus" --tensor-parallel-size 1 --data-parallel-size "$gpus" --max-num-batched-tokens 8192
    --cpu 64 --memory 800g --disk 1t "--vllm-arg=--enable-expert-parallel" "--vllm-arg=--max-num-seqs=256")
fi
for r in $(seq "$first" $((first + replicas - 1))); do
  bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run marin-serve iris "$model" --cluster marin \
    --target-cluster cw-rno2a --priority production --vllm-source marin-fork --max-model-len 4096 --dtype bfloat16 \
    --name "$prefix-r$r" --endpoint-name "/serve/$prefix-r$r" --timeout-hours 8 --no-wait \
    "--vllm-arg=--compilation-config=$COMP" "${extra[@]}" 2>&1 | grep -E "^  job|Error|error" &
done
wait
