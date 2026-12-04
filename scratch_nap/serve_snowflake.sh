#!/bin/bash
# Serve a Snowflake SFT rung for the next-action probe: the Snowflake OlympiadBench serve settings
# (scratch_snowflake/serve.sh on dml/snowflake-olympiadbench: H100x1, Reno production, 16,384 batched tokens,
# max-num-seqs 1024) with max-model-len raised from 4,096 to 24,576 for the <=20K-token prompts.
# Usage: serve_snowflake.sh <name-prefix> <model> <replicas>  -> /serve/<name-prefix>-r1..rN
cd /Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837 || exit 1
prefix=$1 model=$2 replicas=$3
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
for r in $(seq 1 "$replicas"); do
  bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run marin-serve iris "$model" --cluster marin \
    --gpu H100x1 --target-cluster cw-rno2a --priority production --vllm-source marin-fork --max-model-len 24576 \
    --dtype bfloat16 --max-num-batched-tokens 16384 --name "$prefix-r$r" --endpoint-name "/serve/$prefix-r$r" \
    --timeout-hours 6 --no-wait "--vllm-arg=--compilation-config=$COMP" "--vllm-arg=--max-num-seqs=1024" \
    2>&1 | grep -E "^  job|Error|error" &
done
wait
