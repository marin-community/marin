#!/bin/bash
# Serve one single-H100 GrugMoE model for AgenticBPB scoring at interactive priority (the hub caps this user at
# interactive since the control-plane migration; production is refused) with Marin's vLLM fork and PIECEWISE CUDA
# graphs. max-model-len is the harness's 65,536-token window. --max-logprobs is raised to the vocabulary size so the
# scorer can read the last token of a full window from the generated position (see score_vllm.py).
# Usage: serve.sh <name-prefix> <model: s3 hf dir or HF repo> <replicas> [marin-serve overrides]
#   -> jobs <name-prefix>-rN, endpoints /serve/<name-prefix>-r1..rN
# BPB_CLUSTER picks the peer (default cw-rno2a); BPB_PRIORITY, BPB_MAX_MODEL_LEN (a 4K-context model is served at
# 4096) and BPB_MAX_NUM_SEQS override the defaults.
cd "$(dirname "$0")/.." || exit 1
prefix=$1 model=$2 replicas=$3
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
for r in $(seq 1 "$replicas"); do
  uv run marin-serve iris "$model" --cluster marin --gpu H100x1 --target-cluster "${BPB_CLUSTER:-cw-rno2a}" \
    --priority "${BPB_PRIORITY:-interactive}" --vllm-source marin-fork --max-model-len "${BPB_MAX_MODEL_LEN:-65536}" --dtype bfloat16 \
    --max-num-batched-tokens 8192 --name "$prefix-r$r" --endpoint-name "/serve/$prefix-r$r" --timeout-hours 4 \
    --no-wait --tracking-category evaluation --description "AgenticBPB teacher-forced scoring server" \
    "--vllm-arg=--compilation-config=$COMP" "--vllm-arg=--max-num-seqs=${BPB_MAX_NUM_SEQS:-16}" "--vllm-arg=--max-logprobs=128256" \
    "${@:4}" 2>&1 | grep -E "^  job|Error|error" &
done
wait
