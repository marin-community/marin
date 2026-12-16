#!/bin/bash
# Submit one serve-and-score job for a catalog model with a SWE-bench Pro 200 resolve rate.
# H100-sized models run on Reno at production priority; GB200-sized ones on cw-us-east-08a at interactive priority.
# Every model is scored with the BOS its tokenizer adds by default (none for most). Gemma, DeepSeek and Mistral get
# theirs from the chat template; pass --bos-token '<bos>' after the tag to score with it (Gemma: 0.251 against 0.238).
# Usage: serve_and_score.sh <key> [tag] [extra scorer args, e.g. --limit 8]   -> bits/ext_<key><tag>.npz
cd "$(dirname "$0")/.." || exit 1
key=$1 tag=${2:-}
shift; shift
M=experiments/evaluation/serve/models
gpu=GB200x4 cluster=cw-us-east-08a priority=interactive
reno() { gpu=$1 cluster=cw-rno2a priority=production; }
case $key in
muse) yaml=$M/meta-models/Muse-Glimmer-30B.yaml; reno H100x2 ;;
qwen) yaml=$M/Qwen/Qwen3.8-27B.yaml; reno H100x2 ;;
gemma) yaml=$M/google/gemma-4-31B-it.yaml; reno H100x4 ;;
granite) yaml=$M/ibm-granite/granite-4.2-30b.yaml; reno H100x4 ;;
nemotron) yaml=$M/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.yaml; reno H100x4 ;;
snowball01) yaml=$M/open-athena/Marin-Snowball-67B-A2B-v0.1.yaml; reno H100x4 ;;
deepseek) yaml=$M/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml; reno H100x8 ;;
glm) yaml=$M/zai-org/GLM-5.3-Flash.yaml ;;
command) yaml=$M/CohereLabs/command-a-plus-05-2026-bf16.yaml ;;
inkling) yaml=$M/thinkingmachines/Inkling-2-Small.yaml ;;
beam) yaml=$M/reflection/Beam-1.0-501B-A23B-NVFP4.yaml ;;
mistral) yaml=$M/mistralai/Mistral-Large-4-1T-A52B.yaml ;;
k2) yaml=$M/IFM/K2-Horizon-375B-A23B.yaml ;;
trinity) yaml=$M/arcee-ai/Trinity-Large-Thinking.yaml ;;
*) echo "unknown model key $key"; exit 1 ;;
esac
R=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/agentic-bpb
uv run iris --cluster=marin job run --no-wait --target-cluster "$cluster" --priority "$priority" \
  --cpu 8 --memory 32GB --enable-extra-resources --extra cpu --job-name "bpb-ext-$key${tag//./-}" \
  --tracking-category evaluation --description "AgenticBPB serve-and-score for a catalog model" \
  --secret-behavior isolate --secret-ref secret/tasks/users/me/hf \
  -- python -m scratch_bpb.serve_and_score --model-config "$yaml" --gpu "$gpu" --target-cluster "$cluster" \
     --priority "$priority" --label "ext_$key" --sessions "$R/inputs/dev/sessions.jsonl.gz" --out "$R" \
     --tag "$tag" "$@" 2>&1 | grep -v "^I2026\|scopes" | tail -2
