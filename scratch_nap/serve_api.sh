#!/bin/bash
# Serve one of the H100-sized swebench-pro-200 models for the cross-model next-action probe: Reno, production
# priority, Marin's vLLM fork with the model's native tool-call and reasoning parsers, flags taken from the model
# config recorded in each marin-2026-11-30 run's record.json (max-model-len lowered from 131,072 to 65,536; default
# thinking kwargs are not set on the server because each request sends its own).
# Usage: serve_api.sh <muse|qwen|gemma|granite|nemotron|deepseek|snowball01>   -> /serve/nap-api-<key>
cd /Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837 || exit 1
key=$1
MM='--vllm-arg=--limit-mm-per-prompt={"image":0,"video":0}'
tools() { echo "--vllm-arg=--enable-auto-tool-choice --vllm-arg=--tool-call-parser=$1 --vllm-arg=--reasoning-parser=$2"; }
case $key in
muse) model=meta-models/Muse-Glimmer-30B
  args=(--gpu H100x2 --tensor-parallel-size 2 --memory 200g --disk 300g $(tools muse_glimmer muse_glimmer) "$MM") ;;
qwen) model=Qwen/Qwen3.8-27B
  args=(--gpu H100x2 --tensor-parallel-size 2 --memory 200g --disk 300g $(tools qwen3_coder qwen3) "$MM"
    "--vllm-arg=--gdn-prefill-backend=triton") ;;
gemma) model=google/gemma-4-31B-it
  args=(--gpu H100x4 --tensor-parallel-size 4 --memory 200g --disk 300g $(tools gemma4 gemma4) "$MM") ;;
granite) model=ibm-granite/granite-4.2-30b
  args=(--gpu H100x4 --tensor-parallel-size 4 --memory 200g --disk 300g $(tools qwen3_coder nemotron_v3)) ;;
nemotron) model=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16
  args=(--gpu H100x4 --tensor-parallel-size 4 --memory 400g --disk 500g $(tools qwen3_coder nemotron_v3) "$MM") ;;
deepseek) model=deepseek-ai/DeepSeek-V4.1-Flash-1017
  args=(--gpu H100x8 --tensor-parallel-size 8 --memory 1600g --disk 700g --cpu 64 --max-num-batched-tokens 4096
    $(tools deepseek_v41 deepseek_v41) "$MM" "--vllm-arg=--tokenizer-mode=deepseek_v41"
    '--vllm-arg=--engram-config={"cpu_offload":true}'
    '--vllm-arg=--model-loader-extra-config={"memory_limit":120000000000}') ;;  # one tensor is 98 GB; the default cap is 40 GB
snowball01) model=open-athena/Marin-Snowball-67B-A2B-v0.1
  args=(--gpu H100x4 --tensor-parallel-size 1 --data-parallel-size 4 --memory 256g --disk 300g
    --max-num-batched-tokens 7168 $(tools hermes grug) "--vllm-arg=--max-num-seqs=32"
    "--vllm-arg=--enable-expert-parallel" '--vllm-arg=--model-loader-extra-config={"distributed":true}') ;;
*) echo "unknown model key $key"; exit 1 ;;
esac
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run marin-serve iris "$model" --cluster marin \
  --target-cluster cw-rno2a --priority production --vllm-source marin-fork --max-model-len 65536 --dtype bfloat16 \
  --name "nap-api-$key" --endpoint-name "/serve/nap-api-$key" --timeout-hours 6 --no-wait \
  "--vllm-arg=--enable-prefix-caching" "${args[@]}" 2>&1 | grep -vE "^I2026|scopes|PyTorch" | tail -4
