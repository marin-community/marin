#!/bin/bash
# Serve the next-action target models on 32 H100s in cw-us-east-02a at interactive priority, max-model-len 24576
# (prompts <= 20K tokens plus <= 4,096 reply tokens). Prompts are rendered client-side; Mochi gets the SFT template only
# because its export has no tokenizer files for marin-serve to read one from.
#   mochi:    Mochi-SFT step-400407, one TP1/DP32/EP32 server over 4 x H100x8 -> /serve/nap-mochi-sft-r1
#   snowball: Snowball SFT (open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05), 4 x (H100x8 TP1/DP8/EP8)
#             -> /serve/nap-snowball-sft-r1..r4
cd /Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837 || exit 1
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
TOK=('--vllm-arg=--tokenizer=marin-community/marin-tokenizer-tools' '--vllm-arg=--tokenizer-revision=3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09')
common=(--cluster marin --gpu H100x8 --target-cluster cw-us-east-02a --priority interactive --vllm-source marin-fork
  --tensor-parallel-size 1 --max-model-len 24576 --dtype bfloat16 --cpu 64 --memory 800g --disk 1t --timeout-hours 6
  --no-wait "--vllm-arg=--enable-expert-parallel" "--vllm-arg=--compilation-config=$COMP")
case $1 in
mochi)
  bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run marin-serve iris \
    s3://marin-us-east-02a/marin/exports/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1/ \
    "${common[@]}" --data-parallel-size 32 --max-num-batched-tokens 1024 \
    --name nap-mochi-sft-r1 --endpoint-name /serve/nap-mochi-sft-r1 "${TOK[@]}" \
    --chat-template /Users/dml/.claude/jobs/d6afba72/tmp/nap/sfttok/chat_template.jinja \
    "--vllm-arg=--max-num-seqs=16" "--vllm-arg=--gpu-memory-utilization=0.95" \
    '--vllm-arg=--model-loader-extra-config={"distributed":true,"concurrency":4,"memory_limit":17179869184}' \
    2>&1 | grep -E "^  job|Error|error"
  ;;
snowball)
  for r in 1 2 3 4; do
    bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run marin-serve iris \
      open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05 \
      "${common[@]}" --data-parallel-size 8 --max-num-batched-tokens 4096 \
      --name "nap-snowball-sft-r$r" --endpoint-name "/serve/nap-snowball-sft-r$r" "${TOK[@]}" \
      "--vllm-arg=--max-num-seqs=64" 2>&1 | grep -E "^  job|Error|error" &
  done
  wait
  ;;
*) echo "usage: serve_targets.sh mochi|snowball"; exit 1 ;;
esac
