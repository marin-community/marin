#!/bin/bash
# Serve the multi-node targets for AgenticBPB scoring with the layouts that worked for the next-action probe
# (scratch_nap/serve_targets.sh, tmp/mochi/serve_mochi.sh), max-model-len 65,536 and --max-logprobs at the vocabulary size (see serve.sh).
#   mochi-sft:  Mochi-SFT step-400407, one TP1/DP32/EP32 server over 4 x H100x8 in cw-us-east-02a, where its 1 TB of
#               weights live                                               -> /serve/bpb-mochi-sft-r1
#   mochi-base: Mochi base step-390251, same layout and region               -> /serve/bpb-mochi-base-r1
#   snowball:   Snowball SFT 10.05, <replicas> x (H100x8 TP1/DP8/EP8) in Reno -> /serve/bpb-snowball-sft-r1..rN
# Usage: serve_big.sh mochi-sft|mochi-base|snowball <replicas> [marin-serve overrides, e.g. --gpu GB200x4 ...]
cd "$(dirname "$0")/.." || exit 1
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
LOADER='--vllm-arg=--model-loader-extra-config={"distributed":true,"concurrency":4,"memory_limit":17179869184}'
common=(--cluster marin --gpu H100x8 --priority interactive --vllm-source marin-fork --tensor-parallel-size 1
  --max-model-len 65536 --dtype bfloat16 --cpu 64 --memory 800g --disk 1t --timeout-hours 6 --no-wait
  --tracking-category evaluation --description "AgenticBPB teacher-forced scoring server"
  "--vllm-arg=--enable-expert-parallel" "--vllm-arg=--compilation-config=$COMP" "--vllm-arg=--max-logprobs=128256")
mochi=(--target-cluster cw-us-east-02a --data-parallel-size 32 --max-num-batched-tokens 1024
  "--vllm-arg=--max-num-seqs=8" "--vllm-arg=--gpu-memory-utilization=0.95" "$LOADER")
case $1 in
mochi-sft)
  uv run marin-serve iris \
    s3://marin-us-east-02a/marin/exports/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1/ \
    "${common[@]}" "${mochi[@]}" --name bpb-mochi-sft-r1 --endpoint-name /serve/bpb-mochi-sft-r1 \
    '--vllm-arg=--tokenizer=marin-community/marin-tokenizer-tools' \
    '--vllm-arg=--tokenizer-revision=3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09' "${@:3}" 2>&1 | grep -E "^  job|Error|error"
  ;;
mochi-base)
  uv run marin-serve iris s3://marin-us-east-02a/marin/exports/mochi/step-390251/67657d4b93-cpu-20261110-a1/ \
    "${common[@]}" "${mochi[@]}" --name bpb-mochi-base-r1 --endpoint-name /serve/bpb-mochi-base-r1 \
    '--vllm-arg=--tokenizer=marin-community/marin-tokenizer' \
    '--vllm-arg=--tokenizer-revision=a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2' "${@:3}" 2>&1 | grep -E "^  job|Error|error"
  ;;
snowball)
  for r in $(seq 1 "${2:-1}"); do
    uv run marin-serve iris open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05 \
      "${common[@]}" --target-cluster "${BPB_CLUSTER:-cw-rno2a}" --data-parallel-size 8 --max-num-batched-tokens 4096 \
      --name "bpb-snowball-sft-r$r" --endpoint-name "/serve/bpb-snowball-sft-r$r" \
      '--vllm-arg=--tokenizer=marin-community/marin-tokenizer-tools' \
      '--vllm-arg=--tokenizer-revision=3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09' \
      "--vllm-arg=--max-num-seqs=16" "${@:3}" 2>&1 | grep -E "^  job|Error|error" &
  done
  wait
  ;;
grug67)
  # A 67B-A2B export (Snowball lineage) on one H100x4, TP1/DP4/EP4: serve_big.sh grug67 <job name> <model>
  # BPB_TOKENIZER / BPB_TOKENIZER_REVISION name the server tokenizer (default: the SFT tokenizer).
  uv run marin-serve iris "$3" "${common[@]}" --gpu H100x4 --target-cluster "${BPB_CLUSTER:-cw-rno2a}" \
    --data-parallel-size 4 --max-num-batched-tokens 4096 --memory 256g --disk 300g --cpu 32 \
    --name "$2" --endpoint-name "/serve/$2" \
    "--vllm-arg=--tokenizer=${BPB_TOKENIZER:-marin-community/marin-tokenizer-tools}" \
    "--vllm-arg=--tokenizer-revision=${BPB_TOKENIZER_REVISION:-3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09}" \
    "--vllm-arg=--max-num-seqs=16" "${@:4}" 2>&1 | grep -E "^  job|Error|error"
  ;;
*) echo "usage: serve_big.sh mochi-sft|mochi-base|snowball [replicas] | grug67 <job name> <model dir>"; exit 1 ;;
esac
