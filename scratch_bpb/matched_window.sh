#!/bin/bash
# Matched-window AgenticBPB for the Mix25 ladder: base (4K-trained) rungs at the 65,535-token window, and the LCE and
# SFT rungs at the 4,095-token window. A server's position limit is set to the window it scores (RoPE has no table).
# Usage: matched_window.sh serve|score [name filter regex]
cd "$(dirname "$0")/.." || exit 1
export BPB_CLUSTER=${BPB_CLUSTER:-cw-us-east-02a}
BASE=s3://marin-us-east-02a/marin/exports/grug/hinted-ladder
LATER=s3://marin-us-east-08a/marin/exports/grug/hinted-ladder
# name, label, export dir, window context
MODELS="
bpb-mw-base-d512 mix25_base_d512_w65k $BASE/mix25-d512-step3930/hf-bf16 65536
bpb-mw-base-d768 mix25_base_d768_w65k $BASE/mix25-d768-step11420/hf-bf16 65536
bpb-mw-base-d1024 mix25_base_d1024_w65k $BASE/mix25-d1024-step30552/hf-bf16 65536
bpb-mw-base-d1536 mix25_base_d1536_w65k $BASE/mix25-d1536-step90767/hf-bf16 65536
bpb-mw-lce-d512 mix25_lce_d512_w4k $LATER/mix25-d512-lce65k-step5267/hf-bf16 4096
bpb-mw-lce-d768 mix25_lce_d768_w4k $LATER/mix25-d768-lce65k-step15303/hf-bf16 4096
bpb-mw-lce-d1024 mix25_lce_d1024_w4k $LATER/mix25-d1024-lce65k-step40941/hf-bf16 4096
bpb-mw-lce-d1536 mix25_lce_d1536_w4k $LATER/mix25-d1536-lce65k-step121631/hf-bf16 4096
bpb-mw-sft-d512 mix25_sft_d512_w4k $LATER/mix25-d512-sft-step5360/hf-bf16 4096
bpb-mw-sft-d768 mix25_sft_d768_w4k $LATER/mix25-d768-sft-step15574/hf-bf16 4096
bpb-mw-sft-d1024 mix25_sft_d1024_w4k $LATER/mix25-d1024-sft-step41666/hf-bf16 4096
bpb-mw-sft-d1536 mix25_sft_d1536_w4k $LATER/mix25-d1536-sft-step123784/hf-bf16 4096
"
echo "$MODELS" | grep -E "${2:-.}" | while read -r name label model context; do
  [ -z "$name" ] && continue
  if [ "$1" = serve ]; then
    if [ "$context" = 4096 ]; then
      BPB_MAX_MODEL_LEN=4097 BPB_MAX_NUM_SEQS=128 bash scratch_bpb/serve.sh "$name" "$model/" 1 \
        '--vllm-arg=--hf-overrides={"max_position_embeddings":4097,"max_seq_len":4097}' </dev/null
    else
      bash scratch_bpb/serve.sh "$name" "$model/" 1 \
        '--vllm-arg=--hf-overrides={"max_position_embeddings":65536,"max_seq_len":65536}' </dev/null
    fi
  elif [ "$context" = 4096 ]; then
    bash scratch_bpb/score.sh "$name" "$label" "$model" 4096 --served-context 4097 --concurrency 32 </dev/null
  else
    bash scratch_bpb/score.sh "$name" "$label" "$model" 65536 --concurrency 16 </dev/null
  fi
done
