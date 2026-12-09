#!/bin/bash
# Submit one in-cluster AgenticBPB scorer against a served prefix's replicas.
# Usage: score.sh <serve-prefix> <label> <tokenizer> <context> [extra scorer args, e.g. --limit 8 --tag .smoke]
# BPB_CLUSTER / BPB_PRIORITY override the Reno interactive default; BPB_SESSIONS the harness-rendered dev sessions.
cd "$(dirname "$0")/.." || exit 1
prefix=$1 label=$2 tokenizer=$3 context=$4
shift 4
R=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/agentic-bpb
urls=$(uv run iris --cluster marin endpoints list "/serve/$prefix" 2>/dev/null \
  | awk -v r="/serve/$prefix" 'index($1, r) == 1 {print $4}' | paste -sd, -)
echo "$label: $(tr ',' '\n' <<<"$urls" | grep -c http) replicas"
uv run iris --cluster=marin job run --no-wait --target-cluster "${BPB_CLUSTER:-cw-rno2a}" \
  --priority "${BPB_PRIORITY:-interactive}" --cpu 8 --memory 32GB --enable-extra-resources --extra cpu \
  --job-name "bpb-score-$label" --tracking-category evaluation \
  --description "AgenticBPB teacher-forced scoring client" \
  -- python -m scratch_bpb.score_vllm --label "$label" --tokenizer "$tokenizer" --context "$context" \
     --urls "$urls" --sessions "${BPB_SESSIONS:-$R/inputs/dev/sessions.jsonl.gz}" --out "$R" "$@" 2>&1 | grep -v "^I2026\|scopes" | tail -1
