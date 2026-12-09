#!/bin/bash
# Serve or score the marin#12857 pivot-data SFT ablation exports listed in ablation_models.tsv
# (job prefix, label, HF export dir, context): control = the 10.05 SFT mix, pivot50 = half the sequences replaced
# by pivot teacher trajectories; three seeds per arm on the Snowflake (sf) and Mix25 (m25) ladders.
# Usage: ablation.sh serve | ablation.sh score [name filter regex]
cd "$(dirname "$0")/.." || exit 1
mode=$1 filter=${2:-.}
while IFS=$'\t' read -r name label model context; do
  [[ $name =~ $filter ]] || continue
  case $mode in
  serve) bash scratch_bpb/serve.sh "$name" "$model/" 1 & ;;
  score) bash scratch_bpb/score.sh "$name" "$label" "$model" "$context" --concurrency 16 ;;
  *) echo "usage: ablation.sh serve|score [filter]"; exit 1 ;;
  esac
done <scratch_bpb/ablation_models.tsv
wait
