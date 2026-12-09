#!/bin/bash
# Serve or score the contamination SFT exports listed in contam_models.tsv (job prefix, label, HF export dir,
# context): number-corruption (num25-num100) and train-on-test (tot1x-tot16x) arms and clean seed replicates on the
# Mix25 (m25) ladder, and the 10%-budget arms on the Snowflake (sf) ladder.
# Usage: contam.sh serve | contam.sh score [name filter regex]
cd "$(dirname "$0")/.." || exit 1
mode=$1 filter=${2:-.}
while IFS=$'\t' read -r name label model context; do
  [[ $name =~ $filter ]] || continue
  case $mode in
  serve) bash scratch_bpb/serve.sh "$name" "$model/" 1 & ;;
  score) bash scratch_bpb/score.sh "$name-r" "$label" "$model" "$context" --concurrency 16 ;;
  *) echo "usage: contam.sh serve|score [filter]"; exit 1 ;;
  esac
done <scratch_bpb/contam_models.tsv
wait
