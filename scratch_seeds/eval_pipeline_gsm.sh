#!/bin/bash
# From a submitted CPU export to finished hinted OlympiadBench and GSM8K runs on the same servers: wait for the
# export, verify it and add the tokenizer, serve on Reno, sample OlympiadBench completion prompts then chat H=0
# (each with a .fill pass for skipped prompts), then hinted GSM8K, cancel the servers, and print the OlympiadBench
# comparison against a reference label. Adapted from tmp/lce25/eval_pipeline2.sh. Run from this worktree root.
# Usage: eval_pipeline_gsm.sh <export name> <step> <serve prefix> <olymp label> <olymp out prefix> <reference label> <gsm8k label> [replicas]
set -u
name=$1 step=$2 prefix=$3 label=$4 out=$5 ref=$6 glabel=$7 n=${8:-8}
L=/Users/dml/.claude/jobs/d6afba72/tmp
tok=$L/lce25/sft_tok
st=$L/lce25/job_state.sh
REQ=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz
wait_job() { while true; do s=$(bash "$st" "$1"); case "$s" in succeeded|failed|killed) echo "$s"; return;; esac; sleep 60; done; }
skipped() { uv run iris --cluster=marin job logs "$1" --tail --max-lines 20000 2>/dev/null | grep -c "skipped"; }
fill() {  # label requests: resample OlympiadBench prompts the sampler skipped, once
  local k
  k=$(skipped "/dml/hinted-olymp-sample-$1"); echo "sampler $1 skipped $k prompts"
  [ "$k" -gt 0 ] || return 0
  bash $L/lce25/sample.sh "$prefix" "$1" "$2" "$out" .fill "$out/$1.csv" 2>&1 | grep -v "^I2026"
  echo "fill $1: $(wait_job "/dml/hinted-olymp-sample-$1.fill")"
}
s=$(wait_job "/dml/hinted-export-$name"); echo "export $name: $s"; [ "$s" = succeeded ] || exit 1
bash $L/with_cw_env.sh uv run python $L/lce25/verify_export.py "scratch_olymp/export_$name.yaml" "$tok" 2>&1 | grep "^{" | tail -1
path=s3://marin-us-east-08a/marin/exports/grug/hinted-ladder/$name-step$step/hf-bf16/
bash $L/lce25/serve.sh "$prefix" "$path" "$n" >/dev/null 2>&1
for _ in $(seq 1 60); do
  k=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null | grep -c "/serve/$prefix-r")
  [ "$k" -ge "$n" ] && break; sleep 45
done
echo "endpoints: $k"
bash $L/lce25/sample.sh "$prefix" "$label" "$REQ" "$out" "" 2>&1 | grep -v "^I2026"
echo "sampler $label: $(wait_job "/dml/hinted-olymp-sample-$label")"
fill "$label" "$REQ"
bash $L/lce25/sample.sh "$prefix" "${label}_chat" scratch_olymp/mochi_chat.json.gz "$out" "" 2>&1 | grep -v "^I2026"
echo "sampler ${label}_chat: $(wait_job "/dml/hinted-olymp-sample-${label}_chat")"
fill "${label}_chat" scratch_olymp/mochi_chat.json.gz
bash scratch_seeds/gsm8k_sample.sh "$prefix" "$glabel" "" 2>&1 | grep -v "^I2026"
echo "gsm8k $glabel: $(wait_job "/dml/gsm8k-contam-sample-$glabel")"
for r in $(seq 1 "$n"); do uv run iris --cluster=marin job cancel "/dml/$prefix-r$r" >/dev/null 2>&1; done
echo "servers cancelled: $prefix"
bash $L/with_cw_env.sh uv run python -m scratch_olymp.compare "$ref" "$out/$label" --levels 0.2,0.5,0.8,1 2>&1 | grep -v "^I2026"
bash $L/with_cw_env.sh uv run python -m scratch_olymp.chat_summary "$out/${label}_chat" 2>&1 | grep -v "^I2026"
echo "pipeline done: $label"
