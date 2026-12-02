#!/bin/bash
# eval_pipeline2.sh for the contamination runs, with two changes: it reuses servers already submitted for this
# prefix (so a pipeline can be resumed), and it waits without a time limit for all 8 endpoints (Reno's Kueue can
# gate servers for hours when capacity is full) instead of sampling on whatever is up after 45 minutes.
# Usage: contam_eval.sh <export name> <step> <tokenizer dir> <serve prefix> <label> <out prefix> <reference label> [chat]
set -u
name=$1 step=$2 tok=$3 prefix=$4 label=$5 out=$6 ref=$7 chat=${8:-}
L=/Users/dml/.claude/jobs/d6afba72/tmp
st=$L/lce25/job_state.sh
REQ=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz
wait_job() { while true; do s=$(bash "$st" "$1"); case "$s" in succeeded|failed|killed) echo "$s"; return;; esac; sleep 60; done; }
fill() {
  local n
  n=$(uv run iris --cluster=marin job logs "/dml/hinted-olymp-sample-$1" --tail --max-lines 20000 2>/dev/null | grep -c "skipped")
  echo "sampler $1 skipped $n prompts"
  [ "$n" -gt 0 ] || return 0
  bash $L/lce25/sample.sh "$prefix" "$1" "$2" "$out" .fill "$out/$1.csv" 2>&1 | grep -v "^I2026"
  echo "fill $1: $(wait_job "/dml/hinted-olymp-sample-$1.fill")"
}
sample_done() { [ "$(bash "$st" "/dml/hinted-olymp-sample-$1")" = succeeded ]; }
s=$(wait_job "/dml/hinted-export-$name"); echo "export $name: $s"; [ "$s" = succeeded ] || exit 1
bash $L/with_cw_env.sh uv run python $L/lce25/verify_export.py "scratch_olymp/export_$name.yaml" "$tok" 2>&1 | grep "^{" | tail -1
path=s3://marin-us-east-08a/marin/exports/grug/hinted-ladder/$name-step$step/hf-bf16/
r1=$(bash "$st" "/dml/$prefix-r1")
if [ "$r1" = running ] || [ "$r1" = pending ]; then echo "reusing servers $prefix"; else bash $L/lce25/serve.sh "$prefix" "$path" 8 >/dev/null 2>&1; fi
i=0
while true; do
  n=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null | grep -c "/serve/$prefix-r")
  [ "$n" -ge 8 ] && break
  i=$((i + 1)); [ $((i % 13)) -eq 0 ] && echo "waiting for endpoints: $n/8"
  sleep 45
done
echo "endpoints: $n"
if ! sample_done "$label"; then
  bash $L/lce25/sample.sh "$prefix" "$label" "$REQ" "$out" "" 2>&1 | grep -v "^I2026"
  s=$(wait_job "/dml/hinted-olymp-sample-$label"); echo "sampler $label: $s"
fi
fill "$label" "$REQ"
if [ -n "$chat" ] && ! sample_done "${label}_chat"; then
  bash $L/lce25/sample.sh "$prefix" "${label}_chat" scratch_olymp/mochi_chat.json.gz "$out" "" 2>&1 | grep -v "^I2026"
  s=$(wait_job "/dml/hinted-olymp-sample-${label}_chat"); echo "sampler ${label}_chat: $s"
  fill "${label}_chat" scratch_olymp/mochi_chat.json.gz
fi
for r in $(seq 1 8); do uv run iris --cluster=marin job cancel "/dml/$prefix-r$r" >/dev/null 2>&1; done
echo "servers cancelled: $prefix"
bash $L/with_cw_env.sh uv run python -m scratch_olymp.compare "$ref" "$out/$label" --levels 0.2,0.5,0.8,1 2>&1 | grep -v "^I2026"
[ -n "$chat" ] && bash $L/with_cw_env.sh uv run python -m scratch_olymp.chat_summary "$out/${label}_chat" 2>&1 | grep -v "^I2026"
echo "pipeline done: $label"
