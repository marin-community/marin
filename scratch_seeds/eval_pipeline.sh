#!/bin/bash
# From a submitted CPU export to a finished hinted-OlympiadBench run: wait for the export, verify it and add the
# tokenizer, serve on Reno, sample completion prompts then chat H=0 (each with a .fill pass for skipped prompts),
# cancel the servers, and print the comparison against a reference label. Adapted from tmp/lce25/eval_pipeline2.sh.
# Safe to rerun: servers and samplers whose jobs already exist are not resubmitted, only awaited.
# Run from this worktree root.
# Usage: eval_pipeline.sh <export name> <step> <serve prefix> <label> <out prefix> <reference label> [replicas]
set -u
name=$1 step=$2 prefix=$3 label=$4 out=$5 ref=$6 n=${7:-8}
L=/Users/dml/.claude/jobs/d6afba72/tmp
tok=$L/lce25/sft_tok
st=$L/lce25/job_state.sh
REQ=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz
wait_job() { while true; do s=$(bash "$st" "$1"); case "$s" in succeeded|failed|killed) echo "$s"; return;; esac; sleep 60; done; }
exists() { [ -n "$(bash "$st" "$1")" ]; }
sample() {  # label requests [tag excl]: submit unless the sampler job already exists, then wait for it.
  # A sampler that failed (e.g. replicas not yet answering) is retried once under a .r2 tag after 5 minutes,
  # excluding the rows the failed attempt wrote.
  local job=/dml/hinted-olymp-sample-$1${3:-} s
  exists "$job" || bash $L/lce25/sample.sh "$prefix" "$1" "$2" "$out" "${3:-}" ${4:-} 2>&1 | grep -v "^I2026"
  s=$(wait_job "$job"); echo "sampler $1${3:-}: $s"
  [ "$s" = succeeded ] || [ -n "${3:-}" ] && return 0
  sleep 300
  local excl=""
  bash $L/with_cw_env.sh uv run python -m rigging.fsutil.cli ls "$out/$1.csv" >/dev/null 2>&1 && excl="$out/$1.csv"
  exists "$job.r2" || bash $L/lce25/sample.sh "$prefix" "$1" "$2" "$out" .r2 $excl 2>&1 | grep -v "^I2026"
  echo "sampler $1.r2: $(wait_job "$job.r2")"
}
fill() {  # label requests: resample the prompts the sampler skipped, once
  local k
  k=$(uv run iris --cluster=marin job logs "/dml/hinted-olymp-sample-$1" --tail --max-lines 20000 2>/dev/null | grep -c "skipped")
  echo "sampler $1 skipped $k prompts"
  [ "$k" -gt 0 ] || return 0
  sample "$1" "$2" .fill "$out/$1.csv"
}
s=$(wait_job "/dml/hinted-export-$name"); echo "export $name: $s"; [ "$s" = succeeded ] || exit 1
bash $L/with_cw_env.sh uv run python $L/lce25/verify_export.py "scratch_olymp/export_$name.yaml" "$tok" 2>&1 | grep "^{" | tail -1
if [ "$(bash "$st" "/dml/hinted-olymp-sample-${label}_chat")" != succeeded ]; then
  path=s3://marin-us-east-08a/marin/exports/grug/hinted-ladder/$name-step$step/hf-bf16/
  exists "/dml/$prefix-r1" && [ "$(bash "$st" "/dml/$prefix-r1")" = running ] || bash $L/lce25/serve.sh "$prefix" "$path" "$n" >/dev/null 2>&1
  for _ in $(seq 1 60); do
    k=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null | grep -c "/serve/$prefix-r")
    [ "$k" -ge "$n" ] && break; sleep 45
  done
  echo "endpoints: $k"
  sample "$label" "$REQ"
  fill "$label" "$REQ"
  sample "${label}_chat" scratch_olymp/mochi_chat.json.gz
  fill "${label}_chat" scratch_olymp/mochi_chat.json.gz
fi
for r in $(seq 1 "$n"); do uv run iris --cluster=marin job cancel "/dml/$prefix-r$r" >/dev/null 2>&1; done
echo "servers cancelled: $prefix"
bash $L/with_cw_env.sh uv run python -m scratch_olymp.compare "$ref" "$out/$label" --levels 0.2,0.5,0.8,1 2>&1 | grep -v "^I2026"
bash $L/with_cw_env.sh uv run python -m scratch_olymp.chat_summary "$out/${label}_chat" 2>&1 | grep -v "^I2026"
echo "pipeline done: $label"
