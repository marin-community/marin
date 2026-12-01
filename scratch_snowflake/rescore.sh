#!/bin/bash
# Score one checkpoint on hinted OlympiadBench end to end: serve it on Reno (production), sample all 13,818 completion
# prompts (658 unhinted x 32 rollouts, 13,160 hinted x 16), resample prompts the sampler skipped on server errors,
# cancel the servers, and print per-cell accuracy against a reference label (paired bootstrap 95% CIs).
#
# Usage: rescore.sh <model: HF repo id or s3:// HF dir> <label> [reference label] [replicas] [gpus per replica]
#   e.g. rescore.sh open-athena/Snowflake-d768-Base-262K-2026.10.19 snowflake_d768_myrecipe snowflake_d768
# Labels are file stems under $OUT. Run from the dml/snowflake-olympiadbench worktree root.
set -u
model=$1 label=$2 ref=${3:-} replicas=${4:-8} gpus=${5:-1}
OUT=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/snowflake-olympiadbench
REQ=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz
H=scratch_snowflake
prefix=$(tr '_' '-' <<<"$label")
state() { uv run iris --cluster=marin job list --prefix "$1" --limit 1 2>/dev/null | awk -v j="$1" '$1 == j {print $2}'; }
wait_job() { while true; do s=$(state "$1"); case "$s" in succeeded|failed|killed) echo "$s"; return;; esac; sleep 60; done; }
bash $H/serve.sh "$prefix" "$model" "$replicas" "$gpus"
until [ "$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null | grep -c "/serve/$prefix-r")" -ge "$replicas" ]; do
  sleep 45
done
echo "endpoints up: $prefix"
bash $H/sample.sh "$prefix" "$label" "$REQ" "$OUT" ""
echo "sampler $label: $(wait_job "/dml/snowflake-olymp-sample-$label")"
n=$(uv run iris --cluster=marin job logs "/dml/snowflake-olymp-sample-$label" --tail --max-lines 20000 2>/dev/null | grep -c "skipped")
echo "skipped prompts: $n"
if [ "$n" -gt 0 ]; then
  bash $H/sample.sh "$prefix" "$label" "$REQ" "$OUT" .fill "$OUT/$label.csv"
  echo "fill: $(wait_job "/dml/snowflake-olymp-sample-$label.fill")"
fi
for r in $(seq 1 "$replicas"); do uv run iris --cluster=marin job cancel "/dml/$prefix-r$r" >/dev/null 2>&1; done
echo "servers cancelled: $prefix"
[ -n "$ref" ] && bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run python -m scratch_olymp.compare \
  "$OUT/$ref" "$OUT/$label" --levels 0.2,0.5,0.8,1 2>&1 | grep -v "^I2026"
echo "done: $label"
