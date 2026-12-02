#!/bin/bash
# Hinted GSM8K for an already-exported model: serve it on Reno, sample, cancel the servers.
# Usage: gsm8k_only.sh <export hf dir> <serve prefix> <gsm8k label> [replicas]   Run from this worktree root.
set -u
path=$1 prefix=$2 glabel=$3 n=${4:-4}
L=/Users/dml/.claude/jobs/d6afba72/tmp
st=$L/lce25/job_state.sh
wait_job() { while true; do s=$(bash "$st" "$1"); case "$s" in succeeded|failed|killed) echo "$s"; return;; esac; sleep 60; done; }
bash $L/lce25/serve.sh "$prefix" "$path" "$n" >/dev/null 2>&1
for _ in $(seq 1 60); do
  k=$(uv run iris --cluster marin endpoints list "/serve/$prefix-" 2>/dev/null | grep -c "/serve/$prefix-r")
  [ "$k" -ge "$n" ] && break; sleep 45
done
echo "endpoints: $k"
bash scratch_seeds/gsm8k_sample.sh "$prefix" "$glabel" "" 2>&1 | grep -v "^I2026"
echo "gsm8k $glabel: $(wait_job "/dml/gsm8k-contam-sample-$glabel")"
for r in $(seq 1 "$n"); do uv run iris --cluster=marin job cancel "/dml/$prefix-r$r" >/dev/null 2>&1; done
echo "servers cancelled: $prefix"
