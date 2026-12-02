#!/bin/bash
# Report each task's host and GPU count for a running training gang; cancel the coordinator only when a task
# is positively on the bad host. An unreadable task (exec failed, job finished) is reported, never cancelled.
# Usage: placement_report.sh <run-id> <task count> <bad-host-regex>
run=$1 tasks=$2 bad=$3
coord=/dml/$run-coord child=$coord/grug-train-$run
for _ in $(seq 1 60); do
  s=$(uv run iris --cluster=marin job list --prefix "$child" --limit 5 2>/dev/null | awk -v j="$child" '$1 == j {print $2}')
  [ "$s" = running ] && break
  sleep 30
done
sleep 60
for t in $(seq 0 $((tasks - 1))); do
  out=$(timeout 90 uv run iris --cluster=marin task exec "$child/$t" -- sh -c 'hostname; nvidia-smi -L 2>&1 | grep -c "^GPU"' 2>/dev/null | grep -v "I2026\|scopes" | tr '\n' ' ')
  host=$(echo "$out" | awk '{print $1}') gpus=$(echo "$out" | awk '{print $2}')
  echo "$run task $t: host=${host:-unknown} gpus=${gpus:-unknown}"
  if [ -n "$host" ] && [[ "$host" =~ $bad ]]; then
    timeout 120 uv run iris --cluster=marin job cancel "$coord" >/dev/null 2>&1
    echo "$run: BAD PLACEMENT on $host, cancelled $coord"
    exit 1
  fi
done
echo "$run: placement checked"
