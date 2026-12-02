#!/bin/bash
# Relaunch one contamination run (with its pipeline) until its placement avoids the bad node, up to 6 tries.
# Usage: relaunch_until_placed.sh <size> <arm> <port> <tasks>
C=/Users/dml/.claude/jobs/d6afba72/tmp/contam
size=$1 arm=$2 port=$3 tasks=$4
for try in 1 2 3 4 5 6; do
  sleep 30
  bash $C/launch_all.sh "$port" "$size:$arm"
  if bash $C/placement_report.sh "contam-$size-$arm" "$tasks" gb95bc0; then echo "try $try placed"; exit 0; fi
  sleep 60
done
echo "gave up after 6 tries"
