#!/bin/bash
# Check every contamination SFT's placement (not on gb95bc0, 8 GPUs); cancels a badly placed run and says so.
L=/Users/dml/.claude/jobs/d6afba72/tmp/lce25
for size in d512 d768; do
  for arm in tot num25 num50 num75 num100; do
    run=contam-$size-$arm
    bash $L/avoid_node.sh "/dml/$run-coord" "/dml/$run-coord/grug-train-$run" 1 gb95bc0 2>&1 | sed "s/^/$run: /" &
  done
done
wait
