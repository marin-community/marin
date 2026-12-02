#!/bin/bash
# Wait up to ~160 s, then print the last informative line of every pipeline log and the placement log.
C=/Users/dml/.claude/jobs/d6afba72/tmp/contam/logs
sleep "${1:-160}"
for f in $C/pipeline_d*_*.log; do
  case "$f" in *" "*) continue;; esac
  printf '%s: %s\n' "$(basename "$f" .log)" "$(grep -E "SFT|export|endpoints|sampler|fill|servers|pipeline done|rror" "$f" | tail -1 | cut -c1-120)"
done
grep -E "BAD|ok:" $C/placements.log 2>/dev/null | sort -u
