#!/bin/bash
# Launch contamination SFTs and their auto pipelines. Usage: launch_all.sh <first-port> <size:arm> ...
# Run from the dml/contam-hinted worktree root.
C=/Users/dml/.claude/jobs/d6afba72/tmp/contam
port=$1; shift
for spec in "$@"; do
  size=${spec%%:*} arm=${spec#*:}
  bash /Users/dml/.claude/jobs/d6afba72/tmp/lce_env.sh bash $C/launch_contam.sh "$size" "$arm" "$port" 2>&1 | grep -E "^/dml|rror"
  nohup bash $C/contam_pipeline.sh "$size" "$arm" > "$C/logs/pipeline_${size}_${arm}.log" 2>&1 &
  port=$((port + 1))
done
