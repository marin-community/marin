#!/bin/bash
# Wait until a contamination SFT logs a training step, the corruption/leak setup line, or fails; print what it saw.
# Usage: probe.sh <run-id> [timeout-minutes]
run=$1 limit=${2:-40}
J=/dml/$run-coord
for i in $(seq 1 "$limit"); do
  state=$(uv run iris --cluster=marin job list --prefix "$J" --limit 50 2>/dev/null | awk -v j="$J" '$1 == j {print $2}')
  logs=$(uv run iris --cluster=marin job logs "$J" --include-children --tail --max-lines 3000 2>/dev/null)
  setup=$(grep -E "Corrupting numbers|Leak component weight|Ladder SFT" <<<"$logs" | tail -3)
  step=$(grep -E "[0-9]+/[0-9]+ \[|it/s|s/it" <<<"$logs" | tail -1)
  err=$(grep -E "Traceback|Error:|error:" <<<"$logs" | grep -v -i "warning" | tail -3)
  if [ -n "$step" ] || [ "$state" = failed ] || [ "$state" = killed ] || [ "$state" = succeeded ]; then
    echo "$run state=$state"; echo "$setup"; echo "step: $step"; echo "errors: $err"; exit 0
  fi
  sleep 60
done
echo "$run: no step after $limit min (state=$state)"; echo "$setup"; echo "errors: $err"
