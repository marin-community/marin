#!/bin/bash
# Wait until every given serve prefix has at least N registered endpoints (checks every 30 s, up to 3 h).
# Usage: wait_endpoints.sh <N> <prefix> [<prefix> ...]
cd "$(dirname "$0")/.." || exit 1
need=$1; shift
for _ in $(seq 1 360); do
  ok=1; line=""
  listing=$(uv run iris --cluster marin endpoints list /serve/bpb 2>/dev/null)
  for p in "$@"; do
    n=$(awk -v r="/serve/$p" 'index($1, r) == 1' <<<"$listing" | grep -c http)
    line="$line $p=$n"
    [ "$n" -lt "$need" ] && ok=0
  done
  if [ $ok -eq 1 ]; then echo "ready:$line"; exit 0; fi
  sleep 30
done
echo "timed out:$line"; exit 1
