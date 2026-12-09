#!/bin/bash
# Serve the mixed-RLVR pivot arms of marin#10214 (67B-A2B, RL from Snowball SFT 10.05) for AgenticBPB scoring.
# Arms: a = RLVR1 only, b = selected pivots replace 20% of prompts, c = random candidate turns replace 20%;
# seeds 42 and 43; exports at steps 4, 8, 12 (c seed 43 has no step 4).
# Loads are staggered: 17 simultaneous 125 GB weight streams made the us-east-02a object store time out.
# Usage: serve_pivot_arms.sh <batch size> <seconds between batches> <arm:step> ...   e.g. b42:8 c43:12
cd "$(dirname "$0")/.." || exit 1
P=s3://marin-us-east-02a/marin/users/dml/skyrl/pivot-mixed-rlvr/runs
run_of() {
  case $1 in
  a42) echo pivot-mixed-rlvr-a-20261018-001718 ;;
  b42) echo pivot-mixed-rlvr-b-20261017-235325 ;;
  c42) echo pivot-mixed-rlvr-c-20261017-215129 ;;
  a43) echo pivot-mixed-rlvr-a-seed43-20261020-210600 ;;
  b43) echo pivot-mixed-rlvr-b-seed43-20261020-210600 ;;
  c43) echo pivot-mixed-rlvr-c-seed43-20261020-210601 ;;
  *) echo "unknown arm $1" >&2; exit 1 ;;
  esac
}
batch=$1 pause=$2
shift 2
count=0
for cell in "$@"; do
  arm=${cell%%:*} step=${cell##*:}
  bash scratch_bpb/serve_big.sh grug67 "bpb-pv-$arm-s$step-r1" "$P/$(run_of "$arm")/export/global_step_$step/policy/" &
  count=$((count + 1))
  if [ $((count % batch)) -eq 0 ]; then
    wait
    sleep "$pause"
  fi
done
wait
