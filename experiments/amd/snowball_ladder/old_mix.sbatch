#!/bin/bash
#SBATCH --requeue
# One rung of the old-mix Snowball ladder (old_mix.py) on the Vultr MI355X cluster, one process per node.
# Restarts from the latest checkpoint after any failure or mid-run hang, up to MAX_RESTARTS times.
# With SMOKE_STEPS set, runs a smoke test instead: SMOKE_STEPS/2 steps ending in a save, then a second launch to
# SMOKE_STEPS that resumes from it, under run id <rung run id>_smoke_<job id>.
# Submit from a checkout root holding a COMMIT file, with -N matching the rung's node count:
#   RUNG=d512 sbatch -A openathena-ihodes -N1 -t 12:00:00 -J old-mix-d512 -o logs/old_mix/%x-%j.out \
#     experiments/amd/snowball_ladder/old_mix.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
DATA=${DATA:-$WORK/snowball-data/snowball_v2}
VAL=${VAL:-$WORK/snowball-data/validation}
OUT=${OUT:-$WORK/old-mix-ladder/runs}
MAX_RESTARTS=${MAX_RESTARTS:-20}
SMOKE_STEPS=${SMOKE_STEPS:-}
LOGS=logs/old_mix/$RUNG-$SLURM_JOB_ID
mkdir -p "$OUT" "$LOGS"
run_id=$($PY -c "from experiments.amd.snowball_ladder.old_mix import RUNGS, Rung; print(RUNGS[Rung('$RUNG')].run_id)")
[ -n "$SMOKE_STEPS" ] && run_id=${run_id}_smoke_$SLURM_JOB_ID
export HANG_ALERT_WANDB=${HANG_ALERT_WANDB:-marin-community/marin_moe/$run_id}

echo "commit $(cat COMMIT) nodes $SLURM_JOB_NODELIST rung $RUNG run $run_id smoke_steps ${SMOKE_STEPS:-none}" \
  "data $DATA start $(date -u +%FT%T)"
env | grep -E '^NCCL_|^RCCL_|^XLA_|^HSA_|^HANG_' | sort

# train TAG [ARGS...]: one launch of the rung, logging to $LOGS/TAG-<task>.log.
train() {
  local tag=$1; shift
  srun_with_hang_recovery "$LOGS/$tag" \
    $PY -m experiments.amd.snowball_ladder.old_mix --rung "$RUNG" --data-root "$DATA" --validation-root "$VAL" \
      --output-root "$OUT" "$@"
}

if [ -n "$SMOKE_STEPS" ]; then
  train smoke-first --smoke-steps $((SMOKE_STEPS / 2)) --smoke-run-id "$run_id" || exit $?
  echo "=== first launch done $(date -u +%FT%T); checkpoints: $(ls -d "$OUT/$run_id"/checkpoints*/step-* 2>/dev/null | xargs)"
  train smoke-resume --smoke-steps "$SMOKE_STEPS" --smoke-run-id "$run_id"
  rc=$?
  echo "=== resume done rc $rc $(date -u +%FT%T); checkpoints: $(ls -d "$OUT/$run_id"/checkpoints*/step-* 2>/dev/null | xargs)"
  exit $rc
fi

attempt=0
while :; do
  echo "=== attempt $attempt start $(date -u +%FT%T) newest checkpoint $(ls -td "$OUT/$run_id"/checkpoints*/step-*/metadata.json 2>/dev/null | head -1)"
  train train
  rc=$?
  echo "=== attempt $attempt exit $rc end $(date -u +%FT%T)"
  for f in "$LOGS"/train-[0-9].log; do mv -f "$f" "${f%.log}.attempt$attempt.log" 2>/dev/null; done
  [ $rc -eq 0 ] && break
  attempt=$((attempt + 1))
  [ $attempt -gt "$MAX_RESTARTS" ] && break
done
echo "done rc $rc attempts $((attempt + 1)) end $(date -u +%FT%T)"
exit $rc
