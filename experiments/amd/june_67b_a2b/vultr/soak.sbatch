#!/bin/bash
#SBATCH --requeue
# Soak run of the June 67B-A2B model (soak.py) on the 2-node Vultr MI355X cluster for the whole allocation.
# Restarts training from the latest checkpoint after any failure or mid-run hang, up to MAX_RESTARTS times, and samples
# disk, host and device memory every SAMPLE_EVERY s.
# Submit from the checkout root:
#   RUN=soak-... STEPS=... HORIZON_STEPS=... CHECKPOINT_MINUTES=... MILESTONE_EVERY=... EVAL_EVERY=... sbatch -A openathena-ihodes -N2 \
#     -t 36:00:00 -J snowball-soak -o logs/soak/%x-%j.out experiments/amd/june_67b_a2b/vultr/soak.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
source experiments/amd/june_67b_a2b/vultr/launch_env.sh
CACHES_JSON=${CACHES_JSON:?set CACHES_JSON to the caches.json written by build_caches.py}
VAL=$WORK/snowball-data/validation
OUT=$WORK/soak/runs
RUN=${RUN:-soak-$SLURM_JOB_ID}
MAX_RESTARTS=${MAX_RESTARTS:-20}
SAMPLE_EVERY=${SAMPLE_EVERY:-300}
LOGS=logs/soak/$RUN
CKPT=$OUT/$RUN/checkpoints
export HANG_ALERT_WANDB=${HANG_ALERT_WANDB:-marin-community/marin_moe/$RUN}
mkdir -p "$OUT" "$LOGS"

echo "commit $(cat COMMIT) nodes $SLURM_JOB_NODELIST run $RUN steps $STEPS horizon $HORIZON_STEPS" \
  "checkpoint every $CHECKPOINT_MINUTES min milestone every $MILESTONE_EVERY eval every $EVAL_EVERY start $(date -u +%FT%T)"
env | grep -E '^NCCL_|^RCCL_|^XLA_|^HSA_|^HANG_' | sort

# sample_system: every SAMPLE_EVERY s, one line per node of host memory and device memory, and one of disk use.
sample_system() {
  while :; do
    local t
    t=$(date -u +%FT%T)
    echo "$t quota $(myquota 2>/dev/null | grep -o '/work/openathena-ihodes: *[0-9.]* GB' | grep -o '[0-9.]* GB')" \
      "run_dir $(du -s --block-size=1G "$OUT/$RUN" 2>/dev/null | cut -f1) GiB df_avail $(df -BG --output=avail /work | tail -1)"
    srun --overlap --jobid "$SLURM_JOB_ID" --ntasks-per-node=1 -N"$SLURM_JOB_NUM_NODES" bash -c \
      "echo \"$t \$(hostname) host_used_gib \$(free -g | awk '/Mem:/ {print \$3}') vram_used_gib \$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, 'NR>1 && \$3 ~ /[0-9]/ {printf \"%.0f \", \$3/2^30}')\"" \
      2>/dev/null
    sleep "$SAMPLE_EVERY"
  done
}

sample_system >> "$LOGS/system.log" 2>&1 &
sampler=$!
trap 'kill $sampler 2>/dev/null' EXIT

attempt=0
while :; do
  echo "=== attempt $attempt start $(date -u +%FT%T) newest checkpoint $(ls -td "$CKPT"*/step-*/metadata.json 2>/dev/null | head -1)"
  srun_with_hang_recovery "$LOGS/train" \
    $PY -m experiments.amd.june_67b_a2b.soak --run-id "$RUN" --steps "$STEPS" --horizon-steps "$HORIZON_STEPS" \
      --checkpoint-minutes "$CHECKPOINT_MINUTES" --milestone-every "$MILESTONE_EVERY" --eval-every "$EVAL_EVERY" --caches-json "$CACHES_JSON" --validation-root "$VAL" \
      --output-root "$OUT" --log-dir "$LOGS/jsonlogs" --microbatches "${MICROBATCHES:-8}"
  rc=$?
  echo "=== attempt $attempt exit $rc end $(date -u +%FT%T)"
  for f in "$LOGS"/train-[0-9].log; do mv -f "$f" "${f%.log}.attempt$attempt.log" 2>/dev/null; done
  [ $rc -eq 0 ] && break
  attempt=$((attempt + 1))
  [ $attempt -gt "$MAX_RESTARTS" ] && break
done
echo "done rc $rc attempts $((attempt + 1)) end $(date -u +%FT%T)"
exit $rc
