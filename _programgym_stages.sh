#!/usr/bin/env bash
# Drive the ProgramGym Atlas v2 phase stage by stage so each stage's receipts survive a kill.
#
# Every invocation resumes the SQLite run catalog from the results prefix and uploads it again when
# the stage finishes, so a lost pod costs at most the stage that was running. Stages 5-9 run on the
# LOCAL backend inside this pod: no Daytona client, no sandbox, no snapshot.
set -euo pipefail

STORAGE_ROOT="${STORAGE_ROOT:-s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155/storage}"
RESULTS_PREFIX="${RESULTS_PREFIX:-s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-programgym-155/run4}"
SPEC_COMMIT_SHA="${SPEC_COMMIT_SHA:?the converter commit the release records}"
WORKER_COMMIT_SHA="${WORKER_COMMIT_SHA:?the wave commit this job runs}"
MAX_SANDBOXES="${MAX_SANDBOXES:-2}"
CONTROL_SAMPLE="${CONTROL_SAMPLE:-8}"

EXTRA_ARGS=()
if [ -n "${PACKAGES:-}" ]; then
  EXTRA_ARGS+=(--packages "${PACKAGES}")
fi
if [ -n "${CONTEXT_LIMIT_MB:-}" ]; then
  EXTRA_ARGS+=(--context-limit-mb "${CONTEXT_LIMIT_MB}")
fi
if [ -n "${ONLY_CONTROLS:-}" ]; then
  for task_id in ${ONLY_CONTROLS}; do
    EXTRA_ARGS+=(--only-control "${task_id}")
  done
fi

STAGES=(dedup build_env runtime_check qc_review decontaminate commit_db)

for stage in "${STAGES[@]}"; do
  echo "[driver] $(date -u +%H:%M:%S) stage ${stage}"
  python -u _programgym_wave.py \
    --stop-after "${stage}" \
    --storage-root "${STORAGE_ROOT}" \
    --results-prefix "${RESULTS_PREFIX}" \
    --spec-commit-sha "${SPEC_COMMIT_SHA}" \
    --worker-commit-sha "${WORKER_COMMIT_SHA}" \
    --backend local \
    --max-sandboxes "${MAX_SANDBOXES}" \
    --control-sample "${CONTROL_SAMPLE}" \
    --no-profile \
    --no-probe \
    --no-start-probes \
    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
  echo "[driver] $(date -u +%H:%M:%S) stage ${stage} returned"
done
echo "[driver] all stages returned"
