#!/bin/bash
# Submit one blueprint pilot to the standard agentic runner on the rno2a deepseek teacher.
# Usage: proof.sh <pilot-key> <source> [attempt-suffix] [backend]
# A re-proof needs its own out-root: a finished shard short-circuits on the rows it already wrote.
# `backend=local` runs the task's machines on the runner host's bwrap backend (the Lean image does not
# fit Daytona's 10 GB sandbox disk), which needs the USERNS container profile on the Iris job.
set -euo pipefail
KEY="$1"
SOURCE="$2"
ATTEMPT="${3:-}"
BACKEND="${4:-daytona}"
ROOT="s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_blueprints"
cd /Users/benfeuer/Documents/marin-worktrees/seed-env-blueprints
if [ "$BACKEND" = "local" ]; then
  # One Lean proof compiles Mathlib in kernel replay; a 4-way shard on one pod runs out of memory.
  PROFILE=(--container-profile container_profile_userns --cpu 8 --memory "${MEMORY:-64GB}" --disk 80GB)
  SECRETS=(--secret-ref secret/tasks/users/me/hf)
  RUNNER_BACKEND=(--backend local)
else
  PROFILE=(--cpu 8 --memory 32GB --disk 100GB --extra daytona)
  SECRETS=(--secret-ref secret/tasks/users/me/daytona --secret-ref secret/tasks/users/me/rl --secret-ref secret/tasks/users/me/hf)
  RUNNER_BACKEND=()
fi
uv run --no-sync iris --cluster=marin job run \
  --target-cluster cw-rno2a \
  --job-name "seed-env-proof-${KEY}${ATTEMPT}" \
  "${PROFILE[@]}" --enable-extra-resources \
  --egress-policy egress_policy_cluster \
  --secret-behavior isolate \
  "${SECRETS[@]}" \
  --priority interactive \
  --description "Prove the ${KEY} blueprint on a small ${SOURCE} shard through the standard runner" \
  --no-wait -- \
  uv run --no-sync --with rdkit python experiments/seed_rollouts/agentic/runner.py \
    --manifest "${ROOT}/pilots/${KEY}/manifest.parquet" \
    --teacher deepseek-v4.1-flash-1214 \
    --region cw-rno2a \
    --endpoint /serve/teacher-deepseek \
    --concurrency "${CONCURRENCY:-4}" \
    --out-root "${ROOT}/proofs/${KEY}${ATTEMPT}" \
    --stream 0 \
    --max-shards 1 \
    ${RUNNER_BACKEND[@]+"${RUNNER_BACKEND[@]}"}
