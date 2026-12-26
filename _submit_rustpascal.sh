#!/bin/bash
# Submit the RustEvo2/Pascal Atlas v2 stages 1-6 wave on the canonical launcher.
set -euo pipefail

SPEC="${1:?usage: _submit_rustpascal.sh <spec-and-worker-commit> [job-suffix]}"
SUFFIX="${2:-r1}"
SCRATCH=s3://marin-us-east-02a/marin/scratch/atlas-manager/lang-gap

uv run python -m experiments.post_training.atlas_v2.cli submit-wave \
  --job-name "atlas-p0-langgap-rustpascal-$SUFFIX" \
  --target-cluster cw-rno2a \
  -e HF_HUB_DISABLE_XET 1 \
  -e TRIAGE_BASE_URL https://api.together.xyz/v1 \
  -e TRIAGE_MODEL_ID zai-org/GLM-5.3-Flash \
  -- python _run_m3_batch.py \
    --batch-name rustpascal \
    --base-db-uri "$SCRATCH/base/atlas_v2_base_rustpascal.db" \
    --batches-uri "$SCRATCH/batches/rustpascal.json" \
    --results-prefix "$SCRATCH/results/rust-pascal" \
    --storage-root "$SCRATCH/storage" \
    --decon-keys-path s3://marin-us-east-02a/marin/datakit/decontam/_keys_28c60fc2 \
    --spec-commit-sha "$SPEC" \
    --worker-commit-sha "$SPEC" \
    --worker-branch benfeuer/atlas-p0-langgap-rust-pascal-run \
    --max-sandboxes 8 \
    --llm-wait-seconds 1800 \
    --stop-after runtime_check \
    --daytona-image-build snapshot
