#!/bin/bash
# The terminal-bench canary scan for one staged population at its pin, run in-region.
# The scan decodes every task's resources and environment build files (base64 content),
# then matches the terminal-bench canary marker, so the receipt holds what the training
# corpora would train on (the staged task payload, not just the rendered conversation).
#
# Args:
#   $1 = the landed marin revision
#   $2 = the source id (for the receipt)
#   $3 = the source's pinned population text artifact URI (the lexical text root)
#   $4 = the receipt output URI (object storage)
# Env:
#   WORKDIR = the scratch directory (default /workspace)
set -euo pipefail
set -x
trap 'echo "CANARY-SCAN FAILED: line $LINENO: $BASH_COMMAND" >&2' ERR

REVISION="${1:?landed marin revision}"
SOURCE_ID="${2:?source id}"
POPULATION_URI="${3:?pinned population artifact URI}"
RECEIPT_URI="${4:?receipt output URI}"
WORKDIR="${WORKDIR:-/workspace}"

mkdir -p "$WORKDIR"
cd "$WORKDIR"
TARBALL="https://github.com/marin-community/marin/archive/$REVISION.tar.gz"
curl -fsSL --retry 5 --retry-delay 5 -o "marin-$REVISION.tar.gz" "$TARBALL"
tar -tzf "marin-$REVISION.tar.gz" > /dev/null
tar -xzf "marin-$REVISION.tar.gz" -C "$WORKDIR"
test -f "marin-$REVISION/experiments/post_training/task_curation/run_canary_scan.py" \
  || { echo "canary scan: the extracted tree is missing the scan module" >&2; exit 1; }
cd "marin-$REVISION"

# The scan reads the pinned population and writes the receipt in-region through
# rigging's StoragePath (CW credentials come from the job's runtime environment).
# The scan needs only marin-core's base dependencies (s3fs, pyarrow); the heavy
# cpu/dedup extras the lexical scan resolves are not pulled here.
uv run --frozen --prerelease=allow --package marin-core \
  --with-editable ./lib/taskcompendium[pipeline] python -m \
  experiments.post_training.task_curation.run_canary_scan \
  --source-id "$SOURCE_ID" \
  --population "$POPULATION_URI" \
  --receipt "$RECEIPT_URI"
