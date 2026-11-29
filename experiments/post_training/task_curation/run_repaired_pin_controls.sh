#!/bin/bash
# The fresh-control stage for the repaired-pin admission's changed rows: fetch
# the landed marin revision, then run the maintained control stage (per-row
# oracle/noop controls on each row's digest-pinned image through the local
# arm64 task machine). The per-row receipts seal under the release's admission
# root; the shard summary lands beside them and the job log carries the result.
#
# Args:
#   $1 = the landed marin revision
#   $2 = the control rows manifest URI (object storage)
#   $3 = the output root the receipts seal under (object storage)
#   $4 = the shard index
#   $5 = the shard count
# Env:
#   WORKDIR = the scratch directory (default /workspace)
set -euo pipefail
set -x
trap 'echo "REPAIRED-PIN-CONTROLS FAILED: line $LINENO: $BASH_COMMAND" >&2' ERR

REVISION="${1:?landed marin revision}"
MANIFEST_URI="${2:?control rows manifest}"
OUTPUT_ROOT="${3:?output root}"
SHARD="${4:-0}"
SHARD_COUNT="${5:-1}"
WORKDIR="${WORKDIR:-/workspace}"

mkdir -p "$WORKDIR"
TARBALL="https://github.com/marin-community/marin/archive/$REVISION.tar.gz"
test -f "$WORKDIR/marin-$REVISION/experiments/post_training/task_curation/repaired_pin_controls.py" || {
  curl -fsSL --retry 5 --retry-delay 5 -o "$WORKDIR/marin-$REVISION.tar.gz" "$TARBALL"
  tar -tzf "$WORKDIR/marin-$REVISION.tar.gz" > /dev/null
  tar -xzf "$WORKDIR/marin-$REVISION.tar.gz" -C "$WORKDIR"
}
TREE="$WORKDIR/marin-$REVISION"
test -f "$TREE/experiments/post_training/task_curation/repaired_pin_controls.py" \
  || { echo "the extracted tree is missing the control stage" >&2; exit 1; }

# The disk pool's host tools: the rows' declared storage enforces through the
# verified pool, which requires them (the 2026-12-01 smoke8 finding: the image
# lacks mkfs.ext4).
if ! command -v mkfs.ext4 > /dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq e2fsprogs
fi
for program in mkfs.ext4 mount umount losetup findmnt; do
  command -v "$program" > /dev/null 2>&1 || { echo "LOCAL disk enforcement requires host executable $program" >&2; exit 1; }
done

# The vendor runtime the proof machinery validated: the container's /app tree
# carries the marin sources and the skyrl/harbor vendor packages; the fetched
# tree's own sources lead the path so the stage runs at the landed revision.
SRC_DIRS="$(find "$TREE/lib" -maxdepth 3 -type d -name src | paste -sd: -)"
export PYTHONPATH="$TREE:$SRC_DIRS:$TREE/vendor/skyrl:$TREE/vendor/skyrl/skyrl-train:$TREE/vendor/harbor/src"

LOCAL_ROOT="$WORKDIR/controls/shard-$SHARD"
mkdir -p "$LOCAL_ROOT"
cd "$TREE/vendor/skyrl"
uv tool run --from uv==0.13.5 --python-preference system --python '==3.12.*' --no-python-downloads \
  uv run --project "$TREE/vendor/skyrl" --python-preference system --python '==3.12.*' --no-python-downloads \
  --frozen --extra cpu --no-group dev --group harbor-test \
  python -m experiments.post_training.task_curation.repaired_pin_controls \
  --manifest "$MANIFEST_URI" --output-root "$LOCAL_ROOT" --shard "$SHARD" --shard-count "$SHARD_COUNT"

# Publish the receipts and the summary to the output root (the pod's runtime
# config provides the S3 credentials rigging uses).
cd "$TREE"
uv run --frozen --with-editable ./lib/taskcompendium python - <<PY
from pathlib import Path
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.s3_compat import configure_coreweave_s3
configure_coreweave_s3()
local = Path("$LOCAL_ROOT")
root = StoragePath("$OUTPUT_ROOT/shard-$SHARD")
for path in sorted(local.glob("*.json")):
    (root / path.name).write_bytes(path.read_bytes())
print("published", len(list(local.glob('*.json'))), "receipts to", "$OUTPUT_ROOT/shard-$SHARD")
PY
