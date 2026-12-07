#!/bin/bash
# One corpus oracle-qualification shard: fetch the landed marin revision, then
# run the qualification driver over the shard's index-range slice of the
# repaired population. Every row runs the fail-closed no-op + oracle controls
# on its own Daytona EVAL sandbox; the shard's report lands in the gate's
# report shapes under the shard's prefix.
#
# Args:
#   $1 = the landed marin revision (fetched as a GitHub archive tarball)
#   $2 = the staged condensed base bindings URI
#   $3 = the gate root whose exclusions and sample records the corpus run carries
#   $4 = the shard index
#   $5 = the shard count
#   $6 = the report root (object storage; the shard stages to <root>/shard-<index>/)
#   $7 = the sandbox concurrency for this shard
#   $8 = the staged report root to read covered ids from (empty = a normal
#        shard run; set = the --only-missing gap run, staged to shard-gap)
# Env:
#   WORKDIR    = the scratch directory (default /workspace)
#   DAYTONA_*  = the eval account credentials
set -euo pipefail
set -x
trap 'echo "CORPUS-QUALIFICATION FAILED: line $LINENO: $BASH_COMMAND" >&2' ERR

REVISION="${1:?landed marin revision}"
CONDENSED_BINDINGS="${2:?condensed base bindings URI}"
GATE_ROOT="${3:?gate root}"
SHARD_INDEX="${4:?shard index}"
SHARD_COUNT="${5:?shard count}"
REPORT_ROOT="${6:?report root}"
CONCURRENCY="${7:?sandbox concurrency}"
COVERED_FROM="${8:-}"
RELEASE_REPO="${9:-}"
RELEASE_REVISION="${10:-}"
PINNED_POPULATION="${11:-}"
WORKDIR="${WORKDIR:-/workspace}"

GAP_ARGS=()
if [ -n "$COVERED_FROM" ]; then
  REPORT_DIR="$WORKDIR/qualification/shard-gap"
  GAP_ARGS+=(--only-missing --covered-from "$COVERED_FROM")
else
  REPORT_DIR="$WORKDIR/qualification/shard-$SHARD_INDEX"
fi

mkdir -p "$WORKDIR"
cd "$WORKDIR"
TARBALL="https://github.com/marin-community/marin/archive/$REVISION.tar.gz"
curl -fsSL --retry 5 --retry-delay 5 -o "marin-$REVISION.tar.gz" "$TARBALL"
tar -tzf "marin-$REVISION.tar.gz" > /dev/null
tar -xzf "marin-$REVISION.tar.gz" -C "$WORKDIR"
test -f "marin-$REVISION/experiments/post_training/task_curation/datasets/openswe/corpus_qualification.py" \
  || { echo "corpus qualification: the extracted tree is missing the driver module" >&2; exit 1; }
cd "marin-$REVISION"

SHARD_ARGS=()
if [ -z "$COVERED_FROM" ]; then
  SHARD_ARGS+=(--shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT")
fi
RELEASE_ARGS=()
if [ -n "$RELEASE_REPO" ]; then
  RELEASE_ARGS+=(--release-repo "$RELEASE_REPO")
fi
if [ -n "$RELEASE_REVISION" ]; then
  RELEASE_ARGS+=(--release-revision "$RELEASE_REVISION")
fi
if [ -n "$PINNED_POPULATION" ]; then
  RELEASE_ARGS+=(--pinned-population "$PINNED_POPULATION")
fi
uv run --frozen --prerelease=allow --with-editable ./lib/taskcompendium[pipeline] \
  --with-editable ./lib/shellbox[daytona] python -m \
  experiments.post_training.task_curation.datasets.openswe.corpus_qualification \
  "${SHARD_ARGS[@]+"${SHARD_ARGS[@]}"}" \
  "${GAP_ARGS[@]+"${GAP_ARGS[@]}"}" \
  "${RELEASE_ARGS[@]+"${RELEASE_ARGS[@]}"}" \
  --condensed-bindings "$CONDENSED_BINDINGS" \
  --gate-root "$GATE_ROOT" \
  --report-dir "$REPORT_DIR" \
  --concurrency "$CONCURRENCY"
STAGED_NAME="shard-$SHARD_INDEX"
if [ -n "$COVERED_FROM" ]; then
  STAGED_NAME="shard-gap"
fi
uv run --no-sync fsutil cp -r "$REPORT_DIR/." "$REPORT_ROOT/$STAGED_NAME/"
echo "corpus qualification $STAGED_NAME complete"
