#!/usr/bin/env bash
# Grade one MEnvData-SWE row: apply the submitted workspace patch, then run the row's own
# evaluation script in the row's own image at its base commit.
#
# The row's script applies the hidden test patch, builds the repository, runs its tests and exits
# nonzero unless they pass, so a patch that does not apply and a build that does not compile score
# zero through the exit-code reward instead of leaving the attempt ungraded.
#
# WORKDIR, TESTS and LOG default to the grading machine's layout; a test overrides them to run the
# same script against a fixture repository.
set -uo pipefail

WORKDIR="${MENV_WORKDIR:-/testbed}"
TESTS="${MENV_TESTS:-/tests}"
LOG="${MENV_LOG:-/tmp/verifier/post_patch_log.txt}"
PATCH="${1:?a submitted patch path is required}"
MAX_SUBMITTED_SIZE=8388608

mkdir -p "$(dirname "$LOG")"
cd "$WORKDIR" || {
  echo "FAILED: no workspace at $WORKDIR" >&2
  exit 1
}
git config --global --add safe.directory "$WORKDIR" >/dev/null 2>&1 || true

if [ ! -s "$PATCH" ]; then
  echo "the submitted patch is empty" >&2
  exit 1
fi
size=$(wc -c <"$PATCH")
if [ "$size" -gt "$MAX_SUBMITTED_SIZE" ]; then
  echo "the submitted patch is $size bytes, over the $MAX_SUBMITTED_SIZE-byte limit" >&2
  exit 1
fi

git reset -q
git update-index -q --refresh
if ! git apply --verbose --whitespace=nowarn "$PATCH"; then
  echo "FAILED: the submitted patch does not apply" >&2
  exit 1
fi

bash "$TESTS/row_eval.sh" >"$LOG" 2>&1
status=$?
tail -c 200000 "$LOG"
exit "$status"
