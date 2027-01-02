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
# Images built as root keep root-owned index and reflog files; the grading user only needs to read
# the tree and write the patches this wrapper applies, so every call pins the safe-directory.
GIT="git -c safe.directory=$WORKDIR -c core.logAllRefUpdates=false"

if [ ! -s "$PATCH" ]; then
  # A graded submission must change something. The environment-profiling control asks for an empty
  # submission deliberately, to prove the row's tests fail without its fix, and sets this flag.
  if [ "${MENV_ALLOW_EMPTY:-0}" != "1" ]; then
    echo "the submitted patch is empty" >&2
    exit 1
  fi
  echo "empty submission accepted for the profiling control"
fi
size=$(wc -c <"$PATCH")
if [ "$size" -gt "$MAX_SUBMITTED_SIZE" ]; then
  echo "the submitted patch is $size bytes, over the $MAX_SUBMITTED_SIZE-byte limit" >&2
  exit 1
fi

$GIT reset -q
$GIT update-index -q --refresh
if ! $GIT apply --verbose --whitespace=nowarn "$PATCH"; then
  echo "FAILED: the submitted patch does not apply" >&2
  exit 1
fi

bash "$TESTS/row_eval.sh" >"$LOG" 2>&1
status=$?
tail -c 200000 "$LOG"
exit "$status"
