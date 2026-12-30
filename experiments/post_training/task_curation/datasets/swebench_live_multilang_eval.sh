#!/usr/bin/env bash
# Grade one SWE-bench-Live row exactly as its evaluator does, and exit nonzero unless it resolves.
#
# The hidden test patch applies first, then the submitted workspace patch, then the row's rebuild,
# test and print commands in that order. The printed log is parsed by the row's own parser. A patch
# that does not apply and a build that fails both exit nonzero, so the exit-code reward scores them
# zero instead of leaving the attempt ungraded.
#
# These images were built by running the repository's own test command, so they carry that run's
# output as untracked files (``test-output.log``, ``reports/``, core dumps) and an upstream patch
# that adds the same path collides with them. ``apply_patch`` retries without a colliding path only
# when the patch creates that file and the working tree does not track it; any other collision
# fails, and a tracked file is never silently skipped.
#
# WORKDIR, TESTS and LOG default to the grading machine's layout; a test overrides them to run the
# same script against a fixture repository.
set -uo pipefail

WORKDIR="${SWEBENCH_WORKDIR:-/testbed}"
TESTS="${SWEBENCH_TESTS:-/tests}"
LOG="${SWEBENCH_LOG:-/tmp/verifier/post_patch_log.txt}"
PATCH="$1"
COLLECTED="${SWEBENCH_COLLECTED:-/tmp/submission/collected.patch}"
MAX_HIDDEN_SIZE=1048576
MAX_SUBMITTED_SIZE=8388608

# The largest sandbox holds 8 GiB. A row that leaves its job count unset builds at the machine's CPU
# count, which is more concurrent compile jobs than that memory sustains, so bound the default here;
# an explicit count (or an explicit variable assignment) in the row's own command still wins.
export CMAKE_BUILD_PARALLEL_LEVEL=@@BUILD_JOBS@@
export MAKEFLAGS="${MAKEFLAGS:-} -j@@BUILD_JOBS@@"

fail() {
  echo "FAILED: $1" >&2
  exit 1
}

IFS= read -r -d '' REBUILD_CMD <<'REBUILD_EOF'
@@REBUILD@@
REBUILD_EOF
IFS= read -r -d '' TEST_CMD <<'TEST_EOF'
@@TEST@@
TEST_EOF
IFS= read -r -d '' PRINT_CMD <<'PRINT_EOF'
@@PRINT@@
PRINT_EOF

apply_patch() {
  # Apply one patch file; tolerate only paths the patch itself creates that already exist.
  local patch_file="$1"
  local limit="$2"
  local path glob
  local excludes=()
  local size
  size=$(wc -c <"$patch_file")
  if [ "$size" -gt "$limit" ]; then
    echo "patch is $size bytes, over the $limit-byte limit" >&2
    return 1
  fi
  git reset -q
  git update-index -q --refresh
  git apply --verbose --whitespace=nowarn "$patch_file" 2>&1 && return 0
  while IFS= read -r path; do
    glob=$(printf '%s' "$path" | sed 's/[][*?\\]/\\&/g')
    if git apply --summary --include="$glob" "$patch_file" | grep -q "^ create mode" &&
      ! git ls-files --error-unmatch "$path" >/dev/null 2>&1; then
      excludes+=("--exclude=$glob")
    fi
  done < <(git apply --check "$patch_file" 2>&1 | sed -n 's/^error: \(.*\): already exists in working directory$/\1/p')
  if [ "${#excludes[@]}" -eq 0 ]; then
    return 1
  fi
  git apply --verbose --whitespace=nowarn "${excludes[@]}" "$patch_file" 2>&1
}

# A submitted patch (the golden control's gold patch) wins; otherwise grade the collected diff.
if [ ! -s "$PATCH" ] && [ -s "$COLLECTED" ]; then
  PATCH="$COLLECTED"
fi

mkdir -p "$(dirname "$LOG")"
cd "$WORKDIR" || fail "no workspace at $WORKDIR"
git config --global --add safe.directory "$WORKDIR" >/dev/null 2>&1 || true

apply_patch "$TESTS/test_patch.diff" "$MAX_HIDDEN_SIZE" || fail "the hidden test patch does not apply"
apply_patch "$PATCH" "$MAX_SUBMITTED_SIZE" || fail "the submitted patch does not apply"

if [ -n "${REBUILD_CMD//[[:space:]]/}" ]; then
  echo "=== rebuild"
  bash -c "$REBUILD_CMD" || fail "the rebuild command failed"
fi
echo "=== test"
bash -c "$TEST_CMD"
echo "=== print"
bash -c "$PRINT_CMD" >"$LOG" 2>&1 || true
echo "=== grade"
PYTHON=$(command -v python3 || command -v python) || fail "the image has no Python interpreter"
"$PYTHON" "$TESTS/grade.py" "$TESTS/config.json" "$LOG"
