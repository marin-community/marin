#!/bin/bash
# Grade one SWE-smith instance: run the repository's released test command and compare the released ids.
#
# The task starts on the bug commit, whose tests are present. The agent may edit them, so the verifier
# restores every tracked test file from that commit before it runs the suite, then writes 1 to the
# reward file only when every fail-to-pass and pass-to-pass id passed.
set -uo pipefail

language=${1:?language}
command=${2:?test command}
timeout_seconds=${3:?test timeout}
tests=${4:-/tests}
workdir=${5:-/testbed}
bug_commit=${6:-$(cat /tmp/swesmith-bug-commit 2>/dev/null || echo HEAD)}
logs=${7:-/logs/verifier}

mkdir -p "$logs"
log=$logs/test_output.txt
reward=$logs/reward.txt
report=$logs/control_report.txt
observed=$(mktemp /tmp/swesmith-observed.XXXXXX)
: >"$log"
: >"$report"
printf '0\n' >"$reward"

restore_tests() {
  case "$language" in
  java)
    pattern='(^|/)(src/(test|it)|test|tests)/|Tests?\.java$'
    ;;
  go)
    pattern='_test\.go$'
    ;;
  *)
    echo "unknown language: $language" >>"$report"
    return
    ;;
  esac
  git -C "$workdir" ls-tree -r --name-only "$bug_commit" 2>/dev/null | grep -E "$pattern" |
    while IFS= read -r path; do
      git -C "$workdir" checkout --force "$bug_commit" -- "$path" 2>/dev/null || true
    done
  git -C "$workdir" ls-files --others --exclude-standard 2>/dev/null | grep -E "$pattern" |
    while IFS= read -r path; do
      rm -f -- "$workdir/$path"
    done
}

run_suite() {
  find "$workdir" -type f -name 'TEST-*.xml' -delete 2>/dev/null
  if command -v timeout >/dev/null 2>&1; then
    (cd "$workdir" && timeout --kill-after=30 "$timeout_seconds" bash -c "$command") >>"$log" 2>&1
  else
    (cd "$workdir" && bash -c "$command") >>"$log" 2>&1
  fi
  echo "suite exit: $?" >>"$log"
}

collect_results() {
  case "$language" in
  java)
    find "$workdir" -type f -name 'TEST-*.xml' -exec cat {} + 2>/dev/null |
      awk -f "$tests/swesmith_normalize.awk" -f "$tests/swesmith_junit_records.awk" >"$observed"
    ;;
  go)
    awk -f "$tests/swesmith_normalize.awk" -f "$tests/swesmith_go_records.awk" "$log" >"$observed"
    ;;
  *)
    : >"$observed"
    ;;
  esac
}

if [ -d "$workdir/.git" ]; then
  restore_tests
  run_suite
  collect_results
  awk -f "$tests/swesmith_normalize.awk" -f "$tests/swesmith_reward.awk" \
    -v observed="$observed" \
    -v fail_to_pass="$tests/fail_to_pass.ids" \
    -v pass_to_pass="$tests/pass_to_pass.ids" \
    -v report="$report" >"$reward"
fi
rm -f "$observed"
