# Emit one `<status>\037<normalised classname>.<name>\036` record per JUnit testcase on stdin.
#
# Gradle's and Maven Surefire's XML both name a testcase by `classname` and the `name` the framework
# reported, which is the string the release's fail-to-pass and pass-to-pass ids were taken from.
function attribute(line, key, pattern) {
  pattern = "[ \t]" key "=\"[^\"]*\""
  if (!match(line, pattern)) {
    return ""
  }
  return substr(line, RSTART + length(key) + 3, RLENGTH - length(key) - 4)
}

function outcome() {
  if (failed) {
    return "FAILED"
  }
  if (skipped) {
    return "SKIPPED"
  }
  return "PASSED"
}

function emit(status) {
  printf "%s\037%s\036", status, normalize(classname "." name)
  open_case = 0
}

/<testcase/ {
  if (open_case) {
    emit("FAILED")
  }
  open_case = 1
  failed = 0
  skipped = 0
  case_line = substr($0, index($0, "<testcase"))
  name = attribute(case_line, "name")
  classname = attribute(case_line, "classname")
  if (classname == "") {
    classname = suite
  }
  if (case_line ~ /<failure/ || case_line ~ /<error/) {
    failed = 1
  }
  if (case_line ~ /<skipped/) {
    skipped = 1
  }
  if (case_line ~ /<\/testcase>/ || case_line ~ /\/>[ \t]*$/) {
    emit(outcome())
  }
  next
}

/^[ \t]*<testsuite[ \t>]/ {
  suite = attribute($0, "name")
  next
}

open_case {
  if ($0 ~ /<failure/ || $0 ~ /<error/) {
    failed = 1
  }
  if ($0 ~ /<skipped/) {
    skipped = 1
  }
  if ($0 ~ /<\/testcase>/) {
    emit(outcome())
  }
  next
}

END {
  if (open_case) {
    emit("FAILED")
  }
}
