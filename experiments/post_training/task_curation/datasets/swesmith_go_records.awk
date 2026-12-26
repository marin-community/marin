# Emit one `<status>\037<normalised test name>\036` record per `go test -v` result line on stdin.
#
# A subtest reports as `TestParent/TestChild`, which is the id the release records when it lists one.
{
  if ($0 ~ /^[ \t]*--- (PASS|FAIL|SKIP): /) {
    status = $2
    sub(/:$/, "", status)
    name = $3
    sub(/ \(.*/, "", name)
    if (status == "PASS") {
      status = "PASSED"
    } else if (status == "FAIL") {
      status = "FAILED"
    } else {
      status = "SKIPPED"
    }
    printf "%s\037%s\036", status, normalize(name)
  }
}
