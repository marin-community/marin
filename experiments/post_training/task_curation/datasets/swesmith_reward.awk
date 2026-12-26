# Print 1 when every released id passed and 0 otherwise; write each miss to the report file.
#
# `-v observed=` is the `<status>\037<id>\036` stream the suite produced, `-v fail_to_pass=` and
# `-v pass_to_pass=` are the released ids in the same record format, and `-v report=` receives one line
# per id that did not pass.
function check(path, label, line, key, status) {
  while ((getline line < path) > 0) {
    key = normalize(line)
    if (key == "") {
      continue
    }
    total += 1
    status = (key in seen) ? seen[key] : "MISSING"
    if (status != "PASSED") {
      failed += 1
      printf "%s\t%s\t%s\n", label, status, key > report
    }
  }
  close(path)
}

BEGIN {
  RS = "\036"
  while ((getline record < observed) > 0) {
    separator = index(record, "\037")
    if (separator > 0) {
      key = normalize(substr(record, separator + 1))
      if (key != "" && !(key in seen)) {
        seen[key] = substr(record, 1, separator - 1)
      }
    }
  }
  close(observed)
  total = 0
  failed = 0
  check(fail_to_pass, "F2P")
  check(pass_to_pass, "P2P")
  if (total == 0 || failed > 0) {
    print "0"
  } else {
    print "1"
  }
  close(report)
}
