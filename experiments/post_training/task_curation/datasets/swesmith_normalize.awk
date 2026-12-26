# The one id normalisation the record emitters and the reward comparison share.
#
# JUnit XML escapes newlines, quotes and angle brackets inside test names, and a released id may name
# the same test with a trailing `()`. Normalising both sides keeps the comparison exact for parameterised
# ids while ignoring whitespace and the parenthesis difference between Gradle and Surefire reports.
function decode(text) {
  gsub(/&#10;/, "\n", text)
  gsub(/&#13;/, "\r", text)
  gsub(/&#9;/, "\t", text)
  gsub(/&quot;/, "\"", text)
  gsub(/&apos;/, "'", text)
  gsub(/&lt;/, "<", text)
  gsub(/&gt;/, ">", text)
  gsub(/&amp;/, "&", text)
  return text
}

function normalize(text) {
  text = decode(text)
  gsub(/[ \t\r\n]+/, " ", text)
  sub(/^ /, "", text)
  sub(/ $/, "", text)
  sub(/\(\)$/, "", text)
  return text
}
