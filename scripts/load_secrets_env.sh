#!/bin/bash
# Print export assignments from a secrets env file without leaking values or
# keeping stray quotes. Lanes source secrets.env files whose values may be
# written quoted (KEY="value"); a quoted value delivered verbatim fails
# authentication (e.g. Bearer "tgp..." returns HTTP 401), so surrounding quotes
# are stripped.
#
# Usage (the script only prints; nothing is exported in its own process):
#
#   eval "$(bash scripts/load_secrets_env.sh ~/Documents/secrets.env)"
#   eval "$(bash scripts/load_secrets_env.sh secrets.env CW_KEY_ID CW_KEY_SECRET)"
#
# Key names never carry secrets; values stay out of argv and the terminal.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 SECRETS_FILE [KEY ...]" >&2
  exit 2
fi

SECRETS_FILE=$1
shift

if [[ ! -f "$SECRETS_FILE" ]]; then
  echo "load_secrets_env: no such file: $SECRETS_FILE" >&2
  exit 1
fi

want_key() {
  local key=$1
  if [[ $# -eq 1 ]]; then
    return 0  # no filter given: every key is wanted
  fi
  local candidate
  for candidate in "${@:2}"; do
    if [[ "$candidate" == "$key" ]]; then
      return 0
    fi
  done
  return 1
}

strip_surrounding_quotes() {
  local value=$1
  if [[ ${#value} -ge 2 ]]; then
    case $value in
      '"'*) [[ $value == *'"' ]] && value=${value:1:${#value}-2} ;;
      "'"*) [[ $value == *"'" ]] && value=${value:1:${#value}-2} ;;
    esac
  fi
  printf '%s' "$value"
}

while IFS= read -r line || [[ -n "$line" ]]; do
  line=${line%$'\r'}
  [[ -z "${line//[[:space:]]/}" ]] && continue
  [[ "$line" == *#* ]] && [[ "$line" =~ ^[[:space:]]*"#" ]] && continue
  if [[ "$line" == export[[:space:]]* ]]; then
    line=${line#export}
    line=${line#"${line%%[![:space:]]*}"}
  fi
  key=${line%%=*}
  key=${key//[[:space:]]/}
  [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
  want_key "$key" "$@" || continue
  value=$(strip_surrounding_quotes "${line#*=}")
  printf 'export %s=%q\n' "$key" "$value"
done < "$SECRETS_FILE"
