#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${MARINA_IAP_TOKEN:?Missing Marina IAP token}"

for name in evaldash rl_progress; do
  app="infra/marina/apps/$name"
  record="$RUNNER_TEMP/rl-progress-$name-status.json"
  uv run --no-sync marina release-status "$app" --json > "$record"
  state=$(jq -r .state "$record")
  case "$state" in
    current) continue ;;
    different) ;;
    unrecorded)
      if [[ "$BOOTSTRAP_UNRECORDED" != true ]]; then
        echo "Inspect the legacy $name release before setting bootstrap_unrecorded." >&2
        exit 1
      fi ;;
    *) echo "Unexpected $name release state: $state" >&2; exit 1 ;;
  esac
  args=(--base-version "$(jq -r .version "$record")")
  if [[ "$DRY_RUN" == true ]]; then args+=(--dry-run); fi
  uv run --no-sync marina release "$app" "${args[@]}" --json > "$RUNNER_TEMP/rl-progress-$name-release.json"
done
