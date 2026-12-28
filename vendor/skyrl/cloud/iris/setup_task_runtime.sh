#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source cloud/iris/load_runtime_environment.sh
runtime_file="$(skyrl_task_runtime_file)"
profile="$1"
if [[ "$profile" == levanter ]]; then
  # Keep the patched JAX PJRT wheel in its own interpreter. The Ray actors
  # and vLLM engines continue to use the standard SkyRL training environment.
  root="$(cd ../.. && pwd)"
  UV_PROJECT_ENVIRONMENT="$root/.levanter" uv tool run --from "uv==$(cat .uv-version)" \
    --python "python$(cat .python-version)" --no-python-downloads uv sync --quiet \
    --project "$root" --package marin-core --extra gpu --extra dedup --frozen --no-default-groups --link-mode symlink
  profile=megatron
fi
bash cloud/iris/bootstrap_runtime.sh "$PWD" "$IRIS_VENV" "$runtime_file" "$profile" production

if (( $# > 1 )); then
  load_runtime_environment "$runtime_file"
  shift
  exec "$@"
fi
