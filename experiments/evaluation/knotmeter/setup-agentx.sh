#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

set -eu

cd "${IRIS_WORKDIR:-$PWD}"
agentx_venv="$PWD/.agentx-venv"
UV_PYTHON_PREFERENCE=system uv venv --allow-existing --python 3.12 "$agentx_venv"
uv pip sync --python "$agentx_venv/bin/python" --link-mode "${UV_LINK_MODE:-copy}" \
  experiments/evaluation/knotmeter/requirements-harness.txt
