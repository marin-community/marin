# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Image-local BioNeMo-SynClaw tool server.

Reads one JSON request per line from stdin and writes one JSON observation per line to stdout.
The process keeps the loaded SynClaw tool state across requests so the building-block fingerprint
index is read once per attempt. The request's pinned state must equal the image's state file.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from rdkit import RDLogger
from synclaw.rollout.loop import call_local_tool
from synclaw.rollout.policy import tool_argument_error
from synclaw.tools.contracts import REQUIRED_TOOL_NAMES, TOOL_NAMES
from synclaw.tools.synthesis import SynthesisTools

STATE_PATH = Path("/opt/synclaw/state.json")
DB_PATH = Path("/opt/synclaw/synclaw.sqlite")
IMAGE_STATE_FIELDS = (
    "implementation_revision",
    "synclaw_version",
    "emolecules_release",
    "database_sha256",
    "prompt_fingerprint",
    "hide_target_building_block",
    "max_similarity_reward",
)


def available_tools(state: dict[str, Any]) -> tuple[str, ...]:
    excluded = state.get("excluded_tools", [])
    if not isinstance(excluded, list) or any(not isinstance(name, str) for name in excluded):
        raise ValueError("excluded_tools must be a list of tool names")
    unknown = sorted(set(excluded) - set(TOOL_NAMES))
    if unknown:
        raise ValueError(f"Unknown SynClaw tools cannot be excluded: {unknown}")
    required = sorted(set(excluded) & REQUIRED_TOOL_NAMES)
    if required:
        raise ValueError(f"Required SynClaw tools cannot be excluded: {required}")
    if len(set(excluded)) != len(excluded):
        raise ValueError("excluded_tools must be unique")
    return tuple(name for name in TOOL_NAMES if name not in set(excluded))


def check_image_state(request_state: dict[str, Any], image_state: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(request_state, dict):
        raise ValueError("SynClaw task state must be an object")
    for field in IMAGE_STATE_FIELDS:
        if request_state.get(field) != image_state.get(field):
            raise ValueError(f"Requested SynClaw state differs from the immutable image state at {field!r}")
    target = request_state.get("target_smiles")
    if not isinstance(target, str) or not target:
        raise ValueError("SynClaw task state requires a non-empty target_smiles")
    available_tools(request_state)
    return request_state


def handle(request: dict[str, Any], image_state: dict[str, Any], tools: dict[str, SynthesisTools]) -> Any:
    state = check_image_state(request.get("state"), image_state)
    name = request.get("name")
    arguments = request.get("arguments")
    if not isinstance(name, str) or name not in available_tools(state):
        return {
            "valid": False,
            "error": "tool_not_available",
            "tool_name": name if isinstance(name, str) else None,
            "retryable": False,
        }
    if not isinstance(arguments, dict):
        return tool_argument_error(name, "Tool arguments must be a JSON object", {})
    target = state["target_smiles"]
    handler = tools.get(target)
    if handler is None:
        hide_target = bool(state.get("hide_target_building_block"))
        handler = SynthesisTools(DB_PATH, hidden_target_smiles=target if hide_target else None)
        tools[target] = handler
    return call_local_tool(handler, name, arguments, target_smiles=target)


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    image_state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    tools: dict[str, SynthesisTools] = {}
    saved_stdout = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        request = json.loads(line)
        result = handle(request, image_state, tools)
        os.write(saved_stdout, json.dumps(result, ensure_ascii=False).encode("utf-8") + b"\n")
    os.close(saved_stdout)


if __name__ == "__main__":
    main()
