# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade one BioNeMo-SynClaw Litmus Tier 7 conversation.

Replays every ``submit_pathway`` call in the conversation through SynClaw's own validator and
scores the best accepted submission against the target exactly as the NeMo Gym verifier does:
1.0 for an exact reconstruction, else ``max_similarity_reward * similarity`` for an accepted
analogue, and 0 for no accepted submission.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rdkit import RDLogger
from synclaw.rollout.loop import call_local_tool
from synclaw.rollout.policy import (
    is_better_accepted_submission,
    submission_identical_to_target,
    submission_similarity_to_target,
    tool_argument_error,
)
from synclaw.tools.synthesis import SynthesisTools

META_PATH = Path("/tests/meta.json")
CONVERSATION_PATH = Path("/tests/conversation.json")
REWARD_PATH = Path("/logs/verifier/reward.json")
DB_PATH = Path("/opt/synclaw/synclaw.sqlite")


def submit_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Each submit_pathway call's arguments, or None when its arguments do not parse."""
    calls: list[dict[str, Any] | None] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or function.get("name") != "submit_pathway":
                continue
            raw = function.get("arguments")
            if isinstance(raw, dict):
                calls.append(raw)
                continue
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else None
            except json.JSONDecodeError:
                parsed = None
            calls.append(parsed if isinstance(parsed, dict) else None)
    return calls


def grade_messages(
    messages: list[dict[str, Any]], meta: dict[str, Any], *, db_path: Path | None = None
) -> dict[str, Any]:
    target = str(meta["target_smiles"])
    hide_target = bool(meta.get("hide_target_building_block", True))
    alpha = float(meta.get("max_similarity_reward", 0.5))
    tools = SynthesisTools(DB_PATH if db_path is None else db_path, hidden_target_smiles=target if hide_target else None)
    calls = submit_arguments(messages)
    best: dict[str, Any] | None = None
    best_identical: bool | None = None
    best_similarity: float | None = None
    last: dict[str, Any] | None = None
    for arguments in calls:
        if arguments is None:
            last = tool_argument_error("submit_pathway", "Could not parse tool arguments as a JSON object", {})
            continue
        last = call_local_tool(tools, "submit_pathway", arguments, target_smiles=target)
        if last.get("accepted") is True:
            similarity = submission_similarity_to_target(last, target)
            identical = submission_identical_to_target(last, target) is True
            if best is None or is_better_accepted_submission(identical, similarity, best_identical, best_similarity):
                best, best_identical, best_similarity = last, identical, similarity
    selected = best or last
    accepted = bool(selected and selected.get("accepted") is True)
    similarity = float(submission_similarity_to_target(selected, target) or 0.0)
    exact = submission_identical_to_target(selected, target) is True
    reward = 1.0 if exact else alpha * similarity * (1.0 if accepted else 0.0)
    final_smiles = selected.get("actual_final_smiles") if accepted and selected else None
    return {
        "reward": reward,
        "detail": {
            "submitted": selected is not None,
            "submission_calls": len(calls),
            "accepted": accepted,
            "similarity": similarity,
            "exact_reconstruction": exact,
            "target_hidden_from_stock": hide_target,
            "final_smiles": final_smiles,
        },
    }


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    messages = json.loads(CONVERSATION_PATH.read_text(encoding="utf-8"))
    if not isinstance(messages, list):
        raise ValueError("conversation.json must hold a chat message list")
    result = grade_messages(messages, meta)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(json.dumps(result, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
