# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode terminus: an expert's Terminus-2 action in NVIDIA's Nemotron Terminal pivot release.

Ports NeMo Gym's string-only Terminus-2 verifier (``resources_servers/terminus_judge``), used by
``nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1``. The candidate is the reply's final text, which
must parse as the Terminus-2 agent parses it (:mod:`verifyit.terminus_reply`). Each reward carries
named components in ``detail["components"]`` (each 0.0 or 1.0), so a consumer can switch criteria
without regrading.
"""

from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from verifyit.grade import Reward, empty_output_policy, read_output, scored
from verifyit.spec import TerminusSpec
from verifyit.terminus_reply import TerminusReplyError, parse_terminus_reply

SIMILARITY_THRESHOLD = 0.9
"""NeMo's keystroke similarity threshold, the 90 in ``string_90``."""


def validate_terminus(spec: TerminusSpec) -> None:
    empty_output_policy(spec)


def grade_terminus_candidate(spec: TerminusSpec, text: str) -> Reward:
    """Score a Terminus-2 reply by keystroke similarity to the expert's action.

    The reply must parse and must declare the task complete when the expert did. The reward is
    ``string_90``: commands are present in both or neither, and the concatenated keystrokes are at
    least 0.9 similar. Components:

    - ``schema_completion``: the reply parses and does not leave a completed task unfinished.
    - ``exact_commands``: the same keystrokes, command by command.
    - ``string_90``: equal to the reward.
    """
    try:
        reply = parse_terminus_reply(text)
    except TerminusReplyError as error:
        return _reward("unparsed_reply", error=str(error))
    if spec.expected_task_complete and not reply.task_complete:
        return _reward("task_incomplete")
    if bool(spec.expected_keystrokes) != bool(reply.keystrokes):
        return _reward("commands_presence_differs", schema_completion=True, similarity=0.0)
    similarity = SequenceMatcher(None, "".join(spec.expected_keystrokes), "".join(reply.keystrokes)).ratio()
    similar = similarity >= SIMILARITY_THRESHOLD
    return _reward(
        "similar" if similar else "dissimilar",
        schema_completion=True,
        exact_commands=reply.keystrokes == spec.expected_keystrokes,
        similar=similar,
        similarity=similarity,
    )


def _reward(
    reason: str, *, schema_completion: bool = False, exact_commands: bool = False, similar: bool = False, **detail: Any
) -> Reward:
    components = {
        "schema_completion": float(schema_completion),
        "exact_commands": float(exact_commands),
        "string_90": float(similar),
    }
    return scored(float(similar), reason=reason, components=components, **detail)


def grade(spec: TerminusSpec, _tests_dir: Path, workspace: Path) -> Reward:
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    return grade_terminus_candidate(spec, text)
