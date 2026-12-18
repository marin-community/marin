# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The folded Ultra tasks reproduce the measured pre-fold-to-folded reward deltas.

``grading_deltas.json`` records, for every reply in the pre-fold matrix, the reward the source
grader gave and the reward the generic verifyit modes give. The replay asserts the folded side; the
judge and math rendered contracts must be unchanged. Lean entries need the Lean image and are not
replayed here.
"""

import json
import os
from pathlib import Path

import pytest
from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB
from taskcompendium.models import AssistantToolCalls, ConversationToolCall, TextMessage, verifyit_spec
from taskcompendium.pipeline.models import Reply
from verifyit.spec import render_spec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import pipeline_name
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.local_grader import grade
from experiments.post_training.task_curation.tests.ultra_rows import COMPONENT_ROWS, RECIPES

LOCK = Path(os.environ["ULTRA_GRADER_LOCK"]) if os.environ.get("ULTRA_GRADER_LOCK") else None
pytestmark = [
    pytest.mark.docker,
    pytest.mark.timeout(600),
    pytest.mark.skipif(LOCK is None, reason="set ULTRA_GRADER_LOCK to the lock the local grader image was built from"),
]

DELTAS = json.loads((Path(__file__).parent / "fixtures/nemotron_ultra/grading_deltas.json").read_text())
STRUCTURED_TOOL = "ultra_v3_agentic_rl_step73_structured_outputs_v2"


def task(path: str):
    blend = "mopd" if path == STRUCTURED_TOOL else "rlvr2"
    converted = converted_task(RECIPES[pipeline_name(blend, path)], COMPONENT_ROWS[path])
    placement = getattr(converted.grader, "placement", None)
    if placement is None:
        return converted
    environment = placement.environment.model_copy(update={"packages_lock": str(LOCK)})
    return converted.model_copy(
        update={
            "grader": converted.grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": environment})}
            )
        }
    )


def reply(entry: dict) -> Reply:
    if entry.get("tool_call"):
        calls = tuple(
            ConversationToolCall(call_id=call["call_id"], name=call["name"], arguments=call["arguments"])
            for call in entry["tool_call"]
        )
        return Reply(AssistantToolCalls(calls=calls))
    return Reply(TextMessage(role="assistant", content=entry["reply"]))


@pytest.mark.parametrize(
    "entry",
    [entry for entry in DELTAS["rewards"] if entry["after"] is not None],
    ids=lambda entry: f"{entry['component']}-{entry['reply'][:20]!r}",
)
def test_folded_grading_matches_the_measured_delta(entry, machines):
    result = grade(task(entry["component"]), reply(entry), machines, CODE_GRADER_MEMORY_MB)
    assert (result.status.value, result.reward) == (entry["status"], entry["after"]), result


@pytest.mark.parametrize("spec", DELTAS["specs"], ids=lambda spec: spec["component"])
def test_judge_and_math_contracts_are_unchanged(spec):
    assert render_spec(verifyit_spec(task(spec["component"]).grader)) == spec["spec"]


@pytest.mark.parametrize(
    "entry",
    [entry for entry in DELTAS["rewards"] if entry["after"] is None],
    ids=lambda entry: f"{entry['component']}-{entry['reply'][:20]!r}",
)
def test_unreplayed_entries_are_only_the_lean_image_cases(entry):
    assert "Lean image" in entry["note"]
