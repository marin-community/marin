# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The folded Ultra tasks reproduce the measured pre-fold-to-folded reward deltas.

``grading_deltas.json`` records, for every reply in the pre-fold matrix, the reward the source
grader gave and the reward the generic verifyit modes give. The replay asserts the folded side;
``grading_golden.json`` holds the pre-fold judge and math contracts, which the replay compares as
parsed specifications so that a field later added to the table with its default value is not read as
a change. Lean entries need the Lean image and are not replayed here.
"""

import json
import os
from pathlib import Path

import pytest
from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB
from taskcompendium.models import verifyit_spec
from verifyit.spec import parse_spec

from experiments.post_training.task_curation.tests.local_grader import grade
from experiments.post_training.task_curation.tests.ultra_rows import (
    LEAN_COMPONENT,
    component_task,
    recorded_reply,
)

FIXTURES = Path(__file__).parent / "fixtures/nemotron_ultra"
GOLDEN = json.loads((FIXTURES / "grading_golden.json").read_text())
DELTAS = json.loads((FIXTURES / "grading_deltas.json").read_text())

pytestmark = [pytest.mark.docker, pytest.mark.timeout(600)]


@pytest.fixture(scope="module")
def lock() -> Path:
    """The lock the local grader image was built from; the replay is meaningless without it."""
    value = os.environ.get("ULTRA_GRADER_LOCK")
    if not value:
        pytest.skip("set ULTRA_GRADER_LOCK to the lock the local grader image was built from")
    return Path(value)


@pytest.mark.parametrize(
    "entry",
    [entry for entry in DELTAS["rewards"] if entry["after"] is not None],
    ids=lambda entry: f"{entry['component']}-{entry['reply'][:20]!r}",
)
def test_folded_grading_matches_the_measured_delta(entry, lock, machines):
    task = component_task(entry["component"], lock=lock)
    result = grade(task, recorded_reply(entry), machines, CODE_GRADER_MEMORY_MB)
    assert (result.status.value, result.reward) == (entry["status"], entry["after"]), result


@pytest.mark.parametrize("spec", GOLDEN["specs"], ids=lambda spec: spec["component"])
def test_judge_and_math_contracts_match_the_pre_fold_capture(spec):
    current = verifyit_spec(component_task(spec["component"]).grader)
    assert parse_spec(spec["spec"]) == current


@pytest.mark.parametrize(
    "entry",
    [entry for entry in DELTAS["rewards"] if entry["after"] is None],
    ids=lambda entry: f"{entry['component']}-{entry['reply'][:20]!r}",
)
def test_only_the_lean_entries_are_unreplayed(entry):
    assert entry["component"] == LEAN_COMPONENT
