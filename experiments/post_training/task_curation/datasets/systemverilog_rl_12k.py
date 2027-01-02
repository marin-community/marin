# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AI-Institute-BSC/SystemVerilog-RL-12k's testbench tasks, graded by the maintained script.

Every published task grades one submitted testbench with a shared ``/tests/grade.py``: it compiles and
simulates the reference design and each supplied mutant, and scores the share of mutants the testbench
rejects. The supplied mutants are Yosys netlists of the reference design, flattened without its
parameters or internal hierarchy, so a testbench that overrides a parameter or probes a hierarchical
name -- both of which the published test plans call for -- compiles and passes against the reference
design and cannot elaborate against any mutant. The published script counted those mutants as
survivors, so 1,472 of the source's 10,563 tasks scored 0.0 for every testbench that passed the
reference design.

The pinned cohort is sealed: each row carries its own copy of the grader. ``repair_task`` installs the
maintained script and only where the row publishes the audited one, so a moved pin fails instead of
grading with different code. ``content_defects`` records the tasks whose own reference or grader
contract is broken, which the declaration drops rather than grades.
"""

import hashlib
import json
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from shellbox.machine import NetworkPolicy
from taskcompendium.models import EnvironmentRequirements, GraderMachine, ScriptGrader, TaskSpec
from taskcompendium.pipeline.models import NormalizedTask, field_change
from taskcompendium.runtime.resources import inline_resource, resource_bytes

GRADER_PATH = "grade.py"
"""The verifier resource every task of this source grades with."""

GRADER_ARGV = ("python3", "/tests/grade.py")
"""The grading command every task of this source publishes."""

GRADE_SCRIPT = Path(__file__).with_name("systemverilog_rl_12k_grade.py")
"""The maintained grader, shipped verbatim as every admitted task's ``grade.py``."""

PUBLISHED_GRADER_SHA256 = "128ee61179dd102864629629af288be20750cfee4c91b1d9de918d470282e7e9"
"""The shared script the pinned cohort publishes, whose mutant scoring this repair replaces."""

DEFECTS_FILE = Path(__file__).with_name("systemverilog_rl_12k_defects.json")
"""The audit that records, per task, the defect that keeps its reference from grading."""


class ContentDefect(StrEnum):
    """Why a published task is ungradable whatever the submitted testbench does."""

    GOLDEN_SPEC_CONTRADICTION = "golden_spec_or_reference_contradiction"
    EQUIVALENT_MUTANT = "equivalent_mutant_impossible_to_reject"
    MIXED_GOLDEN_VERDICT = "mixed_golden_verdict"
    GOLDEN_DUT_UNCOMPILABLE = "golden_dut_uncompilable"


@lru_cache(maxsize=1)
def content_defects() -> dict[str, str]:
    """Each dropped task id, mapped to the typed defect its audit found."""
    document = json.loads(DEFECTS_FILE.read_text())
    defects = {entry["task_id"]: ContentDefect(entry["reason"]).value for entry in document["defects"]}
    if len(defects) != len(document["defects"]):
        raise ValueError(f"{DEFECTS_FILE.name} lists a task twice")
    return defects


def repair_task(document: str) -> NormalizedTask:
    """Read a published task, installing the maintained grader in place of the audited one."""
    task = TaskSpec.model_validate_json(document)
    grader = task.grader
    if not isinstance(grader, ScriptGrader) or tuple(grader.argv) != GRADER_ARGV:
        raise ValueError(f"{task.id}: the published task does not grade with {GRADER_ARGV}")
    published = [resource for resource in task.resources.verifier if resource.path == GRADER_PATH]
    if len(published) != 1:
        raise ValueError(f"{task.id}: the published task ships {len(published)} {GRADER_PATH} verifier resources")
    digest = hashlib.sha256(resource_bytes(published[0])).hexdigest()
    if digest != PUBLISHED_GRADER_SHA256:
        raise ValueError(
            f"{task.id}: the published {GRADER_PATH} is {digest}, not the audited {PUBLISHED_GRADER_SHA256}"
        )
    script = GRADE_SCRIPT.read_bytes()
    verifier = tuple(
        inline_resource(GRADER_PATH, script) if resource.path == GRADER_PATH else resource
        for resource in task.resources.verifier
    )
    environment = _offline_after_setup(task.environment_requirements)
    grader = task.grader
    placement = getattr(grader, "placement", None)
    if isinstance(placement, GraderMachine) and placement.environment is not None:
        grader_env = _offline_after_setup(placement.environment)
        if grader_env is not placement.environment:
            grader = grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": grader_env})}
            )
    repaired = task.model_copy(
        update={
            "resources": task.resources.model_copy(update={"verifier": verifier}),
            "environment_requirements": environment,
            "grader": grader,
        }
    )
    changes = list(
        field_change(
            f"resources.verifier.{GRADER_PATH}",
            original=PUBLISHED_GRADER_SHA256,
            replacement=hashlib.sha256(script).hexdigest(),
            reason="Install the maintained SystemVerilog mutant grader",
        )
    )
    if environment is not task.environment_requirements:
        changes.extend(
            field_change(
                "environment_requirements.offline_after_setup",
                original="false",
                replacement="true",
                reason="SystemVerilog verifies offline after its image setup",
            )
        )
    if grader is not task.grader:
        changes.extend(
            field_change(
                "grader.placement.environment.offline_after_setup",
                original="false",
                replacement="true",
                reason="SystemVerilog verifies offline after its image setup",
            )
        )
    return NormalizedTask(repaired, tuple(changes))


def _offline_after_setup(environment: EnvironmentRequirements) -> EnvironmentRequirements:
    """Turn a declared network allowance into setup-only access after the environment image is built."""
    if environment.network is NetworkPolicy.ALLOW and not environment.offline_after_setup:
        return environment.model_copy(update={"offline_after_setup": True})
    return environment
