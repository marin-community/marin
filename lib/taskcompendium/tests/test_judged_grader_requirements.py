# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Judged script graders grade on the local backend without guest network egress.

The judge relay serves the judge over the machine's own loopback, so a judged script grader does
not declare the ``network`` capability. The curated evaluation deployment offers only the local
backend, which provides this loopback only under ``network=deny``.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend, CommandSemantics, MachineCapability, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec, machine_spec

from taskcompendium.importers.evalchemy.facts_grounding import convert_facts_grounding
from taskcompendium.importers.evalchemy.frontierscience import convert_research
from taskcompendium.importers.evalchemy.math import convert_olympiad
from taskcompendium.models import EnvironmentRequirements, TaskSpec, grader_environment
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow, Source
from taskcompendium.runtime.grading import required_verifier_capabilities

GRADER_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    packages_lock="/fixtures/judge-grader.lock",
)
SOURCE = Source(dataset="fixture", revision="1", row="fixture:0", importer_revision="1")
FACTS_ROW = {
    "source_index": 0,
    "system_instruction": "Answer only from the document.",
    "user_request": "What colour is the sky?",
    "context_document": "The sky is blue.",
    "full_prompt": "Answer only from the document.\n\nWhat colour is the sky?\n\nThe sky is blue.",
    "domain": "Science",
    "type": "Grounded",
    "high_level_type": "Grounded",
}
CONVERTERS: tuple[tuple[Callable[[RawRow, ConversionContext], TaskSpec], dict[str, Any]], ...] = (
    (convert_facts_grounding, FACTS_ROW),
    (convert_research, {"problem": "Find x.", "answer": "x = {2}", "subject": "Physics"}),
    (partial(convert_olympiad, judged=True), {"problem": "Find x.", "answer": "$2$"}),
)


@pytest.mark.parametrize(
    "convert,data",
    CONVERTERS,
    ids=("facts-grounding", "frontierscience-research", "olympiad-judged"),
)
def test_a_judged_script_grader_matches_the_local_backend(
    convert: Callable[[RawRow, ConversionContext], TaskSpec], data: dict[str, Any]
) -> None:
    context = ConversionContext(inputs={}, grader_environment=GRADER_ENVIRONMENT)
    task = convert(RawRow("fixture-0", SOURCE, data), context)
    environment = grader_environment(task.grader)
    assert environment is not None
    spec = machine_spec(
        environment,
        MachineRuntimeSpec(
            network=NetworkPolicy.DENY,
            cpus=None,
            memory_mb=None,
            storage_mb=None,
            gpus=0,
            startup_timeout=600,
            cleanup_timeout=600,
        ),
        required_capabilities=required_verifier_capabilities(task),
    )
    assert MachineCapability.NETWORK not in spec.capabilities
    ShellboxConfig(order=(Backend.LOCAL,)).context().check(spec)
