# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The slim chip-design and simulator environment declarations.

No build runs here: the suite checks what a build would rely on before it starts, so a declaration
that would pull a multi-GB base image, fetch a moving branch, or take over a step of the generated
Dockerfile fails before anyone spends a build on it.
"""

import re

import pytest

from experiments.post_training.task_curation.datasets.environments import (
    CHIP_LAYOUT_BUILD_ENVIRONMENT,
    CHIP_SIM_ENVIRONMENTS,
    CHIP_SYNTHESIS_BUILD_ENVIRONMENT,
)
from experiments.post_training.task_curation.environment import Placement, dockerfile_instructions, placement
from experiments.post_training.task_curation.images.build import BASE_IMAGE, dockerfile

CHIP_KEYS = ("chip-layout", "chip-synthesis")
BUILD_ENVIRONMENTS = {
    "chip-layout": CHIP_LAYOUT_BUILD_ENVIRONMENT,
    "chip-synthesis": CHIP_SYNTHESIS_BUILD_ENVIRONMENT,
}
SIMULATOR_KEYS = ("sim-physics", "sim-quantum")
GIT_FETCH = re.compile(r'git fetch -q --depth 1 (?P<url>\S+) "\$\{(?P<arg>[A-Z_]+)\}"')
COMMIT_ARG = re.compile(r"^ARG (?P<arg>[A-Z_]+)=(?P<sha>[0-9a-f]{40})$", re.MULTILINE)
PINNED_IMAGE = re.compile(r"cr\.hf\.co/open-athena/chip-graders@sha256:[0-9a-f]{64}")


@pytest.mark.parametrize("key", CHIP_KEYS)
def test_a_chip_family_runs_in_its_pinned_private_hf_image(key):
    environment = CHIP_SIM_ENVIRONMENTS[key]
    assert placement(environment) is Placement.IMAGE
    assert environment.image is not None and PINNED_IMAGE.fullmatch(environment.image)


@pytest.mark.parametrize("key", CHIP_KEYS)
def test_a_chip_family_build_recipe_builds_an_image(key):
    assert placement(BUILD_ENVIRONMENTS[key]) is Placement.BUILT_IMAGE


@pytest.mark.parametrize("key", SIMULATOR_KEYS)
def test_a_simulator_stack_runs_in_the_worker_without_an_image(key):
    assert placement(CHIP_SIM_ENVIRONMENTS[key]) is Placement.WORKER


@pytest.mark.parametrize("key", CHIP_KEYS)
def test_a_chip_image_starts_from_the_pinned_iris_task_base(key):
    generated = dockerfile(BUILD_ENVIRONMENTS[key])
    assert generated.startswith(f"FROM {BASE_IMAGE}\n")
    assert generated.count("FROM ") == 1


@pytest.mark.parametrize("key", CHIP_KEYS)
def test_a_fragment_only_adds_steps_the_generated_image_runs(key):
    environment = BUILD_ENVIRONMENTS[key]
    instructions = dockerfile_instructions(environment.dockerfile.read_text())
    assert set(instructions) <= {"ARG", "ENV", "RUN"}
    lines = dockerfile(environment).splitlines()
    fragment_start = next(index for index, line in enumerate(lines) if line.startswith("ARG "))
    lock_sync = next(index for index, line in enumerate(lines) if line.startswith("RUN uv pip sync"))
    assert fragment_start < lock_sync


@pytest.mark.parametrize("key", CHIP_KEYS)
def test_every_fragment_fetch_pins_the_commit_its_arg_names(key):
    text = BUILD_ENVIRONMENTS[key].dockerfile.read_text()
    declared = {match["arg"] for match in COMMIT_ARG.finditer(text)}
    assert {match["arg"] for match in GIT_FETCH.finditer(text)} == declared
    assert not re.search(r"git (clone|fetch)[^\n]*\b(main|master)\b", text)
