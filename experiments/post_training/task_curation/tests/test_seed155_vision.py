# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import re
from collections import Counter

import pytest
from finestore.rl.licenses import LicenseCheckRule, check_license
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets import seed155_vision
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

DISPLAY_SETUP = "set -eu\nxdpyinfo >/dev/null\nnohup openbox >/tmp/cua-openbox.log 2>&1 </dev/null &\n"
WORKBOOK_CAPTURE = "python3 - <<'CAPTURE_WORKBOOK_PY'\nprint('capture')\nCAPTURE_WORKBOOK_PY\n"
CUA_GYM_DOCKERFILE = (
    "FROM python:3.12-slim-bookworm\n"
    "RUN apt-get update && apt-get install -y --no-install-recommends python3-tk fonts-dejavu-core dbus-x11 "
    "&& rm -rf /var/lib/apt/lists/*\n"
    "RUN pip install --no-cache-dir openpyxl==3.1.5 pyautogui==0.9.54\n"
)


CUA_GYM_COMMANDS = (DISPLAY_SETUP, "python3 /home/user/initial_setup.py")
CUA_GYM_VALID_SETUP = "import openpyxl\nopenpyxl.Workbook().save('/home/user/out.xlsx')\n"


def _cua_gym_task(
    setup_commands: tuple[str, ...] = (*CUA_GYM_COMMANDS, WORKBOOK_CAPTURE),
    setup_script: str = CUA_GYM_VALID_SETUP,
) -> TaskSpec:
    return TaskSpec(
        id="xlangai_cua_gym:test",
        context=ConversationInput(events=(TextMessage(role="user", content="Use the desktop tools."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", CUA_GYM_DOCKERFILE.encode()),)),
            setup_commands=setup_commands,
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="test"),
        source=Source(dataset="open-athena/test", revision="rev", row="0", importer_revision="2026.12.24.2"),
        resources=ResourceGroups(worker=(inline_resource("home/user/initial_setup.py", setup_script.encode()),)),
    )


def test_vision_sources_bind_pinned_canonical_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_vision.sources()
    assert len(sources) == 5
    assert len({source.info.id for source in sources}) == len(sources)
    rules = Counter()
    for source in sources:
        assert source.info.id in declared
        receipt = source.info.license_receipt
        assert receipt is not None
        dataset = source.dataset
        assert dataset is not None
        assert dataset.name.startswith("open-athena/seed155-")
        assert re.fullmatch(r"[0-9a-f]{40}", dataset.revision)
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert receipt.evidence[0].url.endswith(f"/{dataset.revision}/README.md")
        if source.info.id == "xlangai:CUA-Gym":
            recipe = source.config
            assert isinstance(recipe, CurationRecipe)
            assert isinstance(recipe.source, HfSource)
            assert recipe.source.repo == dataset.name
            assert recipe.source.revision == dataset.revision
        else:
            cohort = source.config
            assert isinstance(cohort, PrebuiltCohort)
            assert cohort.expected_rows > 0
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 3, LicenseCheckRule.CUSTOM: 1, LicenseCheckRule.MISSING: 1})


def test_license_failing_sources_are_declared_but_never_selectable():
    """A cohort whose upstream license fails admission stays declared and out of selection."""
    runnable = runnable_sources()
    declared = {source.info.id: source for source in seed155_vision.sources()}
    excluded = {"MBZUAI:medix-rl-data", "extreme1228:ScaleCUA"}
    admitted = {"datajuicer:VeriSciQA", "FineEnvs:geoguesser-tasks", "xlangai:CUA-Gym"}

    for source_id in excluded:
        source = declared[source_id]
        assert EXCLUDED_TAG in source.info.tags
        assert source.declaration.status == "Excluded"
        assert source.name not in runnable
    for source_id in admitted:
        source = declared[source_id]
        assert EXCLUDED_TAG not in source.info.tags
        assert source.declaration.status == "Available"
        assert source.name in runnable


@pytest.mark.parametrize("has_workbook_capture", [False, True])
def test_cua_gym_setup_is_staged_under_setup_files_for_the_start_probe(has_workbook_capture):
    setup_commands = (*CUA_GYM_COMMANDS, WORKBOOK_CAPTURE) if has_workbook_capture else CUA_GYM_COMMANDS
    task = _cua_gym_task(setup_commands)
    repaired = seed155_vision.convert_cua_gym_row(
        RawRow(id="0", source=task.source, data={"task_spec": task.model_dump_json()}),
        ConversionContext(inputs={}, grader_environment=None),
    )

    assert [resource.path for resource in repaired.resources.worker] == ["setup_files/initial_setup.py"]
    commands = repaired.environment_requirements.setup_commands
    assert len(commands) == 2
    assert commands[0] == DISPLAY_SETUP
    assert "python3 /setup_files/initial_setup.py" in commands[1]
    if has_workbook_capture:
        assert commands[1].endswith(WORKBOOK_CAPTURE)
    else:
        assert commands[1] == "set -eu\npython3 /setup_files/initial_setup.py"
    assert "/setup_files/" not in commands[0]
    dockerfile = next(
        resource for resource in repaired.environment_requirements.docker_build.files if resource.path == "Dockerfile"
    )
    dockerfile_text = base64.b64decode(dockerfile.source.content_base64).decode()
    assert "RUN pip install --no-cache-dir openpyxl==3.1.5 pyautogui==0.9.54 ezodf==0.3.2 lxml==6.2.1\n" in (
        dockerfile_text
    )
    assert "python3-tk fonts-dejavu-core dbus-x11 procps chromium" in dockerfile_text
    assert "RUN ln -sf /usr/bin/chromium /usr/local/bin/google-chrome" in dockerfile_text


@pytest.mark.parametrize(
    ("setup_script", "expected_reason"),
    [
        ("import pymupdf\nprint('missing module')\n", "unsupported_setup_dependencies"),
        ("import subprocess\nsubprocess.Popen(['code', '/home/user'])\n", "unsupported_setup_binary"),
        ("while True:\n    pass\n", "unsupported_setup_interaction"),
        ("path = '/home/user/out.xlsx'\nprint(path)\n", "missing_workbook_creation"),
        ("print('/home/user/one.xlsx', '/home/user/two.xlsx')\n", "ambiguous_workbook_capture"),
    ],
)
def test_cua_gym_conversion_rejects_setups_the_image_cannot_run(setup_script, expected_reason):
    task = _cua_gym_task(setup_script=setup_script)
    rejected = seed155_vision.convert_cua_gym_row(
        RawRow(id="0", source=task.source, data={"task_spec": task.model_dump_json()}),
        ConversionContext(inputs={}, grader_environment=None),
    )

    assert isinstance(rejected, ImportRejection)
    assert rejected.kind == ImportFailureKind.UNSUPPORTED
    assert rejected.reason == expected_reason
    assert task.id in rejected.detail
