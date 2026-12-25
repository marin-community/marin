# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
from collections import Counter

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
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets import seed155_vision_chat
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.sources import all_sources

DISPLAY_SETUP = "set -eu\nxdpyinfo >/dev/null\nnohup openbox >/tmp/cua-openbox.log 2>&1 </dev/null &\n"
WORKBOOK_CAPTURE = "python3 - <<'CAPTURE_WORKBOOK_PY'\nprint('capture')\nCAPTURE_WORKBOOK_PY\n"
CUA_GYM_DOCKERFILE = (
    "FROM python:3.12-slim-bookworm\n"
    "RUN apt-get update && apt-get install -y --no-install-recommends python3-tk fonts-dejavu-core dbus-x11 "
    "&& rm -rf /var/lib/apt/lists/*\n"
    "RUN pip install --no-cache-dir openpyxl==3.1.5 pyautogui==0.9.54\n"
)


def _cua_gym_task() -> TaskSpec:
    return TaskSpec(
        id="xlangai_cua_gym:test",
        context=ConversationInput(events=(TextMessage(role="user", content="Use the desktop tools."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", CUA_GYM_DOCKERFILE.encode()),)),
            setup_commands=(DISPLAY_SETUP, "python3 /home/user/initial_setup.py", WORKBOOK_CAPTURE),
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="test"),
        source=Source(dataset="open-athena/test", revision="rev", row="0", importer_revision="2026.12.24.2"),
        resources=ResourceGroups(worker=(inline_resource("home/user/initial_setup.py", b"print('init')"),)),
    )


EXPECTED_RELEASES = {
    "FineEnvs:geoguesser-tasks": (
        "open-athena/seed155-fineenvs-geoguesser-tasks",
        "0e9ad216eb5111a894a6f899a68a07077b568e67",
        3448,
        "6815290009c09925daa0f17072d33b212ebde68525695651207f3f749bb65563",
    ),
    "MBZUAI:medix-rl-data": (
        "open-athena/seed155-mbzuai-medix-rl-data",
        "24720f6b2835e10383f7d6de66113b13941b0f54",
        51010,
        "600797f8b691344c40d12071f4ecfb6c8289e6d09b81f6087a547fc2b7018869",
    ),
    "datajuicer:VeriSciQA": (
        "open-athena/seed155-datajuicer-verisciqa",
        "2eca1725bad66e6830aa6fee6cda64599effb613",
        20090,
        "b4f240ed6ecad805c5d4d4a9fd49c51a0e1f3919a82b36affc318ad16d872a57",
    ),
    "extreme1228:ScaleCUA": (
        "open-athena/seed155-extreme1228-scalecua",
        "f33f728736e79aecd7e0348c382bbd6df12e48c9",
        3048,
        "2d6a009c60e0b004a57f10b18bc048675fd6e6011a7d03307f80197fa6ab6618",
    ),
    "xlangai:CUA-Gym": (
        "open-athena/seed155-xlangai-cua-gym-repair-2fb25f65",
        "9ca94680c04e315958974026a6e2b8403ddce777",
        1758,
        "a9cf0d786176d13e6741140345ec437ea2f32b84e5785777349341189b2c6e3b",
    ),
}


def test_vision_sources_bind_pinned_canonical_releases_and_license_receipts():
    declared = all_sources()
    sources = seed155_vision_chat.sources()
    assert len(sources) == 5
    assert len({source.info.id for source in sources}) == len(sources)
    assert seed155_vision_chat.RELEASE_VERSION == "2026.12.24.2"
    rules = Counter()
    for source in sources:
        assert source.info.id in declared
        receipt = source.info.license_receipt
        assert receipt is not None
        dataset = source.dataset
        assert dataset is not None
        expected_repo, expected_revision, expected_rows, expected_readme_sha256 = EXPECTED_RELEASES[source.info.id]
        assert (dataset.name, dataset.revision) == (expected_repo, expected_revision)
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert receipt.evidence[0].url.endswith(f"/{dataset.revision}/README.md")
        assert receipt.evidence[0].sha256 == expected_readme_sha256
        assert source.config is not None
        assert source.config.version == seed155_vision_chat.RELEASE_VERSION
        if source.info.id == "xlangai:CUA-Gym":
            recipe = source.config
            assert isinstance(recipe, CurationRecipe)
            assert isinstance(recipe.source, HfSource)
            assert recipe.source.repo == dataset.name
            assert recipe.source.revision == dataset.revision
        else:
            cohort = source.config
            assert isinstance(cohort, PrebuiltCohort)
            assert cohort.expected_rows == expected_rows
        rules[check_license(receipt).rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 3, LicenseCheckRule.CUSTOM: 1, LicenseCheckRule.MISSING: 1})


def test_cua_gym_setup_is_staged_under_setup_files_for_the_start_probe():
    task = _cua_gym_task()
    repaired = seed155_vision_chat.convert_cua_gym_row(
        RawRow(id="0", source=task.source, data={"task_spec": task.model_dump_json()}),
        ConversionContext(inputs={}, grader_environment=None),
    )

    assert [resource.path for resource in repaired.resources.worker] == ["setup_files/initial_setup.py"]
    commands = repaired.environment_requirements.setup_commands
    assert len(commands) == 2
    assert commands[0] == DISPLAY_SETUP
    assert "python3 /setup_files/initial_setup.py" in commands[1]
    assert commands[1].endswith(WORKBOOK_CAPTURE)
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
