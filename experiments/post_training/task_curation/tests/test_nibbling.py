# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Nibbling environments' packages convert to tasks that keep the package's prompt and grading."""

import io
import json
import tarfile

import pytest
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.daytona.snapshot import validate_dockerfile
from taskcompendium.models import TextMessage
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.nibbling import exact_math, swe_issue_fix
from experiments.post_training.task_curation.datasets.nibbling.packages import package_rows
from experiments.post_training.task_curation.tests.conversion import converted_task, fixture_context

EXACT_MATH_CONFIG = """
schema_version = "1.4"

[metadata]
family_id = "{family}"
difficulty = "hard"
"""


def archive_row(path, name, files):
    """The row the source reads from a package archive stored as the repository stores it."""
    archive = path / f"{name}.tar.gz"
    with tarfile.open(archive, mode="w:gz") as package:
        for file, content in files.items():
            member = tarfile.TarInfo(f"tasks/{name}/{file}")
            member.size = len(content.encode())
            package.addfile(member, io.BytesIO(content.encode()))
    (row,) = package_rows(StoragePath(str(archive)), fixture_context(exact_math.sources()[0].config))
    return row


def exact_math_row(path, *, family="ieee_rounding_trap"):
    return archive_row(
        path,
        "fixture-01",
        {
            "instruction.md": "Evaluate 1/3 + 1/3.\n\nOutput only the final answer.\n",
            "task.toml": EXACT_MATH_CONFIG.format(family=family),
            "tests/verify.py": "verify",
            "tests/grading.py": "grading",
            "tests/harbor_verify.py": "checks the submission terminal's trace",
            "tests/question.json": json.dumps({"reference_answer": "2/3"}),
            "solution/solve.sh": "/usr/local/bin/bash --oracle-submit '2/3'",
        },
    )


def test_exact_math_shows_the_solver_only_the_instruction(tmp_path):
    training, _ = exact_math.sources()
    task = converted_task(training.config, exact_math_row(tmp_path))

    assert task.context.events == (
        TextMessage(role="user", content="Evaluate 1/3 + 1/3.\n\nOutput only the final answer.\n"),
    )
    assert not task.resources.worker and not task.resources.all
    assert {file.path for file in task.resources.verifier} == {"verify.py", "grading.py", "question.json"}
    assert exact_math.reference_answer(task).event.content == "2/3"
    question = next(file for file in task.resources.verifier if file.path == "question.json")
    assert json.loads(resource_bytes(question)) == {"reference_answer": "2/3"}


def test_package_rows_can_be_recorded_as_json(tmp_path):
    row = exact_math_row(tmp_path)

    assert json.loads(json.dumps(row)) == row


@pytest.mark.parametrize("family, held_out", [("ieee_rounding_trap", False), ("optimal_sor_parameter", True)])
def test_exact_math_places_a_family_in_one_split(tmp_path, family, held_out):
    row = exact_math_row(tmp_path, family=family)
    selected = [source.config.source.select(row, fixture_context(source.config)) for source in exact_math.sources()]

    assert selected == [not held_out, held_out]


SWE_CONFIG = """
schema_version = "1.4"

[metadata]
repo = "owner/project"

[verifier]
environment_mode = "separate"

[environment]
network_mode = "no-network"
workdir = "/project"
"""


def test_swe_rebench_images_build_where_add_is_refused(tmp_path):
    base = "docker.io/swerebenchv2/project@sha256:" + "a" * 64
    install = f"RUN tar -xzf {swe_issue_fix.GRADER_PYTHON_ARCHIVE} -C /opt\n"
    row = archive_row(
        tmp_path,
        "owner__project-1",
        {
            "instruction.md": "Fix the bug.",
            "task.toml": SWE_CONFIG,
            "environment/Dockerfile": f"FROM {base}\n{swe_issue_fix.GRADER_PYTHON_ADD}{install}WORKDIR /project\n",
            "tests/test.sh": "echo 1 > /logs/verifier/reward.txt",
            "solution/solve.sh": "true",
        },
    )
    source = next(source for source in swe_issue_fix.sources() if source.config.name.endswith("swe-rebench-recent"))

    task = converted_task(source.config, row)

    build = task.environment_requirements.docker_build
    dockerfile = next(resource_bytes(file).decode() for file in build.files if file.path == "Dockerfile")
    validate_dockerfile(dockerfile)
    stage, image = dockerfile.split(f"FROM {base}\n")
    assert swe_issue_fix.GRADER_PYTHON_URL in stage
    assert image.index("COPY --from=grader-python") < image.index(install)
