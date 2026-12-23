# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Nibbling environments' packages convert to tasks that keep the package's prompt and grading."""

import base64
import io
import json
import tarfile

import pytest
from rigging.filesystem.storage_path import StoragePath
from shellbox.backends.daytona.snapshot import validate_dockerfile
from taskcompendium.models import TextMessage
from taskcompendium.runtime.grading import JUDGE_RELAY_URL
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.stdio_mcp import StdioMcpServer
from verifyit.modes.grade_judge import API_KEY_ENV

from experiments.post_training.task_curation.datasets.nibbling import (
    causal_structure_lab,
    exact_math,
    multichallenge,
    structured_authoring,
    swe_issue_fix,
)
from experiments.post_training.task_curation.datasets.nibbling.packages import package_rows
from experiments.post_training.task_curation.tests.conversion import converted_task, fixture_context

EXACT_MATH_CONFIG = """
schema_version = "1.4"

[metadata]
family_id = "{family}"
difficulty = "hard"
"""


CAUSAL_CONFIG = """
schema_version = "1.4"
artifacts = ["/workspace/answer.json", "/audit/lab_ledger.jsonl"]

[metadata]
family_id = "chain"

[environment]
network_mode = "no-network"
workdir = "/workspace"

[[environment.mcp_servers]]
name = "task-tools"
transport = "stdio"
command = "python3"
args = ["/opt/task-tools/runtime.py"]

[agent]
user = "solver"

[verifier]
environment_mode = "separate"

[verifier.env]
CSL_INSTANCE_B64 = "{instance}"
"""
TOOL_REGISTRY = """
TOOLS = [{"name": "lab_sample", "description": "Draw rows.", "inputSchema": {"type": "object", "properties": {}}}]
raise RuntimeError("Converting a task must not run its registry")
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


def verifier_file(task, path):
    return resource_bytes(next(file for file in task.resources.verifier if file.path == path))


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
    assert json.loads(verifier_file(task, "question.json")) == {"reference_answer": "2/3"}


def test_package_rows_can_be_recorded_as_json(tmp_path):
    row = exact_math_row(tmp_path)

    assert json.loads(json.dumps(row)) == row


@pytest.mark.parametrize("family, held_out", [("ieee_rounding_trap", False), ("optimal_sor_parameter", True)])
def test_exact_math_places_a_family_in_one_split(tmp_path, family, held_out):
    row = exact_math_row(tmp_path, family=family)
    selected = [source.config.source.select(row, fixture_context(source.config)) for source in exact_math.sources()]

    assert selected == [not held_out, held_out]


def test_causal_lab_advertises_the_packages_tools_and_runs_its_server(tmp_path):
    instance = {"names": ["a", "b"], "named_edges": [["a", "b"]], "named_confounded": None}
    encoded = base64.b64encode(json.dumps(instance).encode()).decode()
    base = f"FROM python:3.11@sha256:{'0' * 64}\n"
    row = archive_row(
        tmp_path,
        "fixture-lab",
        {
            "instruction.md": "Recover the graph.\n",
            "task.toml": CAUSAL_CONFIG.format(instance=encoded),
            "environment/Dockerfile": base,
            "environment/task_tools.py": TOOL_REGISTRY,
            "tests/Dockerfile": base,
            "tests/test.sh": "true",
        },
    )

    task = converted_task(causal_structure_lab.sources()[0].config, row)

    server = StdioMcpServer.model_validate(task.environment_requirements.tool_providers["task-tools"].initial_state)
    assert server.command == ("python3", "/opt/task-tools/runtime.py")
    assert [(tool.name, tool.description) for tool in server.tools] == [("lab_sample", "Draw rows.")]


def test_graph_shape_ignores_names_but_not_structure():
    chain = causal_structure_lab.graph_shape(3, [(0, 1), (1, 2)], [])

    assert causal_structure_lab.graph_shape(3, [(2, 0), (0, 1)], []) == chain
    assert causal_structure_lab.graph_shape(3, [(0, 1), (0, 2)], []) != chain
    assert causal_structure_lab.graph_shape(3, [(0, 1)], [(1, 2)]) != chain
    assert causal_structure_lab.graph_shape(3, [(0, 1)], [(2, 1)]) == causal_structure_lab.graph_shape(
        3, [(0, 1)], [(1, 2)]
    )


def test_structured_authoring_judges_claims_through_the_run_endpoint(tmp_path):
    claims = {
        "model": "moonshotai/Kimi-K3",
        "base_url": "https://judge.example/v1",
        "key_env": "PACKAGE_KEY",
        "draws": 3,
    }
    row = archive_row(
        tmp_path,
        "fixture-authoring",
        {
            "instruction.md": "Write a quiz.\n",
            "task.toml": '[metadata]\narticle_pageid = 8\nsyntax_family = "xml-like"\noutput_type = "quiz"\n',
            "tests/verify.py": "verify",
            "tests/rulebook.json": json.dumps({"asks": ["one"], "claims": claims}),
        },
    )

    task = converted_task(structured_authoring.sources()[1].config, row)

    rulebook = json.loads(verifier_file(task, "rulebook.json"))
    assert rulebook["asks"] == ["one"] and rulebook["claims"]["draws"] == 3
    assert rulebook["claims"]["base_url"] == JUDGE_RELAY_URL
    assert rulebook["claims"]["key_env"] == API_KEY_ENV
    assert rulebook["claims"]["model"] == task.grader.judge.model


MULTICHALLENGE_GRADER = """
JUDGE_MODEL = "gpt-6-luna"
key = os.environ['OPENAI_API_KEY']
url = "https://api.openai.com/v1/responses"
"""


def multichallenge_row(path, grader):
    steps = [{"source": "user", "message": "Call me Sam."}, {"source": "agent", "message": "Hello Sam."}]
    return archive_row(
        path,
        "fixture-conversation",
        {
            "instruction.md": "Who am I?",
            "task.toml": '[metadata]\nquestion_id = "q1"\naxis = "INFERENCE_MEMORY"\n',
            "trajectory.json": json.dumps({"steps": steps}),
            "tests/grade.py": grader,
            "tests/item.json": json.dumps({"target_question": "Does the response say Sam?"}),
        },
    )


def test_multichallenge_continues_the_packaged_conversation(tmp_path):
    task = converted_task(multichallenge.sources()[0].config, multichallenge_row(tmp_path, MULTICHALLENGE_GRADER))

    assert [(event.role, event.content) for event in task.context.events] == [
        ("user", "Call me Sam."),
        ("assistant", "Hello Sam."),
        ("user", "Who am I?"),
    ]
    script = verifier_file(task, "grade.py").decode()
    assert f'"{JUDGE_RELAY_URL}/responses"' in script and f"['{API_KEY_ENV}']" in script
    assert f'"{task.grader.judge.model}"' in script


def test_multichallenge_refuses_a_grader_whose_endpoint_it_cannot_redirect(tmp_path):
    row = multichallenge_row(tmp_path, MULTICHALLENGE_GRADER.replace("api.openai.com", "other.example"))

    with pytest.raises(ValueError, match="exactly once"):
        converted_task(multichallenge.sources()[0].config, row)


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
