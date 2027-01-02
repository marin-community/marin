# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AI& TermGrade 1,004 Linux terminal tasks.

The ``task_source.jsonl`` config carries every task inline: instruction, setup script, pytest
verifier and expected test list. One shared base image provides the base verifier environment;
per-task setup runs from a private seed script and removes the hidden test copy before the agent
starts. The grader runs the task's released test script in the agent's container. Quarantined
tasks in ``tasks.jsonl`` are skipped.
"""

import json
from functools import lru_cache
from pathlib import Path

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "termgrade-environments"
REPO = "ai-and/termgrade-environments"
REVISION = "2b14e68e4cd06b5bd6cec002312a3b7317978ed5"
SOURCE_ID = source_identifier(SourceOrigin.AI_AND, DATASET, "train", None)
VERSION = "2026.12.24.1"
README_SHA256 = "e7ead5c934361e48c21ffcaf6ddc97936c7a363f8f14442b3341164b1070f58d"
TASKS_INPUT = "tasks"
TASKS_FILE = "tasks.jsonl"
WORKSPACE = "/app"
SETUP_PATH = "/setup_files/setup.sh"
DOCKERFILE = f"""FROM python:3.12.13-bookworm
RUN pip install --no-cache-dir pytest numpy
RUN apt-get update \\
 && apt-get install -y --no-install-recommends \\
      gzip coreutils findutils grep sed gawk file jq curl ca-certificates tmux \\
      asciinema \\
 && rm -rf /var/lib/apt/lists/*
WORKDIR {WORKSPACE}
ENV UV_INSTALL_DIR=/usr/local/bin
ENV UV_CACHE_DIR=/opt/uv/cache
RUN set -eux; \\
    (command -v uv >/dev/null 2>&1 || ( \\
        apt-get update \\
     && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl ca-certificates \\
     && curl -LsSf https://astral.sh/uv/0.10.11/install.sh | sh )); \\
    uv venv /opt/verifier_venv --python /usr/local/bin/python3 --system-site-packages; \\
    uv pip install --python /opt/verifier_venv pytest==8.4.1 pytest-json-ctrf==0.3.5; \\
    /opt/verifier_venv/bin/pytest --version; \\
    apt-get clean; rm -rf /var/lib/apt/lists/*
"""
# Let setup write its fixtures, then remove the hidden test copy and the setup script itself.
_SETUP_COMMAND = (
    f"mkdir -p {WORKSPACE} /tests /solution; "
    f"bash {SETUP_PATH} || true; "
    f"rm -f {SETUP_PATH} /tests/*.py; rm -rf /solution/*"
)


def license_receipt() -> LicenseReceipt:
    """The dataset card's Apache-2.0 license at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T15:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


@lru_cache(maxsize=4)
def _quarantined_tasks(path: str) -> frozenset[str]:
    tasks = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("quarantined"):
            tasks.add(str(row["task"]))
    return frozenset(tasks)


def _quarantined(context: ConversionContext) -> frozenset[str]:
    path = context.inputs[TASKS_INPUT] / TASKS_FILE
    return _quarantined_tasks(str(path))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    task_id = str(data.get("task") or "")
    if not task_id:
        return source_defect("missing_task_id", "task_source row has no task id")
    if task_id in _quarantined(context):
        return source_defect("quarantined_task", task_id)
    try:
        instruction = str(data["instruction"]).strip()
        setup_sh = str(data["setup_sh"])
        test_sh = str(data["test_sh"])
        test_outputs = str(data["test_outputs_py"])
        expected_tests = str(data.get("expected_tests_txt") or "")
        if not instruction or not setup_sh or not test_sh or not test_outputs:
            raise ValueError("empty instruction or verifier field")
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_termgrade_row", f"{task_id}: {error}")
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),)),
        capabilities=("shell", "filesystem"),
        working_directory=WORKSPACE,
        setup_commands=(_SETUP_COMMAND,),
        network=NetworkPolicy.ALLOW,
        offline_after_setup=True,
        cpus=2,
        memory_mb=4096,
        storage_mb=10240,
    )
    grader = ScriptGrader(
        argv=("bash", "/tests/test.sh"),
        cwd="/",
        placement=AgentMachine(),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=600.0,
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=environment,
        output_paths=(),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            worker=(inline_resource(SETUP_PATH.removeprefix("/"), setup_sh.encode()),),
            verifier=(
                inline_resource("test.sh", test_sh.encode()).model_copy(update={"mode": "0755"}),
                inline_resource("test_outputs.py", test_outputs.encode()),
                inline_resource("expected_tests.txt", expected_tests.encode()),
            ),
        ),
        tags=("agentic", "terminal"),
        labels={"termgrade_task": task_id},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.AI_AND,
                upstream_dataset=DATASET,
                upstream_name="TermGrade Environments",
                subset="train",
                build_path="TermGrade Linux terminal tasks intake",
                family="terminal",
                tags=("agentic", "terminal", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "1,004 Linux terminal tasks from task_source.jsonl with the released pytest verifier. "
                    "Quarantined tasks from tasks.jsonl are skipped; setup runs at sandbox start and "
                    "removes the hidden test copy."
                ),
            ),
            config=CurationRecipe(
                name="termgrade-environments-train",
                source=HfSource(REPO, REVISION, ("task_source.jsonl",), SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                inputs={TASKS_INPUT: HfSource(REPO, REVISION, (TASKS_FILE,), SourceFormat.JSONL)},
            ),
        )
    ]
