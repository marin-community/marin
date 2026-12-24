# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Baidu Frontier Research OfficeRL-500 Office-editing tasks, scored by OfficeRL-Rules.

The training parquet carries synthetic Word, Excel and PowerPoint editing tasks. Each row's
initial document is decoded from ``metadata.seed_files`` and staged under ``/seeds``; the setup
command copies it to ``/workspace`` for in-place editing. The grader runs OfficeRL's own
pure-Python OOXML rule engine at a pinned GitHub commit against ``/workspace/<target_name>``.
The validation split is not read.
"""

import base64
import binascii
import json
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext, InlineFile
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_defect, unsupported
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

DATASET = "OfficeRL-500"
REPO = "baidu-frontier-research/OfficeRL-500"
REVISION = "f6af880165628ee53ff3423dd45af20b043c3e23"
SOURCE_ID = source_identifier(SourceOrigin.BAIDU_FRONTIER_RESEARCH, DATASET, "train", None)
VERSION = "2026.12.24.1"
DEFAULT_RULES_SCRIPT = Path(__file__).with_name("officerl_grade.py")
README_SHA256 = "3255b782ffd056d05ccc067b268611a580f7a8a82686625aee66077022264d36"
OFFICERL_REPO = "https://github.com/baidu-frontier-research/OfficeRL"
OFFICERL_COMMIT = "45c6a0329c968ccd27c8b2516b4795317241a410"
OFFICERL_ARCHIVE_SHA256 = "17b6ef4aa17fb5d90a4768540a5e2c3bc9145d7cbfa1c70e42df1cb20258d114"
OFFICERL_ARCHIVE_URL = f"https://codeload.github.com/baidu-frontier-research/OfficeRL/tar.gz/{OFFICERL_COMMIT}"
DOCKERFILE = f"""FROM python:3.12.13-bookworm
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \\
      libreoffice-core libreoffice-writer libreoffice-calc libreoffice-impress \\
      poppler-utils fonts-dejavu-core ca-certificates curl \\
 && rm -rf /var/lib/apt/lists/* \\
 && pip install --no-cache-dir python-docx openpyxl python-pptx lxml pypdf Pillow \\
 && curl -fsSL "{OFFICERL_ARCHIVE_URL}" -o /tmp/officerl.tgz \\
 && echo "{OFFICERL_ARCHIVE_SHA256}  /tmp/officerl.tgz" | sha256sum -c - \\
 && tar -xzf /tmp/officerl.tgz -C /opt \\
 && mv /opt/OfficeRL-{OFFICERL_COMMIT}/officerl_rules /opt/officerl_rules \\
 && rm -rf /opt/OfficeRL-{OFFICERL_COMMIT} /tmp/officerl.tgz
WORKDIR /workspace
"""
GRADE_SCRIPT = DEFAULT_RULES_SCRIPT.read_text(encoding="utf-8")
GRADER = ScriptGrader(
    argv=("python3", "/tests/grade.py"),
    cwd="/",
    placement=AgentMachine(),
    answer_path=None,
    reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
    timeout=300.0,
)


def license_receipt() -> LicenseReceipt:
    """The dataset card's CC BY 4.0 data license at the pinned revision."""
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
                license_ids=["cc-by-4.0"],
                quoted_lines=["license: cc-by-4.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"OfficeRL metadata field {field} is not an object")
    return value


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        extra = _mapping(row.data["extra_info"], "extra_info")
        task = _mapping(extra["tools_kwargs"], "tools_kwargs")["task"]
        metadata = _mapping(task["metadata"], "metadata")
        messages = task.get("prompt") or row.data.get("prompt")
        if isinstance(messages, str):
            messages = json.loads(messages)
        prompt = next(
            message["content"] for message in messages if isinstance(message, dict) and message.get("role") == "user"
        )
        target_name = str(metadata["target_name"])
        relative = Path(target_name)
        if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 1:
            return source_defect("invalid_target_name", target_name)
        seeds = metadata["seed_files"]
        seed_bytes = None
        for seed in seeds:
            if str(seed.get("name")) != target_name:
                continue
            try:
                seed_bytes = base64.b64decode(str(seed["content_b64"]), validate=True)
            except (KeyError, ValueError, binascii.Error) as error:
                return source_defect("invalid_seed_file", f"{target_name}: {error}")
            break
        if seed_bytes is None:
            return source_defect("missing_seed_file", target_name)
        rules = json.loads(str(metadata["officerl_rules_task_json"]))
        if not isinstance(rules, dict):
            return source_defect("invalid_rules", "officerl_rules_task_json is not an object")
    except (KeyError, StopIteration, TypeError, ValueError, json.JSONDecodeError) as error:
        return unsupported("malformed_officerl_row", str(error))
    app = str(metadata.get("app") or "").lower() or "office"
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),)),
        capabilities=("shell", "filesystem"),
        working_directory="/workspace",
        setup_commands=(
            "mkdir -p /workspace /seeds && "
            f"cp /seeds/{target_name} /workspace/{target_name}",
        ),
    )
    verifier = (
        inline_resource("grade.py", GRADE_SCRIPT.encode()),
        inline_resource("rules.json", json.dumps(rules, allow_nan=False, sort_keys=True).encode()),
        inline_resource("meta.json", json.dumps({"target_name": target_name, "app": app}, sort_keys=True).encode()),
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=environment,
        output_paths=(f"/workspace/{target_name}",),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=GRADER,
        resources=ResourceGroups(
            worker=(inline_resource(f"seeds/{target_name}", seed_bytes),),
            verifier=verifier,
        ),
        tags=("agentic", "office", app),
        labels={"app": app, "office_rl_instance": str(metadata.get("instance_id") or "")},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BAIDU_FRONTIER_RESEARCH,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                subset="train",
                build_path="OfficeRL-500 synthetic Office editing intake",
                family="office-editing",
                tags=("agentic", "office", "ooxml", "license:cc-by-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "525 synthetic Word/Excel/PowerPoint editing tasks from officerl_500.parquet, scored by "
                    "the pinned baidu-frontier-research/OfficeRL OfficeRL-Rules engine. The initial "
                    "document is decoded from metadata.seed_files into /workspace; the validation split is not read."
                ),
            ),
            config=CurationRecipe(
                name="officerl-500-train",
                source=HfSource(REPO, REVISION, ("officerl_500.parquet",), SourceFormat.PARQUET),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        )
    ]
