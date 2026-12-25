# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Spreadsheet-RL Excel editing tasks, scored by LibreOffice recalculation against a target workbook.

The training parquet carries 5,925 ExcelForum editing tasks. Each row's workbook pair is read
from the pinned ``spreadsheets.zip`` archive; the input workbook is staged at ``/workspace/data.xlsx``
and the target workbook stays private in the verifier resources. The grader recalculates the
edited workbook with headless LibreOffice and compares the declared answer ranges against the
target values. The SpreadsheetBench evaluation parquet files are not read.
"""

import json
import zipfile
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    MissingArtifactPolicy,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Spreadsheet-RL"
REPO = "Spreadsheet-RL/Spreadsheet-RL"
REVISION = "e6a1764ce3e0b34bbd5ddd08328d12ad3dc8c952"
SOURCE_ID = source_identifier(SourceOrigin.SPREADSHEET_RL, DATASET, "train", None)
VERSION = "2026.12.25.1"
GRADE_SCRIPT = Path(__file__).with_name("spreadsheet_rl_grade.py").read_text(encoding="utf-8")
README_SHA256 = "9f318fb935f34ebce27a380798114aefb3dd7170bf6f11203bc5e60613baca5a"
WORKSPACE = "/workspace"
OFFICERL_COMMIT = "45c6a0329c968ccd27c8b2516b4795317241a410"
OFFICERL_ARCHIVE_SHA256 = "17b6ef4aa17fb5d90a4768540a5e2c3bc9145d7cbfa1c70e42df1cb20258d114"
OFFICERL_ARCHIVE_URL = f"https://codeload.github.com/baidu-frontier-research/OfficeRL/tar.gz/{OFFICERL_COMMIT}"
WORKBOOK_NAME = "data.xlsx"
WORKBOOK_ENTRY = "spreadsheets.zip"
SPREADSHEETS_INPUT = "spreadsheets"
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
WORKDIR {WORKSPACE}
"""


def _read_workbooks(context: ConversionContext, task_id: str) -> tuple[bytes, bytes]:
    path = context.inputs[SPREADSHEETS_INPUT] / WORKBOOK_ENTRY
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        return archive.read(f"{task_id}/input.xlsx"), archive.read(f"{task_id}/target.xlsx")


def license_receipt() -> LicenseReceipt:
    """The dataset card's CC BY-SA 4.0 data license at the pinned revision."""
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
                license_ids=["cc-by-sa-4.0"],
                quoted_lines=["license: cc-by-sa-4.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("Spreadsheet-RL prompt is not a message list")
    return value


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        extra = row.data["extra_info"]
        if isinstance(extra, str):
            extra = json.loads(extra)
        task_id = str(extra["id"])
        if str(extra.get("split") or "train") != "train":
            return source_defect("non_train_split", str(extra.get("split")))
        messages = _messages(row.data["prompt"])
        events = tuple(
            TextMessage(role=str(message["role"]), content=str(message["content"]))
            for message in messages
            if isinstance(message, dict) and message.get("role") in ("system", "user")
        )
        if not any(event.role == "user" for event in events):
            return source_defect("missing_user_prompt", task_id)
        answer_position = str(extra.get("answer_position") or "")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return source_defect("malformed_spreadsheet_row", str(error))
    try:
        input_bytes, target_bytes = _read_workbooks(context, task_id)
    except KeyError:
        return source_defect("missing_spreadsheet_row", task_id)
    workspace = WORKSPACE
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),)),
        capabilities=("shell", "filesystem"),
        working_directory=workspace,
        setup_commands=(
            f"mkdir -p {workspace} && " f"cp /setup_files/seeds/{WORKBOOK_NAME} {workspace}/{WORKBOOK_NAME}",
        ),
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_build=DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),)),
            ),
            artifacts=(
                VerifierArtifact(
                    source=f"{workspace}/{WORKBOOK_NAME}",
                    target=f"{workspace}/{WORKBOOK_NAME}",
                    kind=ArtifactKind.FILE,
                    missing=MissingArtifactPolicy.SKIP,
                ),
            ),
        ),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=600.0,
    )
    verifier = (
        inline_resource("grade.py", GRADE_SCRIPT.encode()),
        inline_resource("target.xlsx", target_bytes),
        inline_resource("meta.json", json.dumps({"answer_position": answer_position}, sort_keys=True).encode()),
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=events),
        environment_requirements=environment,
        output_paths=(f"{workspace}/{WORKBOOK_NAME}",),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            worker=(inline_resource(f"setup_files/seeds/{WORKBOOK_NAME}", input_bytes),),
            verifier=verifier,
        ),
        tags=("agentic", "spreadsheet", "excel"),
        labels={"spreadsheet_rl_id": task_id, "answer_position": answer_position},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SPREADSHEET_RL,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                subset="train",
                build_path="Spreadsheet-RL ExcelForum training intake",
                family="spreadsheet-editing",
                tags=("agentic", "spreadsheet", "excel", "license:cc-by-sa-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "5,925 ExcelForum training tasks from train_hermes.parquet with workbooks read from the "
                    "pinned spreadsheets.zip archive and scored by LibreOffice recalculation plus the "
                    "answer-range comparison. SpreadsheetBench evaluation splits are excluded. The task "
                    "image shares the LibreOffice base image used by OfficeRL-500."
                ),
            ),
            config=CurationRecipe(
                name="spreadsheet-rl-train",
                source=HfSource(REPO, REVISION, ("train_hermes.parquet",), SourceFormat.PARQUET),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                inputs={SPREADSHEETS_INPUT: HfSource(REPO, REVISION, (WORKBOOK_ENTRY,), SourceFormat.GENERATED)},
            ),
        )
    ]
