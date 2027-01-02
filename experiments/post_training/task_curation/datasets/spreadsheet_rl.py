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
import re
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

from experiments.post_training.task_curation.datasets.spreadsheet_rl_positions import (
    format_positions,
    parse_answer_positions,
    workbook_sheet_names,
)
from experiments.post_training.task_curation.datasets.spreadsheet_rl_repairs import repair_workbook_metadata
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Spreadsheet-RL"
REPO = "Spreadsheet-RL/Spreadsheet-RL"
REVISION = "e6a1764ce3e0b34bbd5ddd08328d12ad3dc8c952"
SOURCE_ID = source_identifier(SourceOrigin.SPREADSHEET_RL, DATASET, "train", None)
VERSION = "2027.01.01.1"
GRADE_SCRIPT = Path(__file__).with_name("spreadsheet_rl_grade.py").read_text(encoding="utf-8")
POSITIONS_SCRIPT = Path(__file__).with_name("spreadsheet_rl_positions.py").read_text(encoding="utf-8")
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


TARGET_ERROR_VALUE_DROP_SOURCE_IDS = frozenset(
    {
        "spreadsheetbench/spreadsheet/1_33094",
        "spreadsheetbench/spreadsheet/2_33094",
        "spreadsheetbench/spreadsheet/3_33094",
        "spreadsheetbench/spreadsheet/1_33157",
        "spreadsheetbench/spreadsheet/2_33157",
    }
)

REPAIR_SOURCE_IDS = TARGET_ERROR_VALUE_DROP_SOURCE_IDS | frozenset(
    {
        "spreadsheetbench/spreadsheet/1_105-13",
        "spreadsheetbench/spreadsheet/1_115-31",
        "spreadsheetbench/spreadsheet/1_122-39",
        "spreadsheetbench/spreadsheet/1_124-46",
        "spreadsheetbench/spreadsheet/1_130-3",
        "spreadsheetbench/spreadsheet/1_130-9",
        "spreadsheetbench/spreadsheet/1_141-20",
        "spreadsheetbench/spreadsheet/1_147-7",
        "spreadsheetbench/spreadsheet/1_156-14",
        "spreadsheetbench/spreadsheet/1_164-22",
        "spreadsheetbench/spreadsheet/1_170-13",
        "spreadsheetbench/spreadsheet/1_172-10",
        "spreadsheetbench/spreadsheet/1_184-45",
        "spreadsheetbench/spreadsheet/1_184-6",
        "spreadsheetbench/spreadsheet/1_188-47",
        "spreadsheetbench/spreadsheet/1_196-35",
        "spreadsheetbench/spreadsheet/1_247-24",
        "spreadsheetbench/spreadsheet/1_374-9",
        "spreadsheetbench/spreadsheet/1_37456",
        "spreadsheetbench/spreadsheet/1_41801",
        "spreadsheetbench/spreadsheet/1_450-9",
        "spreadsheetbench/spreadsheet/1_45181",
        "spreadsheetbench/spreadsheet/1_488-14",
        "spreadsheetbench/spreadsheet/1_52763",
        "spreadsheetbench/spreadsheet/1_532-3",
        "spreadsheetbench/spreadsheet/1_575-15",
        "spreadsheetbench/spreadsheet/1_7-5",
        "spreadsheetbench/spreadsheet/1_73-45",
        "spreadsheetbench/spreadsheet/1_99-24",
        "spreadsheetbench/spreadsheet/1_CF_25745",
        "spreadsheetbench/spreadsheet/2_105-13",
        "spreadsheetbench/spreadsheet/2_115-31",
        "spreadsheetbench/spreadsheet/2_122-39",
        "spreadsheetbench/spreadsheet/2_124-46",
        "spreadsheetbench/spreadsheet/2_130-3",
        "spreadsheetbench/spreadsheet/2_130-9",
        "spreadsheetbench/spreadsheet/2_141-20",
        "spreadsheetbench/spreadsheet/2_147-7",
        "spreadsheetbench/spreadsheet/2_156-14",
        "spreadsheetbench/spreadsheet/2_164-22",
        "spreadsheetbench/spreadsheet/2_170-13",
        "spreadsheetbench/spreadsheet/2_172-10",
        "spreadsheetbench/spreadsheet/2_184-45",
        "spreadsheetbench/spreadsheet/2_184-6",
        "spreadsheetbench/spreadsheet/2_188-47",
        "spreadsheetbench/spreadsheet/2_196-35",
        "spreadsheetbench/spreadsheet/2_247-24",
        "spreadsheetbench/spreadsheet/2_248-48",
        "spreadsheetbench/spreadsheet/2_374-9",
        "spreadsheetbench/spreadsheet/2_37456",
        "spreadsheetbench/spreadsheet/2_41801",
        "spreadsheetbench/spreadsheet/2_450-9",
        "spreadsheetbench/spreadsheet/2_45181",
        "spreadsheetbench/spreadsheet/2_488-14",
        "spreadsheetbench/spreadsheet/2_49237",
        "spreadsheetbench/spreadsheet/2_52763",
        "spreadsheetbench/spreadsheet/2_532-3",
        "spreadsheetbench/spreadsheet/2_575-15",
        "spreadsheetbench/spreadsheet/2_7-5",
        "spreadsheetbench/spreadsheet/2_73-45",
        "spreadsheetbench/spreadsheet/2_99-24",
        "spreadsheetbench/spreadsheet/2_CF_25745",
        "spreadsheetbench/spreadsheet/3_105-13",
        "spreadsheetbench/spreadsheet/3_115-31",
        "spreadsheetbench/spreadsheet/3_122-39",
        "spreadsheetbench/spreadsheet/3_124-46",
        "spreadsheetbench/spreadsheet/3_130-3",
        "spreadsheetbench/spreadsheet/3_130-9",
        "spreadsheetbench/spreadsheet/3_141-20",
        "spreadsheetbench/spreadsheet/3_147-7",
        "spreadsheetbench/spreadsheet/3_156-14",
        "spreadsheetbench/spreadsheet/3_164-22",
        "spreadsheetbench/spreadsheet/3_170-13",
        "spreadsheetbench/spreadsheet/3_172-10",
        "spreadsheetbench/spreadsheet/3_184-45",
        "spreadsheetbench/spreadsheet/3_184-6",
        "spreadsheetbench/spreadsheet/3_188-47",
        "spreadsheetbench/spreadsheet/3_196-35",
        "spreadsheetbench/spreadsheet/3_247-24",
        "spreadsheetbench/spreadsheet/3_248-48",
        "spreadsheetbench/spreadsheet/3_34435",
        "spreadsheetbench/spreadsheet/3_374-9",
        "spreadsheetbench/spreadsheet/3_37456",
        "spreadsheetbench/spreadsheet/3_41801",
        "spreadsheetbench/spreadsheet/3_450-9",
        "spreadsheetbench/spreadsheet/3_45181",
        "spreadsheetbench/spreadsheet/3_488-14",
        "spreadsheetbench/spreadsheet/3_52763",
        "spreadsheetbench/spreadsheet/3_532-3",
        "spreadsheetbench/spreadsheet/3_56953",
        "spreadsheetbench/spreadsheet/3_575-15",
        "spreadsheetbench/spreadsheet/3_7-5",
        "spreadsheetbench/spreadsheet/3_73-45",
        "spreadsheetbench/spreadsheet/3_99-24",
        "spreadsheetbench/spreadsheet/3_CF_25745",
        "spreadsheetbench_2/Debugging/04_01",
        "spreadsheetbench_2/Debugging/04_02",
        "spreadsheetbench_2/Debugging/04_03",
        "spreadsheetbench_2/Debugging/04_04",
        "spreadsheetbench_2/Debugging/04_05",
        "spreadsheetbench_2/Debugging/04_06",
        "spreadsheetbench_2/Debugging/04_07",
        "spreadsheetbench_2/Debugging/04_08",
        "spreadsheetbench_2/Debugging/04_09",
        "spreadsheetbench_2/Debugging/04_10",
        "spreadsheetbench_2/Financial_Model/02_01",
        "spreadsheetbench_2/Financial_Model/02_02",
        "spreadsheetbench_2/Financial_Model/02_03",
        "spreadsheetbench_2/Financial_Model/02_04",
        "spreadsheetbench_2/Financial_Model/02_05",
        "spreadsheetbench_2/Financial_Model/14_01",
        "spreadsheetbench_2/Financial_Model/14_02",
        "spreadsheetbench_2/Financial_Model/14_03",
        "spreadsheetbench_2/Financial_Model/14_04",
        "spreadsheetbench_2/Financial_Model/14_05",
    }
)

DUPLICATE_TASK_LOCATORS = frozenset(
    {
        "test_2_qwen3_coder.parquet:14",
        "test_2_qwen3_coder.parquet:15",
        "test_2_qwen3_coder.parquet:199",
        "test_2_qwen3_coder.parquet:223",
        "test_2_qwen3_coder.parquet:224",
        "test_2_qwen3_coder.parquet:229",
        "test_2_qwen3_coder.parquet:230",
        "test_2_qwen3_coder.parquet:256",
        "test_2_qwen3_coder.parquet:259",
        "test_2_qwen3_coder.parquet:267",
        "test_2_qwen3_coder.parquet:270",
        "test_2_qwen3_coder.parquet:290",
        "test_2_qwen3_coder.parquet:4",
        "test_2_qwen3_coder.parquet:50",
        "test_2_qwen3_coder.parquet:51",
        "test_2_qwen3_coder.parquet:57",
        "test_2_qwen3_coder.parquet:58",
        "test_2_qwen3_coder.parquet:6",
        "test_2_qwen3_coder.parquet:7",
        "test_2_qwen3_coder.parquet:89",
        "test_domain_qwen3_coder.parquet:176",
        "test_qwen3_coder.parquet:104",
        "test_qwen3_coder.parquet:105",
        "test_qwen3_coder.parquet:107",
        "test_qwen3_coder.parquet:113",
        "test_qwen3_coder.parquet:116",
        "test_qwen3_coder.parquet:118",
        "test_qwen3_coder.parquet:138",
        "test_qwen3_coder.parquet:182",
        "test_qwen3_coder.parquet:199",
        "test_qwen3_coder.parquet:211",
        "test_qwen3_coder.parquet:221",
        "test_qwen3_coder.parquet:226",
        "test_qwen3_coder.parquet:228",
        "test_qwen3_coder.parquet:234",
        "test_qwen3_coder.parquet:236",
        "test_qwen3_coder.parquet:24",
        "test_qwen3_coder.parquet:256",
        "test_qwen3_coder.parquet:260",
        "test_qwen3_coder.parquet:269",
        "test_qwen3_coder.parquet:27",
        "test_qwen3_coder.parquet:301",
        "test_qwen3_coder.parquet:342",
        "test_qwen3_coder.parquet:347",
        "test_qwen3_coder.parquet:350",
        "test_qwen3_coder.parquet:357",
        "test_qwen3_coder.parquet:386",
        "test_qwen3_coder.parquet:395",
        "test_qwen3_coder.parquet:396",
        "test_qwen3_coder.parquet:409",
        "test_qwen3_coder.parquet:415",
        "test_qwen3_coder.parquet:449",
        "test_qwen3_coder.parquet:45",
        "test_qwen3_coder.parquet:453",
        "test_qwen3_coder.parquet:456",
        "test_qwen3_coder.parquet:477",
        "test_qwen3_coder.parquet:489",
        "test_qwen3_coder.parquet:514",
        "test_qwen3_coder.parquet:521",
        "test_qwen3_coder.parquet:523",
        "test_qwen3_coder.parquet:546",
        "test_qwen3_coder.parquet:553",
        "test_qwen3_coder.parquet:559",
        "test_qwen3_coder.parquet:570",
        "test_qwen3_coder.parquet:59",
        "test_qwen3_coder.parquet:591",
        "test_qwen3_coder.parquet:594",
        "test_qwen3_coder.parquet:647",
        "test_qwen3_coder.parquet:65",
        "test_qwen3_coder.parquet:652",
        "test_qwen3_coder.parquet:80",
        "test_qwen3_coder.parquet:86",
        "test_qwen3_coder.parquet:90",
        "test_qwen3_coder.parquet:98",
    }
)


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


def _duplicate_locator(row: RawRow) -> str:
    locator = row.source.row.rsplit("/", 1)[-1]
    return locator


def _rewrite_target_prompt(content: str, positions: list[tuple[str, str]]) -> str:
    """Point the prompt at every position the repair recovered, not just the first.

    A repair can recover disjoint ranges; leaving the remaining ones as the source declared them
    would show the agent ranges the grader does not check, so both lines are rewritten from the full
    list. A single position reduces to the same rewrite as before.
    """
    sheets = ", ".join(dict.fromkeys(sheet for sheet, _ in positions))
    cell_ranges = ",".join(cell_range for _, cell_range in positions)
    content = re.sub(r"^Target sheet\(s\) not found in workbook:[^\n]*\n?", "", content, flags=re.MULTILINE)
    content = re.sub(r"^Target sheet: [^\n]*$", f"Target sheet: {sheets}", content, flags=re.MULTILINE)
    content = re.sub(r"^Target range\(s\): [^\n]*$", f"Target range(s): {cell_ranges}", content, flags=re.MULTILINE)
    content = re.sub(r"target ranges \([^)]*\)", f"target ranges ({format_positions(positions)})", content)
    return content


def _repaired_content(
    events: tuple[TextMessage, ...],
    raw_answer_position: str,
    input_bytes: bytes,
    target_bytes: bytes,
    task_id: str,
) -> tuple[tuple[TextMessage, ...], str, list[tuple[str, str]]] | ImportRejection:
    if task_id in REPAIR_SOURCE_IDS:
        repair = repair_workbook_metadata(raw_answer_position, input_bytes, target_bytes)
        if repair.source_defect is not None:
            return source_defect(repair.source_defect, repair.source_defect_detail or task_id)
        if repair.error_cells and task_id in TARGET_ERROR_VALUE_DROP_SOURCE_IDS:
            return source_defect("target_workbook_error_values", "; ".join(repair.error_cells))
        positions = list(repair.positions)
        answer_position = repair.answer_position
    else:
        sheet_names = workbook_sheet_names(target_bytes)
        positions = parse_answer_positions(raw_answer_position, sheet_names)
        answer_position = format_positions(positions)
    if answer_position != raw_answer_position:
        events = tuple(
            TextMessage(role=event.role, content=_rewrite_target_prompt(event.content, positions)) for event in events
        )
    return events, answer_position, positions


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        extra = row.data["extra_info"]
        if isinstance(extra, str):
            extra = json.loads(extra)
        task_id = str(extra["id"])
        if _duplicate_locator(row) in DUPLICATE_TASK_LOCATORS:
            return source_defect("duplicate_task_spec", f"{task_id} duplicates its retained representative")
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
        raw_answer_position = str(extra.get("answer_position") or "")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return source_defect("malformed_spreadsheet_row", str(error))
    try:
        input_bytes, target_bytes = _read_workbooks(context, task_id)
    except KeyError:
        return source_defect("missing_spreadsheet_row", task_id)
    repaired = _repaired_content(events, raw_answer_position, input_bytes, target_bytes, task_id)
    if isinstance(repaired, ImportRejection):
        return repaired
    events, answer_position, positions = repaired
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
        inline_resource("spreadsheet_rl_positions.py", POSITIONS_SCRIPT.encode()),
        inline_resource("target.xlsx", target_bytes),
        inline_resource(
            "meta.json",
            json.dumps(
                {
                    "answer_position": answer_position,
                    "positions": [{"sheet": sheet, "range": cell_range} for sheet, cell_range in positions],
                },
                sort_keys=True,
            ).encode(),
        ),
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
