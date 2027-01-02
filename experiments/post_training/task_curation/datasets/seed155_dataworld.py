# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired #155 DataWorld training slice on its pinned canonical TaskSpec release."""

from __future__ import annotations

import hashlib
from pathlib import Path

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AnswerType, TaskSpec, TextMessage, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, IntendedUse, RawRow, WorkspaceFiles

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM_REPO = "Zhanli-Li/DataWorld-Train-2k-part1"
UPSTREAM_REVISION = "aa827e1ef2406e6fc761bde263a7da083ccd2e42"
UPSTREAM_README_SHA256 = "1a07f0b253c8cbf0fc128311fd84d9f774f3485742edc7cb16ad16e8b4a96f74"
REPO = "open-athena/seed155-zhanli-li-dataworld-train-2k-part1-repair-20270102-v1"
REVISION = "4d57b0ae62c7181e2148e78bc5e407c4e8d74b77"
ROWS = 589
DATASET = "DataWorld-Train-2k-part1"
SOURCE_ID = source_identifier(SourceOrigin.ZHANLI_LI, DATASET, None, None)
VERSION = "2027.01.02.1"

ANSWER_PATH = "/app/answer.txt"
APP_DATA_PATH = "/app/data"
DATA_PREFLIGHT_COMMAND = 'test -d /app/data && test -n "$(find /app/data -type f -print -quit)"'
BROKEN_IMAGE_DIGEST = "08b5f47a1c4dd8c63e59faa37c6fbadd74f5f10c5fb9d9b6f6bfee859a496e59"
JUDGE_MAX_COMPLETION_TOKENS = 16384
JUDGE_INCOMPLETE_RETRY_TOKENS = 32768
TASK_CPUS = 4
TASK_MEMORY_MB = 8192
TASK_STORAGE_MB = 10240
EMPTY_ANSWER = b""


def license_receipt() -> LicenseReceipt:
    """The upstream Apache-2.0 card, bound to the canonical release's own pin."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2027-01-02T15:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{UPSTREAM_REPO}/blob/{UPSTREAM_REVISION}/README.md",
                kind="readme_license",
                sha256=UPSTREAM_README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def app_data_preflight(root: Path) -> tuple[str, ...]:
    """Return the sorted files under ``root/app/data``, failing on a missing or empty directory."""
    data = Path(root) / APP_DATA_PATH.lstrip("/")
    if not data.is_dir():
        raise ValueError(f"{APP_DATA_PATH} is missing under {root}")
    files = tuple(sorted(path.relative_to(data).as_posix() for path in data.rglob("*") if path.is_file()))
    if not files:
        raise ValueError(f"{APP_DATA_PATH} is empty under {root}")
    return files


def _image_digest(task: TaskSpec) -> str:
    image = task.environment_requirements.docker_image
    if not image or "@sha256:" not in image:
        raise ValueError(f"{task.id}: task image is not digest-pinned: {image!r}")
    return image.rsplit("@sha256:", 1)[1]


def validate_data_preflight(task: TaskSpec) -> None:
    """Reject a task whose image is the empty ``/app/data`` fallback or whose prompt omits it."""
    if _image_digest(task) == BROKEN_IMAGE_DIGEST:
        raise ValueError(f"{task.id}: uses the empty {APP_DATA_PATH} image {BROKEN_IMAGE_DIGEST}")
    prompt = "\n".join(event.content for event in task.context.events if isinstance(event, TextMessage))
    if APP_DATA_PATH not in prompt:
        raise ValueError(f"{task.id}: prompt does not declare {APP_DATA_PATH}")


def repair_task(task: TaskSpec) -> TaskSpec:
    """Apply the judge budget and captured-answer-file contract to one DataWorld task."""
    validate_data_preflight(task)
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or grader.mode != "judge":
        raise ValueError(f"{task.id}: expected a VerifyIt judge grader")
    parameters = dict(grader.parameters)
    if parameters.get("output") != ANSWER_PATH:
        raise ValueError(f"{task.id}: judge output {parameters.get('output')!r} is not {ANSWER_PATH}")
    parameters["max_completion_tokens"] = JUDGE_MAX_COMPLETION_TOKENS
    parameters["incomplete_retry_tokens"] = JUDGE_INCOMPLETE_RETRY_TOKENS
    environment = task.environment_requirements.model_copy(
        update={
            "cpus": TASK_CPUS,
            "memory_mb": TASK_MEMORY_MB,
            "storage_mb": TASK_STORAGE_MB,
            "network": NetworkPolicy.ALLOW,
        }
    )
    return task.model_copy(
        update={
            "environment_requirements": environment,
            "answer_type": AnswerType.FILE,
            "output_paths": (ANSWER_PATH,),
            "grader": grader.model_copy(update={"parameters": parameters}),
        }
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    """Read one published, repaired DataWorld TaskSpec and apply the current repair contract."""
    document = row.data.get("task_spec")
    if not isinstance(document, str):
        raise ValueError("Canonical DataWorld row has no task_spec document")
    recorded = row.data.get("task_sha256")
    if isinstance(recorded, str) and recorded:
        if hashlib.sha256(document.encode()).hexdigest() != recorded:
            raise ValueError(f"Published DataWorld task differs from its recorded hash: {row.id}")
    return repair_task(TaskSpec.model_validate_json(document))


def _empty_answer(_task: TaskSpec) -> WorkspaceFiles:
    return WorkspaceFiles({ANSWER_PATH: EMPTY_ANSWER})


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="seed155-dataworld-train-2k-part1",
                version=VERSION,
                source=HfSource(REPO, REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
                convert=convert,
                intended_use=IntendedUse.TRAIN,
                controls=Controls(negative=_empty_answer),
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ZHANLI_LI,
                upstream_dataset=DATASET,
                upstream_name="Zhanli-Li/DataWorld-Train-2k-part1",
                build_path="Pinned repaired seed-rollout TaskSpec release",
                family="data-analysis",
                tags=("agentic", "multi-turn", "data-analysis", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=huggingface_dataset_url(UPSTREAM_REPO, UPSTREAM_REVISION),
                license_receipt=license_receipt(),
                notes=(
                    "589 repaired #155 agentic TaskSpecs from the DataWorld part-1 training slice, pinned to "
                    f"{UPSTREAM_REPO}@{UPSTREAM_REVISION} and published privately at {REPO}@{REVISION}. "
                    "The 17 tasks on the empty /app/data image were rebuilt with non-empty-data images, the "
                    f"VerifyIt checklist judge uses max_completion_tokens={JUDGE_MAX_COMPLETION_TOKENS} with "
                    f"incomplete_retry_tokens={JUDGE_INCOMPLETE_RETRY_TOKENS}, and each task captures "
                    f"{ANSWER_PATH} as its answer."
                ),
            ),
        )
    ]
