# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs/SmolDataEnvs' 5,000 data-analysis tasks, scored by the release's deterministic grader.

Each row is one self-contained question over a real Kaggle table: the row names the public
Hugging Face bucket prefix that holds its files, the full agent instruction and the gold answer with
the release's reward mode and tolerances. Setup stages that prefix into ``/home/user/input`` exactly
as the release's Harbor suites do, in the publisher's digest-pinned agent image, and the agent writes
one value to ``/workdir/answer.txt``. Setup is the task's only network access: the agent and the
locally staged grader run offline. The pinned ``grader.py`` decides the reward through its
exact/numeric/list/symbolic ladder, so no model sits in the reward path. Only the ``train`` split is
read; ``test``, ``eval``, ``eval_verified`` and ``test_verified`` are held out.
"""

import json
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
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

DATASET = "SmolDataEnvs"
REPO = "FineEnvs/SmolDataEnvs"
REVISION = "ebb06bebbe03350a292385cf42ef4f5d47f5e074"
SOURCE_ID = source_identifier(SourceOrigin.FINEENVS, DATASET, "train", None)
VERSION = "2026.12.26.1"
RESOLVED_AT = "2026-12-26T06:00:00+00:00"
README_SHA256 = "ffb4e476e7a569a1183a6d13cb5ebcd4ee0a457978c6083f88617651671f75e5"
GRADER_INPUT = "grader"
GRADER_FILE = "grader.py"
IMAGE = (
    "docker.io/savatar101/env-data-agent-train"
    "@sha256:7b3f7e22780b431ce0d43717dcef6875cde84baeee824cc87e968374d62d3470"
)
"""The publisher's data-analysis agent image for these rows, as its Harbor suites pin it."""
WORKSPACE = "/workdir"
INPUT_DIRECTORY = "/home/user/input"
ANSWER_PATH = f"{WORKSPACE}/answer.txt"
REWARD_PATH = "/logs/verifier/reward.txt"
GRADER_PATH = "/tests/grader.py"
PULL_SCRIPT = "/setup_files/pull_bucket.py"
PULL_SOURCE = Path(__file__).with_name("fineenvs_smoldata_pull.py")
GRADE_SOURCE = Path(__file__).with_name("fineenvs_smoldata_grade.py")
GRADE_SOURCE_PATH = f"/tests/{GRADE_SOURCE.name}"


def license_receipt() -> LicenseReceipt:
    """The dataset card's MIT license at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _file_names(value: Any) -> list[str] | None:
    """The row's input file names, which the instruction promises sit in one flat directory."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not value:
        return None
    names = [str(name) for name in value]
    if any(not name or name in (".", "..") or "/" in name or "\\" in name for name in names):
        return None
    return names


def _tolerance(value: Any) -> str:
    return "" if value is None else str(value)


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    try:
        task_id = str(data["task_id"]).strip()
        instruction = str(data["instruction"]).strip()
        question = str(data["question"]).strip()
        answer = str(data["answer"]).strip()
        bucket = str(data["hf_bucket"]).strip()
        prefix = str(data["bucket_prefix"]).strip()
    except (KeyError, TypeError) as error:
        return source_defect("malformed_smoldata_row", f"{row.id}: {error}")
    names = _file_names(data.get("files"))
    if not task_id or not instruction or not question or not answer or not bucket or not prefix or names is None:
        return source_defect("malformed_smoldata_row", f"{row.id}: incomplete task fields")
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=IMAGE,
        capabilities=("shell", "filesystem"),
        working_directory=WORKSPACE,
        setup_commands=(f"mkdir -p {WORKSPACE} {INPUT_DIRECTORY} && python3 {PULL_SCRIPT} {INPUT_DIRECTORY}",),
        environment_variables={"HF_BUCKET": bucket, "BUCKET_PREFIX": prefix},
        network=NetworkPolicy.ALLOW,
        offline_after_setup=True,
        cpus=1,
        memory_mb=1024,
        storage_mb=5120,
    )
    grader = ScriptGrader(
        argv=("python3", GRADE_SOURCE_PATH, ANSWER_PATH, REWARD_PATH, GRADER_PATH),
        cwd="/",
        env={
            "EXPECTED_ANSWER": answer,
            "QUESTION": question,
            "REWARD_MODE": str(data.get("reward_mode") or ""),
            "ATOL": _tolerance(data.get("atol")),
            "RTOL": _tolerance(data.get("rtol")),
        },
        placement=AgentMachine(),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path=REWARD_PATH, format=RewardFileFormat.NUMBER),)),
        timeout=300.0,
    )
    grader_source = context.inputs[GRADER_INPUT] / GRADER_FILE
    return TaskSpec(
        id=task_id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=environment,
        output_paths=(ANSWER_PATH,),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            worker=(inline_resource(PULL_SCRIPT.removeprefix("/"), PULL_SOURCE.read_bytes()),),
            verifier=(
                inline_resource(GRADE_SOURCE.name, GRADE_SOURCE.read_bytes()),
                inline_resource(GRADER_FILE, grader_source.read_bytes()),
            ),
        ),
        tags=("agentic", "data-analysis", "tabular"),
        labels={
            "kaggle_dataset": str(data.get("kaggle_dataset") or ""),
            "difficulty_tier": str(data.get("difficulty_tier") or ""),
        },
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FINEENVS,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                subset="train",
                family="data-analysis",
                task_format=TaskFormat.TASKCOMPENDIUM,
                build_path="SmolDataEnvs rows over the release's public data bucket",
                tags=("agentic", "data-analysis", "tabular", "license:mit"),
                license_receipt=license_receipt(),
                notes=(
                    "5,000 verified data-analysis questions over real Kaggle tables, each with the release's own "
                    "instruction, gold answer, reward mode and tolerances. Setup stages the row's public bucket "
                    "prefix into /home/user/input in the publisher's digest-pinned agent image; the agent answers "
                    "in /workdir/answer.txt and the pinned grader.py decides the reward deterministically. "
                    "The test, eval and verified held-out splits are not read."
                ),
            ),
            config=CurationRecipe(
                name="fineenvs-smoldata-train",
                version=VERSION,
                source=HfSource(REPO, REVISION, ("data/train-*.parquet",), SourceFormat.PARQUET),
                convert=convert,
                inputs={GRADER_INPUT: HfSource(REPO, REVISION, (GRADER_FILE,), SourceFormat.GENERATED)},
                intended_use=IntendedUse.TRAIN,
            ),
            pipeline=process_rows,
        )
    ]
