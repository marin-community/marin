# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""BIRD-Critic six-gym SQLite repair tasks.

The train split pairs user issue descriptions and buggy SQL with a SQLite database, a
ground-truth solution and Python test cases. The task image stages every pinned database and
the MIT-licensed BIRD-Critic SQLite evaluator; the agent writes its repaired SQL statements to
``/workspace/solution.sql`` and a fresh grader machine runs the source's own test cases on a copy
of the database template.

The grader gives the prediction and the reference solution a fresh copy of the template database
each, because the evaluator's own comparison runs both scripts on one mutable connection and every
answer to a task whose reference creates schema or data would score 0. ``DROPPED_INSTANCES`` records
the 45 rows the #155 all-fail QC drop list retires: 27 whose content is broken and 18 exact duplicates
whose representative is kept.
"""

import json
from enum import StrEnum
from pathlib import Path

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script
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

DATASET = "six-gym-sqlite"
REPO = "birdsql/six-gym-sqlite"
REVISION = "d603cc8af5294bb75415b8137d362080dab01bfd"
SOURCE_ID = source_identifier(SourceOrigin.BIRDSQL, DATASET, "train", None)
VERSION = "2026.12.31.1"
GRADE_SCRIPT_PATH = Path(__file__).with_name("six_gym_sqlite_grade.py")
EVAL_SCRIPT_PATH = Path(__file__).with_name("six_gym_sqlite_eval.py")
README_SHA256 = "c335f13a83bdddd580794fa75a8d6fb6eafcf91351e8d8e542214520082214f1"
WORKSPACE = "/workspace"
SOLUTION_PATH = f"{WORKSPACE}/solution.sql"
DATABASE_ROOT = "/opt/databases"
FAMILY = "sql-repair"
MACHINE_CPUS = 2
MACHINE_MEMORY_MB = 4096
MACHINE_STORAGE_MB = 10240
EVALUATOR_REPO = "https://github.com/bird-bench/BIRD-CRITIC-1"
EVALUATOR_COMMIT = "2dd89b629c3849fb1eb549dabebca127445a208a"
EVALUATOR_ARCHIVE_SHA256 = "486c91b40fa8a678234128eba6400c1612a61a5b8f15d85d8bb0a0024f12da17"
EVALUATOR_ARCHIVE_URL = f"https://codeload.github.com/bird-bench/BIRD-CRITIC-1/tar.gz/{EVALUATOR_COMMIT}"
EVALUATOR_LICENSE_URL = f"https://raw.githubusercontent.com/bird-bench/BIRD-CRITIC-1/{EVALUATOR_COMMIT}/LICENSE"
EVALUATOR_LICENSE_SHA256 = "fc8aef2000733079c37d42876179d928ae1634dbe088b81bf54e0f14c68aa1a3"
DATABASES = {
    "address": "cc75a98289fc6998bb0cc314306b92277f23c97000ef3f2bd0d8b220cb1e8771",
    "airline": "11e57cdf74cb5ba6a4e91940506f08359bee5463fdf2d3bf50a2823c3c4c5e8a",
    "book_publishing_company": "b493a54214d7b224a6f2b9b22b0f651c98f0c345a91cdec10b94825d4d897f4d",
    "books": "8b34bb9752cb1550a622945e1b814b5978cd9435a00ab037c2758b552a7f856e",
    "car_retails": "a5c434b67cd62c8e35721dfb462405b8750fee684e9d005f79bcc23bacdb1bf5",
    "chinook": "0d4158fb65d9aa069dc7ac7d58c77441d6ebbcc9267317d02d8e2ac4a50a735a",
    "employees": "d73e51e456d398de1bcbddfc860af74bce3efd81757698447bfe0b9ddb1cb432",
    "hockey": "2987cba3921e2544fcd4603eccf5ff97b17f63103d8feb6fb908d55eb5bd9ba2",
    "lego": "5ff1b8e09446ce59e30c443be876637fd3c632a9babfdb2edf7c379eb225019b",
    "movie_3": "af79f59f94e64e43fb0bb6a8fdc6e6d3a2017aec9dfcb5519bc840d16e01871f",
    "netflix": "585109ca6ef93190dcb69feb799efd030b293a55cd1246dfd18905500164768a",
    "olympics": "c34a94838914a78f62c2989b729907aa9f58cd45b93567ab211a8a840957e074",
    "public_review_platform": "d87fa4bbcb2d5daec149330d5c47378b2c669222e616bfe2c04cc3624e7ad4ba",
}


def _database_download(db_id: str, digest: str) -> str:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/database/{db_id}/{db_id}_template.sqlite"
    target = f"{DATABASE_ROOT}/{db_id}_template.sqlite"
    return f'curl -fsSL "{url}" -o {target} && echo "{digest}  {target}" | sha256sum -c -'


_DATABASE_RUN = " \\\n && ".join(_database_download(db_id, digest) for db_id, digest in sorted(DATABASES.items()))
DOCKERFILE = f"""FROM python:3.12.13-bookworm
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl \\
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "{EVALUATOR_ARCHIVE_URL}" -o /tmp/birdcritic.tgz \\
 && echo "{EVALUATOR_ARCHIVE_SHA256}  /tmp/birdcritic.tgz" | sha256sum -c - \\
 && tar -xzf /tmp/birdcritic.tgz -C /tmp \\
 && mkdir -p /opt/birdcritic \\
 && cp /tmp/BIRD-CRITIC-1-{EVALUATOR_COMMIT}/evaluation/src/sqlite_utils.py /opt/birdcritic/ \\
 && cp /tmp/BIRD-CRITIC-1-{EVALUATOR_COMMIT}/evaluation/src/sqlite_test_utils.py /opt/birdcritic/ \\
 && cp /tmp/BIRD-CRITIC-1-{EVALUATOR_COMMIT}/evaluation/src/single_instance_eval_sqlite.py /opt/birdcritic/ \\
 && cp /tmp/BIRD-CRITIC-1-{EVALUATOR_COMMIT}/evaluation/src/logger.py /opt/birdcritic/ \\
 && cp /tmp/BIRD-CRITIC-1-{EVALUATOR_COMMIT}/evaluation/src/utils.py /opt/birdcritic/ \\
 && rm -rf /tmp/birdcritic.tgz /tmp/BIRD-CRITIC-1-{EVALUATOR_COMMIT}
RUN mkdir -p {DATABASE_ROOT} \\
 && {_DATABASE_RUN}
WORKDIR {WORKSPACE}
"""

TASK_BUILD = DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),))
"""The image the agent and the fresh grader machine are each built from."""


class TaskDefect(StrEnum):
    """Why the all-fail QC drop list retires a six-gym row instead of repairing it."""

    REFERENCE_CONTRADICTS_PROMPT = "reference_contradicts_prompt"
    AMBIGUOUS_OUTPUT_CONTRACT_TYPE_CAST = "ambiguous_output_contract_type_cast"
    AMBIGUOUS_OUTPUT_CONTRACT_REFERENCE_ADDS_COLUMN = "ambiguous_output_contract_reference_adds_column"
    PROMPT_CONTRADICTS_DATABASE_AND_REFERENCE = "prompt_contradicts_database_and_reference"
    PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE = "preprocess_unsupported_postgres_sql_in_sqlite"
    REFERENCE_INVALID_SQL_SYNTAX = "reference_invalid_sql_syntax"
    EXACT_DUPLICATE_TASK_SPEC = "exact_duplicate_task_spec"


DROPPED_INSTANCES: dict[str, TaskDefect] = {
    "TRAIN_100": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_192": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_268": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_331": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_432": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_484": TaskDefect.PROMPT_CONTRADICTS_DATABASE_AND_REFERENCE,
    "TRAIN_638": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_642": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_644": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_704": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_735": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_799": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_910": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_956": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_992": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1015": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1019": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1022": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_1024": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1028": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1052": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1055": TaskDefect.AMBIGUOUS_OUTPUT_CONTRACT_TYPE_CAST,
    "TRAIN_1065": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1072": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_1091": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1108": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1131": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1173": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_1713": TaskDefect.REFERENCE_CONTRADICTS_PROMPT,
    "TRAIN_1976": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_3256": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_3364": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_3575": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_3806": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_3905": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_3997": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_4106": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_4177": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_4187": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
    "TRAIN_4380": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_4457": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_4499": TaskDefect.REFERENCE_INVALID_SQL_SYNTAX,
    "TRAIN_4766": TaskDefect.AMBIGUOUS_OUTPUT_CONTRACT_REFERENCE_ADDS_COLUMN,
    "TRAIN_4851": TaskDefect.EXACT_DUPLICATE_TASK_SPEC,
    "TRAIN_4959": TaskDefect.PREPROCESS_UNSUPPORTED_POSTGRES_SQL_IN_SQLITE,
}
"""Dropped task ids with the defect that retires them (``allfail-qc/sqlite/atlas_drop_ids.jsonl``)."""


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
            ),
            LicenseEvidence(
                url=EVALUATOR_LICENSE_URL,
                kind="licence_file",
                sha256=EVALUATOR_LICENSE_SHA256,
                license_ids=["mit"],
                quoted_lines=["MIT License"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _prompt(data: dict) -> str:
    issue_sql = data.get("issue_sql") or []
    preprocess_sql = data.get("preprocess_sql") or []
    issue_text = issue_sql if isinstance(issue_sql, str) else "\n".join(str(item) for item in issue_sql)
    preprocess_text = (
        preprocess_sql if isinstance(preprocess_sql, str) else "\n".join(str(item) for item in preprocess_sql)
    )
    parts = [
        f"You are solving a SQLite task on database `{data['db_id']}`.",
        "",
        str(data["query"]).strip(),
    ]
    if issue_text:
        parts += ["", "Current / buggy SQL:", "```sql", issue_text, "```"]
    if preprocess_text:
        parts += ["", "Setup SQL (run before evaluation):", "```sql", preprocess_text, "```"]
    parts += [
        "",
        f"The database is at `{WORKSPACE}/<db_id>_template.sqlite` in `{WORKSPACE}`.",
        f"Write your final SQL query to `{SOLUTION_PATH}` (plain SQL, no markdown fences).",
    ]
    return "\n".join(parts)


def verifier_meta(data: dict) -> dict:
    """The grader's ``meta.json`` for one source row."""
    return {
        "instance_id": str(data["instance_id"]),
        "db_id": str(data["db_id"]),
        "issue_sql": list(data.get("issue_sql") or []),
        "preprocess_sql": list(data.get("preprocess_sql") or []),
        "clean_up_sql": list(data.get("clean_up_sql") or []),
        "sol_sql": list(data["sol_sql"]),
        "test_cases": list(data["test_cases"]),
        "conditions": dict(data.get("conditions") or {}),
    }


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    instance_id = str(data.get("instance_id") or "")
    defect = DROPPED_INSTANCES.get(instance_id)
    if defect is not None:
        return source_defect(defect.value, instance_id)
    db_id = str(data.get("db_id") or "")
    if db_id not in DATABASES:
        return source_defect("unsupported_database", db_id)
    if str(data.get("dialect") or "SQLite").lower() != "sqlite":
        return source_defect("unsupported_dialect", str(data.get("dialect")))
    try:
        meta = verifier_meta({**data, "db_id": db_id})
        instruction = _prompt(data)
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_six_gym_row", str(error))
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=TASK_BUILD,
        capabilities=("shell", "filesystem"),
        working_directory=WORKSPACE,
        setup_commands=(
            f"mkdir -p {WORKSPACE} /seeds && "
            f"cp {DATABASE_ROOT}/{db_id}_template.sqlite {WORKSPACE}/{db_id}_template.sqlite",
        ),
        cpus=MACHINE_CPUS,
        memory_mb=MACHINE_MEMORY_MB,
        storage_mb=MACHINE_STORAGE_MB,
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_build=TASK_BUILD,
                cpus=MACHINE_CPUS,
                memory_mb=MACHINE_MEMORY_MB,
                storage_mb=MACHINE_STORAGE_MB,
            ),
            artifacts=(
                VerifierArtifact(
                    source=SOLUTION_PATH,
                    target=SOLUTION_PATH,
                    kind=ArtifactKind.FILE,
                    missing=MissingArtifactPolicy.SKIP,
                ),
            ),
        ),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=600.0,
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=environment,
        output_paths=(SOLUTION_PATH,),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            verifier=(
                *grade_script(GRADE_SCRIPT_PATH, inline_resource(EVAL_SCRIPT_PATH.name, EVAL_SCRIPT_PATH.read_bytes())),
                inline_resource("meta.json", json.dumps(meta, allow_nan=False, sort_keys=True).encode()),
            )
        ),
        tags=("agentic", "sqlite", FAMILY),
        labels={"db_id": db_id, "six_gym_instance": str(data["instance_id"])},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BIRDSQL,
                upstream_dataset=DATASET,
                upstream_name="BIRD-Critic six-gym SQLite",
                subset="train",
                build_path="six-gym SQLite repair training intake",
                family=FAMILY,
                tags=("agentic", "sqlite", FAMILY, "license:cc-by-sa-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "5,000 SQLite repair tasks from train.jsonl with the released test cases, run through the "
                    "MIT-licensed BIRD-Critic SQLite evaluator with the prediction and the reference solution "
                    "graded on separate fresh copies of the pinned database templates. 45 rows whose content is "
                    "broken, or which duplicate a kept row, are rejected instead of graded."
                ),
            ),
            config=CurationRecipe(
                name="six-gym-sqlite-train",
                source=HfSource(REPO, REVISION, ("train.jsonl",), SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        )
    ]
