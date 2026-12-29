# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""BIRD-Critic six-gym PostgreSQL repair tasks.

The train split pairs user issue descriptions and buggy SQL with a PostgreSQL database, a
ground-truth solution and Python test cases. Each task runs in a digest-pinned image that carries
its database dump; the agent writes repaired SQL statements to ``/workspace/solution.sql``, a fresh
grader machine collects that file and runs the source's own test cases against a fresh copy of the
database, and every grading run executes inside one transaction that is rolled back.
"""

import json
from pathlib import Path

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, shipped_files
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

from experiments.post_training.task_curation.datasets.six_gym_sqlite import (
    EVALUATOR_LICENSE_SHA256,
    EVALUATOR_LICENSE_URL,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "six-gym-pg-1.5"
REPO = "birdsql/six-gym-pg-1.5"
REVISION = "99f31e959bfbfdf90d57ad3c197b887cb3a48e73"
SOURCE_ID = source_identifier(SourceOrigin.BIRDSQL, DATASET, "train", None)
VERSION = "2026.12.28.1"
GRADE_SCRIPT_PATH = Path(__file__).with_name("six_gym_pg_grade.py")
TRANSACTIONS_PATH = Path(__file__).with_name("six_gym_pg_transactions.py")
EVALUATOR_ROOT = Path(__file__).with_name("six_gym_pg_eval")
README_SHA256 = "012afea409930b1ea76dd12998de99c79a8efc3d39f853788dd2ea025483f3e9"
WORKSPACE = "/workspace"
SOLUTION_PATH = f"{WORKSPACE}/solution.sql"
DB_ROOT = "/opt/db"
FAMILY = "sql-repair"
MACHINE_CPUS = 2
MACHINE_MEMORY_MB = 4096
MACHINE_STORAGE_MB = 10240
EVALUATOR_FILES = (
    "logger.py",
    "postgresql_test_utils.py",
    "postgresql_utils.py",
    "single_instance_eval_postgresql.py",
    "utils.py",
)
DATABASE_ROOT = "cr.hf.co/open-athena/seedtasks-envs"
DATABASE_IMAGES = {
    "address": f"{DATABASE_ROOT}@sha256:e48b45d1b27a2b8b947c7f70a105edf3d11e7e44154ce95816eef8094a6b6d49",
    "airline": f"{DATABASE_ROOT}@sha256:71af5e706674fc0425cb90170cf8d785bb1f9f9f4111d855089f03308066b64c",
    "books": f"{DATABASE_ROOT}@sha256:f11293092a4bfae7f6f863ba9a7f75972f8edfdb3f7934bc8771038ac3a9a660",
    "car_retails": f"{DATABASE_ROOT}@sha256:adee2ecfe542dce5c13831d6a6ce8ad11fd653d8c2b33a66f41d8ec7d50f2cce",
    "chinook": f"{DATABASE_ROOT}@sha256:3b6758ae46c687a891e23efb6ecf442f185c85e044e2ad447326ece21b5ab60a",
    "employees": f"{DATABASE_ROOT}@sha256:1dc7e6813ba2d08a0d0f08409b131852e310b9efaf6f13ff7caaeebece182cbf",
    "hockey": f"{DATABASE_ROOT}@sha256:f57697e9253ddda878ad7e9db75131906bbcb2939c32568dbc878b069c49e980",
    "lego": f"{DATABASE_ROOT}@sha256:4c68da44cc34ca0b3f0e20f3297dc9d8e0b8951269c41401a656e4c320cd679e",
    "movie_3": f"{DATABASE_ROOT}@sha256:37cfb5f97bf26d17bd48151e5122da3c33563eff221d5a768fe2531fd6d90be7",
    "netflix": f"{DATABASE_ROOT}@sha256:8b9d9acc83a5e6b27f3dcc40f6376844d168d549c212d2c8d0613ad84ff3cdc8",
    "olympics": f"{DATABASE_ROOT}@sha256:7cd68d6aabbba39c42012267bf50f41d46987039c413ba750835649a595cd411",
    "public_review_platform": f"{DATABASE_ROOT}@sha256:dfcdf24d528c314ffea77cf3884ee8dc73ed2d46b4a77a10bbea3d3ce5f63b75",
}
BOOK_DB = "book_publishing_company"
BOOK_INPUT = "book_publishing_company"
BOOK_FILES = (
    "authors.sql",
    "discounts.sql",
    "employee.sql",
    "jobs.sql",
    "pub_info.sql",
    "publishers.sql",
    "roysched.sql",
    "sales.sql",
    "stores.sql",
    "titleauthor.sql",
    "titles.sql",
)
BOOK_DOCKERFILE = """FROM postgres:16
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-pip \\
 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY databases/ /workspace/
"""
DATABASES = set(DATABASE_IMAGES) | {BOOK_DB}
EVALUATOR_RESOURCES = shipped_files(EVALUATOR_ROOT, *EVALUATOR_FILES)


SETUP_ROLE_STATEMENTS = (
    # The role every submission runs as: it owns the task's databases, and it holds no server-file,
    # server-program, or role administration privilege, so submitted SQL cannot read the grader's staged
    # oracle or run programs. pg_signal_backend lets the evaluator's own reset terminate its connections.
    # The ALTER runs after the CREATE because images that already carry the role reject a second CREATE,
    # and the evaluator's reset copies the template as this role, which needs CREATEDB every time.
    "CREATE ROLE root WITH LOGIN CREATEDB PASSWORD '123123'",
    "ALTER ROLE root WITH LOGIN CREATEDB PASSWORD '123123'",
    "GRANT pg_signal_backend TO root",
)


def _setup_command(db_id: str) -> str:
    role_statements = " ".join(
        f'psql -h 127.0.0.1 -U postgres -d postgres -c "{statement};" >/dev/null 2>&1 || true; '
        for statement in SETUP_ROLE_STATEMENTS
    )
    return (
        f"set -e; mkdir -p {DB_ROOT} {WORKSPACE}; "
        f'for f in {WORKSPACE}/*.sql; do [ -e "$f" ] || continue; '
        '[ "$(basename "$f")" = solution.sql ] && continue; '
        f'mv "$f" {DB_ROOT}/; done; '
        "python3 -c 'import psycopg2' 2>/dev/null || "
        "python3 -m pip install --no-cache-dir --quiet --break-system-packages psycopg2-binary; "
        "su - postgres -c '/usr/lib/postgresql/16/bin/initdb -D /tmp/pgdata -A trust' >/dev/null 2>&1 || true; "
        "su - postgres -c '/usr/lib/postgresql/16/bin/pg_ctl -D /tmp/pgdata "
        '-o "-c listen_addresses=127.0.0.1 -p 5432" -l /tmp/pg.log start\' >/dev/null 2>&1 || true; '
        "until psql -h 127.0.0.1 -U postgres -d postgres -c 'SELECT 1' >/dev/null 2>&1; do sleep 1; done; "
        f"{role_statements}"
        "grep -q bird_critic_postgresql /etc/hosts 2>/dev/null || "
        "echo '127.0.0.1 bird_critic_postgresql' >> /etc/hosts || true; "
        # Postgres loads the dumps, which can name their own owners, and the template's objects then belong to
        # the submission's role, so a clone and its tables are the submission's to alter and drop.
        f"createdb -h 127.0.0.1 -U postgres {db_id}_template >/dev/null 2>&1 || true; "
        f"for f in {DB_ROOT}/*.sql; do psql -h 127.0.0.1 -U postgres "
        f'-d {db_id}_template -f "$f" -q >/dev/null 2>&1 || true; done; '
        "psql -h 127.0.0.1 -U postgres "
        f"-d {db_id}_template -c 'REASSIGN OWNED BY postgres TO root' >/dev/null 2>&1 || true; "
        # CREATE DATABASE ... TEMPLATE copies a database only for its owner, so the task's role must own
        # the template before it creates its own copy; without this the copy fails and no database exists.
        f"psql -h 127.0.0.1 -U postgres -d postgres -c 'ALTER DATABASE {db_id}_template OWNER TO root' "
        ">/dev/null 2>&1 || true; "
        f"createdb -h 127.0.0.1 -U root {db_id} --template={db_id}_template >/dev/null 2>&1 || true"
    )


def license_receipt() -> LicenseReceipt:
    """The dataset card's CC BY-SA 4.0 data license and the MIT evaluator it vendors, at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-25T12:00:00+00:00",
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
        f"You are solving a PostgreSQL repair task on database `{data['db_id']}`.",
        "",
        str(data["query"]).strip(),
    ]
    if issue_text:
        parts += ["", "Current / buggy SQL:", "```sql", issue_text, "```"]
    if preprocess_text:
        parts += ["", "Setup SQL (run before evaluation):", "```sql", preprocess_text, "```"]
    parts += [
        "",
        f"PostgreSQL is running locally on 127.0.0.1:5432; database `{data['db_id']}` is ready "
        "for user `root` with password `123123`.",
        f"Write your repaired SQL statements to `{SOLUTION_PATH}` as plain SQL with no markdown fences.",
        f"The grader reads only `{SOLUTION_PATH}`; a submission without that file scores zero.",
    ]
    return "\n".join(parts)


def _environment(db_id: str, context: ConversionContext) -> EnvironmentRequirements:
    if db_id == BOOK_DB:
        book_root = context.inputs[BOOK_INPUT] / "databases" / f"{BOOK_DB}_template"
        files = [inline_resource(f"databases/{name}", (book_root / name).read_bytes()) for name in BOOK_FILES]
        docker_build = DockerBuildContext(files=(inline_resource("Dockerfile", BOOK_DOCKERFILE.encode()), *files))
        machine = {"docker_build": docker_build}
    else:
        machine = {"docker_image": DATABASE_IMAGES[db_id]}
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        capabilities=("shell", "filesystem"),
        working_directory=WORKSPACE,
        setup_commands=(_setup_command(db_id),),
        network=NetworkPolicy.ALLOW,
        offline_after_setup=True,
        cpus=MACHINE_CPUS,
        memory_mb=MACHINE_MEMORY_MB,
        storage_mb=MACHINE_STORAGE_MB,
        **machine,
    )


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    db_id = str(data.get("db_id") or "")
    if db_id not in DATABASES:
        return source_defect("unsupported_database", db_id)
    if str(data.get("dialect") or "PostgreSQL").lower() != "postgresql":
        return source_defect("unsupported_dialect", str(data.get("dialect")))
    try:
        meta = {
            "instance_id": str(data["instance_id"]),
            "db_id": db_id,
            "issue_sql": list(data.get("issue_sql") or []),
            "preprocess_sql": list(data.get("preprocess_sql") or []),
            "clean_up_sql": list(data.get("clean_up_sql") or []),
            "sol_sql": list(data["sol_sql"]),
            "test_cases": list(data["test_cases"]),
            "conditions": dict(data.get("conditions") or {}),
        }
        instruction = _prompt(data)
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_six_gym_pg_row", str(error))
    environment = _environment(db_id, context)
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=GraderMachine(
            environment=environment,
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
                *grade_script(GRADE_SCRIPT_PATH, *EVALUATOR_RESOURCES),
                inline_resource("six_gym_pg_transactions.py", TRANSACTIONS_PATH.read_bytes()),
                inline_resource("meta.json", json.dumps(meta, allow_nan=False, sort_keys=True).encode()),
            )
        ),
        tags=("agentic", "postgresql", FAMILY),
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
                upstream_name="BIRD-Critic six-gym PostgreSQL",
                subset="train",
                build_path="six-gym PostgreSQL repair training intake",
                family=FAMILY,
                tags=("agentic", "postgresql", FAMILY, "license:cc-by-sa-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "5,000 PostgreSQL repair tasks from six_gym_postgresql.jsonl with their released test cases, "
                    "graded by the MIT-licensed BIRD-Critic PostgreSQL evaluator on a fresh copy of the pinned "
                    "database template. Twelve databases run on digest-pinned shared images; "
                    "book_publishing_company builds one image from its pinned SQL dumps."
                ),
            ),
            config=CurationRecipe(
                name="six-gym-pg-1.5-train",
                source=HfSource(REPO, REVISION, ("six_gym_postgresql.jsonl",), SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                inputs={
                    BOOK_INPUT: HfSource(
                        REPO,
                        REVISION,
                        tuple(f"databases/{BOOK_DB}_template/{name}" for name in BOOK_FILES),
                        SourceFormat.GENERATED,
                    )
                },
            ),
        )
    ]
