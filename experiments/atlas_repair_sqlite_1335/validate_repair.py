# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the #155 six-gym SQLite QC drops and measure the repair in region.

The script runs as an Iris CPU job, so every object-storage read happens next to the data: it reads
the qc155-d drop and repair id lists from CoreWeave S3, fetches the pinned dataset rows, the pinned
database templates and the pinned BIRD-Critic evaluator, then grades a task sample twice — the
reference solution submitted as the answer (expected 1.0) and an empty answer (expected 0.0).

``--grader legacy`` runs the pre-repair grading path: the evaluator's own ``ex_base`` compares the
prediction and the reference solution on one mutable connection. ``--grader repaired`` runs the
worktree's ``six_gym_sqlite_grade.py`` through its module constants, which is the code the task
resources ship. Usage::

    uv run iris --cluster=marin job run -- python -m experiments.atlas_repair_sqlite_1335.validate_repair \
        --grader repaired --sample-size 60
"""

import argparse
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import urllib.request
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.six_gym_sqlite import (
    EVALUATOR_COMMIT,
    REPO,
    REVISION,
    verifier_meta,
)
from experiments.post_training.task_curation.datasets.six_gym_sqlite_eval import (
    fresh_copy,
    statements_of,
)

EVALUATOR_FILES = (
    "logger.py",
    "single_instance_eval_sqlite.py",
    "sqlite_test_utils.py",
    "sqlite_utils.py",
    "utils.py",
)
QC_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/agree155/20261231/allfail-qc/sqlite"
DROP_IDS_URL = f"{QC_ROOT.rstrip('/')}/atlas_drop_ids.jsonl"
REPAIR_IDS_URL = f"{QC_ROOT.rstrip('/')}/atlas_repair_ids.jsonl"
DATASET_DIR = Path(__file__).resolve().parents[1] / "post_training/task_curation/datasets"
SAMPLE_SEED = 20261231
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
GRADE_TIMEOUT = 900
MODULE = "experiments.atlas_repair_sqlite_1335.validate_repair"
DETAIL_KEYS = (
    "status",
    "issue_sql_passed_unexpectedly",
    "evaluation_phase_execution_error",
    "evaluation_phase_timeout_error",
    "evaluation_phase_assertion_error",
    "passed_test_cases",
    "total_test_cases",
    "failed_test_cases",
)
SAMPLE_ALWAYS = (
    "TRAIN_335",  # setup CREATE INDEX (defect 1)
    "TRAIN_2532",  # gold CREATE TABLE (defect 1)
    "TRAIN_2358",  # gold CREATE TABLE (defect 1)
    "TRAIN_1017",  # gold CREATE TRIGGER (defect 2)
    "TRAIN_1045",  # gold CREATE TRIGGER (defect 2)
    "TRAIN_1326",  # gold CREATE TRIGGER (defect 2)
    "TRAIN_1118",  # quoted semicolon (defect 2)
    "TRAIN_1390",  # quoted semicolon (defect 2)
    "TRAIN_3202",  # quoted semicolon (defect 2)
)
SCHEMA_OR_DML = ("CREATE TABLE", "CREATE INDEX", "CREATE VIEW", "CREATE TRIGGER", "ALTER TABLE", "INSERT", "UPDATE")


@dataclass(frozen=True)
class Graded:
    """One graded answer and the evaluator result behind it."""

    reward: float
    result: dict


@dataclass(frozen=True)
class Outcome:
    """One graded answer: which task and answer were graded, and the reward written."""

    task: str
    answer: str
    reward: float | None


def instance_of(task_id: str) -> str:
    """The dataset instance id behind a qc task id (``birdsql_six_gym_sqlite:TRAIN_100``)."""
    return str(task_id).rsplit(":", 1)[-1]


def read_s3_jsonl(url: str) -> list[dict]:
    """Read one in-region S3 JSONL object into records."""
    configure_coreweave_s3()
    return [json.loads(line) for line in StoragePath(url).read_text().splitlines() if line.strip()]


HEADERS = {"User-Agent": "marin-six-gym-sqlite-validation"}
"""The pinned Hugging Face repository and the BIRD-Critic sources are public."""


def download(url: str, destination: Path) -> Path:
    """Fetch ``url`` to ``destination`` unless it is already staged."""
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.partial")
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=300) as response:
        with partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, DOWNLOAD_CHUNK_BYTES)
    partial.replace(destination)
    return destination


def staged_rows(cache: Path, wanted: set[str]) -> dict[str, dict]:
    """The pinned train rows for ``wanted`` instance ids."""
    path = download(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/train.jsonl", cache / "train.jsonl")
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            instance_id = str(row.get("instance_id") or "")
            if instance_id in wanted:
                rows[instance_id] = row
    return rows


def stage_evaluator(cache: Path) -> Path:
    """The pinned BIRD-Critic evaluator sources under one importable directory."""
    root = cache / "birdcritic"
    if all((root / name).is_file() for name in EVALUATOR_FILES):
        return root
    archive = cache / "birdcritic.tgz"
    download(f"https://codeload.github.com/bird-bench/BIRD-CRITIC-1/tar.gz/{EVALUATOR_COMMIT}", archive)
    with tarfile.open(archive) as bundle:
        bundle.extractall(cache, filter="data")
    source = cache / f"BIRD-CRITIC-1-{EVALUATOR_COMMIT}/evaluation/src"
    root.mkdir(parents=True, exist_ok=True)
    for name in EVALUATOR_FILES:
        (root / name).write_bytes((source / name).read_bytes())
    return root


def stage_template(cache: Path, db_id: str) -> Path:
    """The pinned template database."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/database/{db_id}/{db_id}_template.sqlite"
    return download(url, cache / "databases" / f"{db_id}_template.sqlite")


def reference_script(meta: dict) -> str:
    """The reference solution as an agent submits it: one SQL script of terminated statements."""
    statements = [str(statement).strip() for statement in meta["sol_sql"]]
    return ";\n".join(statement.rstrip(";").rstrip() for statement in statements if statement) + ";"


def grade_legacy(cache: Path, databases: Path, meta: dict, answer: str, workspace: Path) -> Graded:
    """Grade through the evaluator's own phase and test-case path, as the pre-repair script did."""
    sys.path.insert(0, str(stage_evaluator(cache)))
    from logger import NullLogger  # noqa: PLC0415 - the staged evaluator joins sys.path at run time
    from single_instance_eval_sqlite import evaluate_instance  # noqa: PLC0415

    db_id = meta["db_id"]
    database_dir = workspace / db_id
    database_dir.mkdir(parents=True, exist_ok=True)
    template = database_dir / f"{db_id}_template.sqlite"
    template.write_bytes((databases / template.name).read_bytes())
    db_path = database_dir / f"{db_id}.sqlite"
    db_path.write_bytes(template.read_bytes())
    solution = workspace / "solution.sql"
    solution.write_text(answer, encoding="utf-8")
    os.environ["EPHEMERAL_DB_PATH"] = str(db_path)
    data = {**meta, "selected_database": db_id, "pred_sqls": solution.read_text(encoding="utf-8")}
    result = evaluate_instance(data, SimpleNamespace(mode="pred"), NullLogger())
    return Graded(1.0 if result.get("status") == "success" else 0.0, result)


def grade_repaired(cache: Path, databases: Path, meta: dict, answer: str, workspace: Path) -> Graded:
    """Grade through the worktree's shipped ``grade.py`` with its paths redirected to this probe."""
    sys.path.insert(0, str(stage_evaluator(cache)))
    sys.path.insert(0, str(DATASET_DIR))
    import six_gym_sqlite_grade  # noqa: PLC0415 - imported here so its module constants can be redirected

    meta_path = workspace / "meta.json"
    meta_path.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    solution = workspace / "solution.sql"
    solution.write_text(answer, encoding="utf-8")
    reward_path = workspace / "reward.txt"
    captured: dict[str, dict] = {}
    evaluate = six_gym_sqlite_grade.evaluate_instance
    six_gym_sqlite_grade.evaluate_instance = lambda data, args, logger: captured.setdefault(
        "result", evaluate(data, args, logger)
    )
    six_gym_sqlite_grade.META_PATH = meta_path
    six_gym_sqlite_grade.SOLUTION_PATH = solution
    six_gym_sqlite_grade.REWARD_PATH = reward_path
    six_gym_sqlite_grade.DATABASE_ROOT = databases
    six_gym_sqlite_grade.GRADE_ROOT = workspace / "grade"
    six_gym_sqlite_grade.main()
    return Graded(float(reward_path.read_text(encoding="utf-8").strip()), captured.get("result", {}))


GRADERS = {"legacy": grade_legacy, "repaired": grade_repaired}


def sample_ids(repair_ids: list[str], size: int, rows: dict[str, dict]) -> list[str]:
    """Always-probed defect examples plus a deterministic database-stratified sample of repair ids."""
    by_database: dict[str, list[str]] = defaultdict(list)
    for instance_id in sorted(set(repair_ids) - set(SAMPLE_ALWAYS)):
        by_database[str(rows[instance_id]["db_id"])].append(instance_id)
    picked = [instance_id for instance_id in SAMPLE_ALWAYS if instance_id in rows]
    generator = random.Random(SAMPLE_SEED)
    databases = sorted(by_database)
    while len(picked) < size and any(by_database.values()):
        for database in databases:
            candidates = by_database[database]
            if not candidates or len(picked) >= size:
                continue
            picked.append(candidates.pop(generator.randrange(len(candidates))))
    return picked


def grade_answer(grader_name: str, cache: Path, task: str, answer_name: str, workspace: Path) -> tuple[Outcome, dict]:
    """Grade one answer in this process, returning its outcome and the evaluator result behind it."""
    databases = cache / "databases"
    rows = staged_rows(cache, {task})
    meta = verifier_meta(rows[task])
    stage_template(cache, meta["db_id"])
    answer = reference_script(meta) if answer_name == "reference" else ""
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        graded = GRADERS[grader_name](cache, databases, meta, answer, workspace)
    except Exception as error:  # one broken task must not stop the sample
        print(f"grading {task} {answer_name} failed: {error}", flush=True)
        return Outcome(task, answer_name, None), {"error": str(error)}
    return Outcome(task, answer_name, graded.reward), graded.result


def grade_answer_in_subprocess(
    grader_name: str, cache: Path, instance_id: str, answer_name: str, workspace_root: Path
) -> tuple[Outcome, dict, int]:
    """Grade one answer in a fresh process, so a task's memory or crash cannot affect the sample."""
    command = [
        sys.executable,
        "-m",
        MODULE,
        "--grader",
        grader_name,
        "--cache",
        str(cache),
        "--workspace",
        str(workspace_root),
        "--single",
        instance_id,
        "--single-answer",
        answer_name,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=GRADE_TIMEOUT)
    reward = None
    detail: dict = {}
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith("{"):
            payload = json.loads(line)
            reward = payload["reward"]
            detail = payload.get("result") or {}
            break
    shutil.rmtree(workspace_root / grader_name / instance_id / answer_name, ignore_errors=True)
    return Outcome(instance_id, answer_name, reward), detail, completed.returncode


def probe(grader_name: str, cache: Path, tasks: list[str], workspace_root: Path) -> dict:
    """Grade the reference and an empty answer for every sampled task."""
    outcomes: list[Outcome] = []
    for instance_id in tasks:
        for answer_name in ("reference", "empty"):
            outcome, detail, returncode = grade_answer_in_subprocess(
                grader_name, cache, instance_id, answer_name, workspace_root
            )
            outcomes.append(outcome)
            message = str(detail.get("error_message") or "").replace("\n", " ")[:160]
            print(
                f"graded {instance_id} {answer_name}: {outcome.reward} (exit {returncode}) "
                f"{json.dumps({key: detail.get(key) for key in DETAIL_KEYS if detail.get(key)})} {message}",
                flush=True,
            )
    reference = [outcome for outcome in outcomes if outcome.answer == "reference"]
    empty = [outcome for outcome in outcomes if outcome.answer == "empty"]
    return {
        "grader": grader_name,
        "tasks": len(reference),
        "reference_passed": sum(1 for outcome in reference if outcome.reward == 1.0),
        "reference_failed": [outcome.task for outcome in reference if outcome.reward != 1.0],
        "empty_scored_zero": sum(1 for outcome in empty if outcome.reward == 0.0),
        "empty_not_zero": [outcome.task for outcome in empty if outcome.reward != 0.0],
        "grading_errors": [outcome.task for outcome in outcomes if outcome.reward is None],
    }


def describe(drop_rows: list[dict], repair_ids: list[str], rows: dict[str, dict]) -> dict:
    """The drop dispositions and the reference-solution shapes the repair has to handle."""
    broken = Counter(str(row.get("defect") or "") for row in drop_rows if row.get("disposition") == "DROP_BROKEN")
    gold_trigger = 0
    gold_schema_or_dml = 0
    setup_schema_change = 0
    for instance_id in repair_ids:
        row = rows[instance_id]
        gold = "\n".join(str(statement) for statement in row["sol_sql"]).upper()
        setup = "\n".join(str(statement) for statement in row.get("preprocess_sql") or ()).upper()
        gold_trigger += "CREATE TRIGGER" in gold
        gold_schema_or_dml += any(word in gold for word in SCHEMA_OR_DML)
        setup_schema_change += any(word in setup for word in ("CREATE TABLE", "CREATE INDEX", "ALTER TABLE"))
    return {
        "drop_rows": len(drop_rows),
        "drop_dispositions": dict(sorted(Counter(str(row.get("disposition")) for row in drop_rows).items())),
        "drop_broken_defects": dict(sorted(broken.items())),
        "repair_rows": len(repair_ids),
        "repair_with_gold_trigger": gold_trigger,
        "repair_with_gold_schema_or_dml": gold_schema_or_dml,
        "repair_with_setup_schema_change": setup_schema_change,
    }


def print_statements(cache: Path, instance_ids: list[str]) -> None:
    """Print each setup and reference statement's result, with the error a statement raised."""
    for instance_id in instance_ids:
        row = staged_rows(cache, {instance_id})[instance_id]
        meta = verifier_meta(row)
        template = stage_template(cache, meta["db_id"])
        database = cache / "statements" / f"{instance_id}.sqlite"
        fresh_copy(template, database)
        statements = [*statements_of(meta["preprocess_sql"]), *statements_of(meta["sol_sql"])]
        with closing(sqlite3.connect(database)) as connection:
            for statement in statements:
                try:
                    cursor = connection.execute(statement)
                except sqlite3.Error as error:
                    print(f"{instance_id} error {error} on {statement[:120]!r}", flush=True)
                    continue
                if cursor.description is None:
                    print(f"{instance_id} ran {statement.split()[:4]!r}", flush=True)
                else:
                    print(f"{instance_id} rows={cursor.fetchall()[:3]!r}", flush=True)


def print_tasks(cache: Path, instance_ids: list[str]) -> None:
    """Print a task's setup SQL, reference solution, test case, and prompt."""
    wanted = set(instance_ids)
    for instance_id, row in staged_rows(cache, wanted).items():
        record = {"instance_id": instance_id, **verifier_meta(row), "query": row.get("query")}
        print(json.dumps(record, indent=2), flush=True)


def print_single(arguments: argparse.Namespace) -> None:
    """Grade one answer and print its reward with the evaluator result."""
    outcome, result = grade_answer(
        arguments.grader,
        arguments.cache,
        arguments.single,
        arguments.single_answer,
        arguments.workspace / arguments.grader / arguments.single / arguments.single_answer,
    )
    payload = {"task": outcome.task, "answer": outcome.answer, "reward": outcome.reward, "result": result}
    print(json.dumps(payload), flush=True)


def report(arguments: argparse.Namespace) -> None:
    """Read the QC lists in region and print the sample's before/after grading report."""
    drop_rows = read_s3_jsonl(arguments.drop_ids)
    repair_ids = [instance_of(row["task_id"]) for row in read_s3_jsonl(arguments.repair_ids)]
    print(f"read {len(drop_rows)} drop ids and {len(repair_ids)} repair ids", flush=True)
    rows = staged_rows(arguments.cache, set(repair_ids))
    print(f"staged {len(rows)} pinned rows", flush=True)
    sampled = arguments.tasks.split(",") if arguments.tasks else sample_ids(repair_ids, arguments.sample_size, rows)
    payload = {
        "drop": describe(drop_rows, repair_ids, rows),
        "probe": probe(arguments.grader, arguments.cache, sampled, arguments.workspace),
    }
    if arguments.dump_drops:
        payload["drop_rows"] = drop_rows
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    output_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if output_dir:
        (Path(output_dir) / f"sqlite-repair-{arguments.grader}.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grader", choices=tuple(GRADERS), required=True)
    parser.add_argument("--sample-size", type=int, default=60)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/six-gym-sqlite-probe"))
    parser.add_argument("--workspace", type=Path, default=Path("/tmp/six-gym-sqlite-probe/work"))
    parser.add_argument("--drop-ids", default=DROP_IDS_URL)
    parser.add_argument("--repair-ids", default=REPAIR_IDS_URL)
    parser.add_argument("--dump-drops", action="store_true", help="include every drop record in the report")
    parser.add_argument("--drops-only", action="store_true", help="print the drop records and stop")
    parser.add_argument("--single", help="grade this one instance id and stop")
    parser.add_argument("--single-answer", choices=("reference", "empty"), default="reference")
    parser.add_argument("--tasks", help="comma-separated instance ids to probe instead of sampling")
    parser.add_argument("--inspect", help="print these comma-separated instance ids' SQL and test cases and stop")
    parser.add_argument(
        "--print-statements", help="print each setup and reference statement's result for these ids and stop"
    )
    arguments = parser.parse_args()

    if arguments.print_statements:
        print_statements(arguments.cache, arguments.print_statements.split(","))
    elif arguments.inspect:
        print_tasks(arguments.cache, arguments.inspect.split(","))
    elif arguments.single is not None:
        print_single(arguments)
    elif arguments.drops_only:
        print(json.dumps(read_s3_jsonl(arguments.drop_ids), indent=2, sort_keys=True), flush=True)
    else:
        report(arguments)


if __name__ == "__main__":
    main()
