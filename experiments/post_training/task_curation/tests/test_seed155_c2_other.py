# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.image import DockerBuildContext
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import seed155_c2_license_excluded, seed155_dataworld, six_gym_pg
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort
from experiments.post_training.task_curation.source import EXCLUDED_TAG
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def _row(data: dict) -> RawRow:
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def _pg_row(**overrides) -> dict:
    return {
        "instance_id": "TRAIN_0",
        "issue_sql": ["SELECT * FROM rental_temp;"],
        "dialect": "PostgreSQL",
        "version": "14.12",
        "db_id": "movie_3",
        "clean_up_sql": ["DROP TABLE IF EXISTS rental_temp"],
        "test_cases": ["def test_case(pred_sqls, sol_sqls, db_name, conn):\n    return 1\n"],
        "sol_sql": ["SELECT 1;"],
        "query": "Flag rentals within 90 days of the most recent unflagged rental.",
        "preprocess_sql": ["CREATE TEMPORARY TABLE rental_temp (id INTEGER);"],
        "category": "Query",
        **overrides,
    }


def test_dataworld_uses_the_pinned_repaired_canonical_release():
    source = seed155_dataworld.sources()[0]
    assert source.info.id == "Zhanli-Li:DataWorld-Train-2k-part1"
    assert isinstance(source.config, PrebuiltCohort)
    assert source.config.expected_rows == 589
    assert source.config.repo == "open-athena/seed155-zhanli-li-dataworld-train-2k-part1-repair-2fb25f65"
    receipt = source.info.license_receipt
    assert receipt is not None and check_license(receipt).rule_id is LicenseCheckRule.PERMISSIVE
    assert (receipt.dataset_id, receipt.revision) == (source.config.repo, source.config.revision)
    assert receipt.evidence[0].url.startswith(f"https://huggingface.co/datasets/{seed155_dataworld.UPSTREAM_REPO}/")
    assert EXCLUDED_TAG not in source.info.tags
    assert source.info.id in all_sources()


def test_other_license_sources_are_declared_but_never_selectable():
    sources = {source.info.id: source for source in seed155_c2_license_excluded.sources()}
    assert set(sources) == {
        "WebUniverse-NSL:WebUniverse-Env",
        "harness-hub:automation-adapter-envs",
    }
    runnable = runnable_sources()
    rules = Counter()
    for source_id, source in sources.items():
        assert source.info.id == source_id
        assert EXCLUDED_TAG in source.info.tags
        assert source.declaration.status == "Excluded"
        assert source.name not in runnable
        receipt = source.info.license_receipt
        assert receipt is not None
        check = check_license(receipt)
        assert check.verdict.value != "PASS"
        rules[check.rule_id] += 1
    assert rules == Counter({LicenseCheckRule.THIRD_PARTY: 2})


def test_six_gym_pg_conversion_keeps_verifier_contract_private_and_uses_database_image():
    task = six_gym_pg.convert(_row(_pg_row()), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    assert task.output_paths == ("/workspace/solution.sql",)
    prompt = task.context.events[0].content
    assert "movie_3" in prompt and "SELECT * FROM rental_temp;" in prompt
    assert "SELECT 1;" not in prompt and "def test_case" not in prompt
    assert task.environment_requirements.docker_image in six_gym_pg.DATABASE_IMAGES.values()
    verifier = {item.path for item in task.resources.verifier}
    assert {"grade.py", "meta.json", "postgresql_utils.py", "single_instance_eval_postgresql.py"} <= verifier
    assert task.grader.placement.environment.docker_image == task.environment_requirements.docker_image


def test_six_gym_pg_submissions_run_as_a_role_without_server_privileges():
    db_id = "movie_3"
    setup = six_gym_pg._setup_command(db_id)

    assert "CREATE ROLE root WITH LOGIN CREATEDB PASSWORD '123123'" in setup
    assert "SUPERUSER" not in setup
    assert "GRANT pg_signal_backend TO root" in setup
    # The template's objects belong to the submission's role, so its repairs can alter and drop them.
    assert "REASSIGN OWNED BY postgres TO root" in setup
    assert f"createdb -h 127.0.0.1 -U root {db_id} --template={db_id}_template" in setup


def test_six_gym_pg_book_database_builds_from_its_pinned_console_dump(tmp_path):
    book_root = tmp_path / "databases" / f"{six_gym_pg.BOOK_DB}_template"
    book_root.mkdir(parents=True)
    for name in six_gym_pg.BOOK_FILES:
        (book_root / name).write_text("SELECT 1;\n", encoding="utf-8")
    context = ConversionContext({six_gym_pg.BOOK_INPUT: StoragePath(str(tmp_path))}, None)
    task = six_gym_pg.convert(_row(_pg_row(db_id=six_gym_pg.BOOK_DB)), context)
    assert isinstance(task, TaskSpec)
    build = task.environment_requirements.docker_build
    assert isinstance(build, DockerBuildContext)
    assert len(build.files) == 1 + len(six_gym_pg.BOOK_FILES)
    assert "psql" in task.environment_requirements.setup_commands[0]


def test_six_gym_pg_rejects_unknown_database_and_dialect():
    assert isinstance(
        six_gym_pg.convert(_row(_pg_row(db_id="not_a_database")), ConversionContext({}, None)), ImportRejection
    )
    rejected = six_gym_pg.convert(_row(_pg_row(dialect="SQLite")), ConversionContext({}, None))
    assert isinstance(rejected, ImportRejection) and rejected.reason == "unsupported_dialect"
