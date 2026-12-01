# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from uuid import UUID, uuid4

import pytest
from finestore.atlas.dispatch import dispatch_plan_sha256
from finestore.atlas.dispatch_store import load_dispatch_contract, register_dispatch_contract
from finestore.atlas.schema import apply_migrations
from finestore.testing.atlas import AtlasFixture, seed_atlas, take_over
from finestore.testing.atlas_dispatch import (
    seed_another_stage,
    seed_dispatch_intent,
    seed_dispatch_plan,
    seed_dispatched_run,
)
from finestore.testing.atlas_migration import FIRST_MIGRATION, install_first_migration_only
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def test_schema_upgrade_preserves_foundation_digest_and_serving_pointer(atlas_engine: Engine):
    with atlas_engine.begin() as connection:
        digest = install_first_migration_only(connection)
        connection.exec_driver_sql("CREATE TABLE public.atlas_current (name TEXT PRIMARY KEY,load_id TEXT)")
        connection.exec_driver_sql("INSERT INTO public.atlas_current VALUES ('latest','legacy-cut')")
    with atlas_engine.begin() as connection:
        apply_migrations(connection)
    with atlas_engine.begin() as connection:
        apply_migrations(connection)
        migrations = connection.exec_driver_sql(
            "SELECT name,sha256 FROM atlas_ledger.schema_migrations ORDER BY name"
        ).all()
        assert migrations[0] == (FIRST_MIGRATION, digest)
        assert len(migrations) == 7
        assert connection.exec_driver_sql("SELECT load_id FROM public.atlas_current").scalar_one() == "legacy-cut"
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_role_requirement").scalar_one() == 0


def test_dispatch_can_be_reconstructed_without_requester_memory(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    with atlas_engine.connect() as connection:
        restored = load_dispatch_contract(connection, UUID(values["intent"]))
        assert restored.argv == ("python", "-m", "fixture.root", "--label", "exact spaces; $literal", "")
        assert restored.scheduler_job_name == values["scheduler_job"]
        assert restored.maximum_cost_microunits == 30
        assert restored.resources.cpu_millicores == 1000
        assert restored.retries.timeout_seconds == 300
        assert [(ref.environment_name, ref.provider, ref.reference) for ref in restored.secrets] == [
            ("FIXTURE_TOKEN", "environment", "FIXTURE_TOKEN")
        ]
        assert (
            connection.exec_driver_sql(
                "SELECT maximum_cost_microunits FROM atlas_ledger.budget_reservation"
            ).scalar_one()
            == 30
        )


def test_upgrade_refuses_unresolved_legacy_dispatch_instead_of_ignoring_it(atlas_engine: Engine):
    with atlas_engine.begin() as connection:
        install_first_migration_only(connection)
        case = seed_atlas(connection)
    take_over(atlas_engine, case)
    with atlas_engine.begin() as connection:
        seed_dispatch_intent(connection, case, intent_id=str(uuid4()), request_sha256="a" * 64)
    with pytest.raises(DBAPIError, match="resolve legacy open dispatch intents"):
        with atlas_engine.begin() as connection:
            apply_migrations(connection)
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.schema_migrations").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1


def test_dispatch_secret_ordinals_cannot_have_gaps(atlas_engine: Engine, atlas_case: AtlasFixture):
    take_over(atlas_engine, atlas_case)
    with pytest.raises(DBAPIError, match="secret ordinals must be contiguous"):
        with atlas_engine.begin() as connection:
            intent_id = str(uuid4())
            plan = seed_dispatch_plan(connection, atlas_case, intent_id, maximum_cost_microunits=30)
            seed_dispatch_intent(connection, atlas_case, intent_id=intent_id, request_sha256=dispatch_plan_sha256(plan))
            register_dispatch_contract(connection, plan)
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.dispatch_secret_reference "
                    "(intent_id,ordinal,environment_name,provider,reference) VALUES (:intent,2,"
                    "'SECOND','iris','second-key')"
                ),
                {"intent": intent_id},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 0


def test_iris_secret_reference_rejects_inline_values(atlas_engine: Engine, atlas_case: AtlasFixture):
    take_over(atlas_engine, atlas_case)
    with pytest.raises(DBAPIError) as error:
        with atlas_engine.begin() as connection:
            intent_id = str(uuid4())
            plan = seed_dispatch_plan(connection, atlas_case, intent_id, maximum_cost_microunits=30)
            seed_dispatch_intent(connection, atlas_case, intent_id=intent_id, request_sha256=dispatch_plan_sha256(plan))
            register_dispatch_contract(connection, plan)
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.dispatch_secret_reference "
                    "(intent_id,ordinal,environment_name,provider,reference) VALUES (:intent,1,"
                    "'SECOND','iris','not an identifier=value')"
                ),
                {"intent": intent_id},
            )
    assert error.value.orig.args[0]["C"] == "23514"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 0


def test_new_intent_cannot_claim_another_intents_scheduler_job(atlas_engine: Engine, atlas_case: AtlasFixture):
    original = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    other = seed_another_stage(atlas_engine, atlas_case, stage_key="other")
    with pytest.raises(DBAPIError) as error:
        seed_dispatched_run(
            atlas_engine, other, maximum_cost_microunits=30, scheduler_job_name=original["scheduler_job"]
        )
    assert error.value.orig.args[0]["C"] == "23514"
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.dispatch_intent").scalar_one() == 1
        assert (
            connection.exec_driver_sql("SELECT scheduler_job_name FROM atlas_ledger.dispatch_descriptor").scalar_one()
            == original["scheduler_job"]
        )


def test_committed_dispatch_arguments_and_references_are_sealed(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    for statement in (
        "INSERT INTO atlas_ledger.dispatch_argument (intent_id,ordinal,argument) VALUES (:intent,6,'late')",
        "INSERT INTO atlas_ledger.dispatch_secret_reference "
        "(intent_id,ordinal,environment_name,provider,reference) VALUES (:intent,1,'LATE','environment','LATE')",
    ):
        with pytest.raises(DBAPIError, match="fact children are already sealed"):
            with atlas_engine.begin() as connection:
                connection.execute(text(statement), values)
    with pytest.raises(DBAPIError, match="immutable Atlas fact"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text("UPDATE atlas_ledger.dispatch_descriptor SET timeout_seconds=1 WHERE intent_id=:intent"), values
            )
    with atlas_engine.connect() as connection:
        restored = load_dispatch_contract(connection, UUID(values["intent"]))
        assert len(restored.argv) == 6
        assert len(restored.secrets) == 1
        assert restored.retries.timeout_seconds == 300
