# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
from uuid import UUID

import pytest
from finestore.atlas.dispatch_store import load_dispatch_contract
from finestore.atlas.schema import MIGRATION_NAME, foundation_sql, install_schema
from finestore.testing.atlas import AtlasFixture
from finestore.testing.atlas_dispatch import seed_dispatched_run
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def test_schema_upgrade_preserves_foundation_digest_and_serving_pointer(atlas_engine: Engine):
    statements = foundation_sql()
    digest = sha256("\n".join(statements).encode()).hexdigest()
    with atlas_engine.begin() as connection:
        connection.exec_driver_sql("CREATE SCHEMA atlas_ledger")
        connection.exec_driver_sql(
            "CREATE TABLE atlas_ledger.migration "
            "(name TEXT PRIMARY KEY,sha256 TEXT NOT NULL,installed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        for statement in statements:
            connection.exec_driver_sql(statement)
        connection.execute(
            text("INSERT INTO atlas_ledger.migration (name,sha256) VALUES (:name,:digest)"),
            {"name": MIGRATION_NAME, "digest": digest},
        )
        connection.exec_driver_sql("CREATE TABLE public.atlas_current (name TEXT PRIMARY KEY,load_id TEXT)")
        connection.exec_driver_sql("INSERT INTO public.atlas_current VALUES ('latest','legacy-cut')")
    with atlas_engine.begin() as connection:
        install_schema(connection)
    with atlas_engine.begin() as connection:
        install_schema(connection)
        migrations = connection.exec_driver_sql("SELECT name,sha256 FROM atlas_ledger.migration ORDER BY name").all()
        assert migrations[0] == (MIGRATION_NAME, digest)
        assert len(migrations) == 2
        assert connection.exec_driver_sql("SELECT load_id FROM public.atlas_current").scalar_one() == "legacy-cut"
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.output_role_requirement").scalar_one() == 0


def test_dispatch_can_be_reconstructed_without_requester_memory(atlas_engine: Engine, atlas_case: AtlasFixture):
    values = seed_dispatched_run(atlas_engine, atlas_case, maximum_cost_microunits=30)
    with atlas_engine.connect() as connection:
        restored = load_dispatch_contract(connection, UUID(values["intent"]))
        assert restored.argv == ("python", "-m", "fixture.root", "--label", "exact spaces; $literal", "")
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
