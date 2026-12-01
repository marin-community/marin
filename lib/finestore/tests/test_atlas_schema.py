# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from finestore.atlas.schema import apply_migrations
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.docker


def source_head(engine: Engine) -> str:
    source_id = str(uuid4())
    with engine.begin() as connection:
        apply_migrations(connection)
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.source (id,canonical_id,display_name,upstream_url) "
                "VALUES (:id,:id,'fixture','https://example.invalid/source')"
            ),
            {"id": source_id},
        )
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.aggregate_head (aggregate_type,aggregate_id) "
                "VALUES ('source_registration',:id)"
            ),
            {"id": source_id},
        )
    return source_id


def append_registration(engine: Engine, source_id: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO atlas_ledger.transition "
                "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
                "fencing_token,actor,reason) VALUES "
                "(:event,'source_registration',:source,1,0,'registered','uninitialized','registered',"
                "0,'service:fixture','catalog registration')"
            ),
            {"event": str(uuid4()), "source": source_id},
        )


def test_foundation_install_preserves_serving_authority_and_existing_facts(atlas_engine: Engine):
    with atlas_engine.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE public.atlas_current (name TEXT PRIMARY KEY, load_id TEXT)")
        connection.exec_driver_sql("INSERT INTO public.atlas_current VALUES ('latest','legacy-load')")
        apply_migrations(connection)
    source_id = source_head(atlas_engine)
    append_registration(atlas_engine, source_id)
    with atlas_engine.begin() as connection:
        apply_migrations(connection)
        assert connection.exec_driver_sql("SELECT load_id FROM public.atlas_current").scalar_one() == "legacy-load"
        assert (
            connection.execute(
                text("SELECT registered FROM atlas_ledger.registered_source WHERE id=:id"), {"id": source_id}
            ).scalar_one()
            is True
        )


def test_registration_race_commits_one_event_and_one_derived_head(atlas_engine: Engine):
    source_id = source_head(atlas_engine)
    barrier = Barrier(2)

    def register() -> bool:
        barrier.wait(timeout=10)
        try:
            append_registration(atlas_engine, source_id)
            return True
        except DBAPIError as error:
            assert error.orig.args[0]["C"] in {"40001", "23505"}
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = list(pool.map(lambda _: register(), range(2)))
    assert sorted(winners) == [False, True]
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.transition").scalar_one() == 1
        assert connection.exec_driver_sql("SELECT revision,state FROM atlas_ledger.aggregate_head").one() == (
            1,
            "registered",
        )


def test_rolled_back_event_does_not_advance_derived_head(atlas_engine: Engine):
    source_id = source_head(atlas_engine)
    with pytest.raises(RuntimeError, match="injected before commit"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.transition "
                    "(id,aggregate_type,aggregate_id,revision,expected_revision,event,from_state,to_state,"
                    "fencing_token,actor,reason) VALUES "
                    "(:event,'source_registration',:source,1,0,'registered','uninitialized','registered',"
                    "0,'service:fixture','rollback case')"
                ),
                {"event": str(uuid4()), "source": source_id},
            )
            raise RuntimeError("injected before commit")
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.transition").scalar_one() == 0
        assert connection.exec_driver_sql("SELECT revision,state FROM atlas_ledger.aggregate_head").one() == (
            0,
            "uninitialized",
        )


def test_untyped_definition_cannot_commit_or_leave_an_orphan(atlas_engine: Engine):
    with atlas_engine.begin() as connection:
        apply_migrations(connection)
    with pytest.raises(DBAPIError, match="missing typed child"):
        with atlas_engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO atlas_ledger.definition (id,kind,name,version,digest) "
                    "VALUES (:id,'output_contract','fixture','1',:digest)"
                ),
                {"id": str(uuid4()), "digest": "a" * 64},
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.definition").scalar_one() == 0


def test_registered_fact_cannot_be_rewritten(atlas_engine: Engine):
    source_id = source_head(atlas_engine)
    append_registration(atlas_engine, source_id)
    with pytest.raises(DBAPIError, match="immutable Atlas fact"):
        with atlas_engine.begin() as connection:
            connection.execute(text("DELETE FROM atlas_ledger.transition WHERE aggregate_id=:id"), {"id": source_id})
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.transition").scalar_one() == 1


def test_takeover_rejects_former_owners_late_renewal(atlas_engine: Engine):
    source_id = source_head(atlas_engine)
    prior_event = str(uuid4())
    next_event = str(uuid4())
    sql = text(
        "INSERT INTO atlas_ledger.transition "
        "(id,aggregate_type,aggregate_id,revision,expected_revision,previous_event_id,event,"
        "from_state,to_state,fencing_token,actor,reason,owner,lease_expires_at) VALUES "
        "(:id,'source_registration',:source,:revision,:expected,:previous,:event,:prior,'claimed',"
        ":token,:owner,'lease test',:owner,:expires)"
    )
    with atlas_engine.begin() as connection:
        past, future = connection.exec_driver_sql(
            "SELECT clock_timestamp()-interval '1 hour',clock_timestamp()+interval '1 hour'"
        ).one()
        connection.execute(
            sql,
            {
                "id": prior_event,
                "source": source_id,
                "revision": 1,
                "expected": 0,
                "previous": None,
                "event": "claimed",
                "prior": "uninitialized",
                "token": 1,
                "owner": "service:old",
                "expires": past,
            },
        )
    with atlas_engine.begin() as connection:
        connection.execute(
            sql,
            {
                "id": next_event,
                "source": source_id,
                "revision": 2,
                "expected": 1,
                "previous": prior_event,
                "event": "claimed",
                "prior": "claimed",
                "token": 2,
                "owner": "service:new",
                "expires": future,
            },
        )
    with pytest.raises(DBAPIError, match="stale fencing token"):
        with atlas_engine.begin() as connection:
            connection.execute(
                sql,
                {
                    "id": str(uuid4()),
                    "source": source_id,
                    "revision": 3,
                    "expected": 2,
                    "previous": next_event,
                    "event": "renewed",
                    "prior": "claimed",
                    "token": 1,
                    "owner": "service:old",
                    "expires": future,
                },
            )
    with atlas_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT revision,owner FROM atlas_ledger.aggregate_head").one() == (
            2,
            "service:new",
        )
        assert connection.exec_driver_sql("SELECT count(*) FROM atlas_ledger.transition").scalar_one() == 2
