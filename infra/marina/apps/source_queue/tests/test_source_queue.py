# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Queue mutations, audit history, and Atlas reconciliation against a database."""

import pytest
from fastapi import HTTPException
from sqlalchemy import Connection, create_engine, text

from infra.marina.apps.source_queue.server import app

ACTOR = "tester@example.com"


@pytest.fixture()
def connection(database_url: str):
    engine = create_engine(database_url)
    try:
        with engine.begin() as opened:
            app.migrate(opened)
        with engine.connect() as opened:
            yield opened
    finally:
        engine.dispose()


def source_id(connection: Connection, key: str) -> int:
    return connection.execute(text("SELECT id FROM sources WHERE key = :key"), {"key": key}).scalar_one()


def events(connection: Connection, source_id: int) -> list[str]:
    rows = connection.execute(
        text("SELECT action, field FROM source_events WHERE source_id = :id ORDER BY id"), {"id": source_id}
    )
    return [row.action if row.field is None else f"{row.action}:{row.field}" for row in rows]


def test_migration_seeds_both_queues_once(connection: Connection) -> None:
    app.migrate(connection)

    kinds = dict(connection.execute(text("SELECT kind, count(*) FROM sources GROUP BY kind")).tuples().all())
    assert kinds["rl"] > 400
    assert kinds["sft"] > 40

    duplicates = connection.execute(
        text("SELECT kind, position, count(*) FROM sources GROUP BY kind, position HAVING count(*) > 1")
    ).all()
    assert duplicates == []
    assert (
        connection.execute(text("SELECT count(*) FROM sources WHERE ingested_by = 'atlas-reconcile'")).scalar_one() > 0
    )


def test_the_migration_loads_the_approved_priorities_once(connection: Connection) -> None:
    rl = connection.execute(
        text("SELECT count(*), count(priority), count(priority_reason) FROM sources WHERE kind = 'rl'")
    ).one()
    assert rl[0] > 400
    assert rl[1] == rl[0], "every RL source carries an approved priority"
    assert rl[2] == rl[0], "every RL source carries its one-line reason"
    assert connection.execute(text("SELECT count(priority) FROM sources WHERE kind = 'sft'")).scalar_one() == 0
    assert connection.execute(text("SELECT count(*) FROM sources WHERE needs_review IS NOT NULL")).scalar_one() > 0
    assert connection.execute(text("SELECT priorities_version FROM queue_meta")).scalar_one() == app.priorities_version()


def test_loading_priorities_never_overwrites_a_persons_choice(connection: Connection) -> None:
    identifier = source_id(connection, "pafitis:hardmath")
    app.edit_source(connection, identifier, {"priority": app.Priority.P2}, ACTOR)
    connection.execute(text("UPDATE queue_meta SET priorities_version = NULL"))
    app.load_priorities(connection)
    assert (
        connection.execute(text("SELECT priority FROM sources WHERE id = :id"), {"id": identifier}).scalar_one()
        == app.Priority.P2
    )


def test_a_reviewed_row_loses_its_flag_and_keeps_the_history(connection: Connection) -> None:
    identifier = connection.execute(
        text("SELECT id FROM sources WHERE needs_review IS NOT NULL AND kind = 'rl' LIMIT 1")
    ).scalar_one()
    app.clear_review(connection, identifier, ACTOR)
    assert (
        connection.execute(text("SELECT needs_review FROM sources WHERE id = :id"), {"id": identifier}).scalar_one()
        is None
    )
    assert events(connection, identifier)[-1] == "review:needs_review"

    app.clear_review(connection, identifier, ACTOR)
    assert events(connection, identifier)[-1] == "review:needs_review", "a second review is a no-op"


def test_adding_a_source_appends_it_to_its_queue(connection: Connection) -> None:
    before = connection.execute(text("SELECT COALESCE(max(position), 0) FROM sources WHERE kind = 'sft'")).scalar_one()
    row = app.add_source(connection, app.NewSource(name="Example SFT traces", kind=app.Kind.SFT), ACTOR)
    assert row["position"] == before + 1
    assert row["state"] == app.State.NOT_STARTED
    assert events(connection, row["id"]) == ["add"]


def test_editing_records_each_changed_field_only(connection: Connection) -> None:
    identifier = source_id(connection, "ASDiv:asdiv")
    notes = connection.execute(text("SELECT notes FROM sources WHERE id = :id"), {"id": identifier}).scalar_one()
    changed = app.edit_source(connection, identifier, {"owner": "ben", "notes": notes}, ACTOR)
    assert changed == ["owner"]
    assert events(connection, identifier)[-1] == "edit:owner"

    unchanged = app.edit_source(connection, identifier, {"owner": "ben"}, ACTOR)
    assert unchanged == []
    assert events(connection, identifier).count("edit:owner") == 1


def test_sft_sources_cannot_be_prioritized(connection: Connection) -> None:
    identifier = connection.execute(text("SELECT id FROM sources WHERE kind = 'sft' ORDER BY id LIMIT 1")).scalar_one()
    with pytest.raises(HTTPException) as rejected:
        app.edit_source(connection, identifier, {"priority": app.Priority.P1}, ACTOR)
    assert rejected.value.status_code == 400


def test_checking_off_records_who_did_it(connection: Connection) -> None:
    identifier = source_id(connection, "pafitis:hardmath")
    app.mark_ingested(connection, identifier, ACTOR, "landed in the v12 release")

    row = connection.execute(text("SELECT * FROM sources WHERE id = :id"), {"id": identifier}).mappings().one()
    assert row["state"] == app.State.INGESTED
    assert row["ingested_by"] == ACTOR
    assert row["ingested_at"] is not None
    assert events(connection, identifier)[-1] == "check_off:state"

    app.reopen_source(connection, identifier, ACTOR, None)
    row = connection.execute(text("SELECT * FROM sources WHERE id = :id"), {"id": identifier}).mappings().one()
    assert row["state"] == app.State.NOT_STARTED
    assert row["ingested_by"] is None
    assert events(connection, identifier)[-1] == "reopen:state"


def test_state_edits_cannot_fake_an_ingested_source(connection: Connection) -> None:
    identifier = source_id(connection, "pafitis:hardmath")
    with pytest.raises(HTTPException) as rejected:
        app.edit_source(connection, identifier, {"state": app.State.INGESTED}, ACTOR)
    assert rejected.value.status_code == 400


def test_reordering_rewrites_positions_and_rejects_foreign_ids(connection: Connection) -> None:
    ids = [row.id for row in connection.execute(text("SELECT id FROM sources WHERE kind = 'sft' ORDER BY position, id"))]
    app.reorder_queue(connection, app.Kind.SFT, list(reversed(ids)), ACTOR)
    positions = [
        row.position
        for row in connection.execute(text("SELECT position FROM sources WHERE kind = 'sft' ORDER BY position"))
    ]
    assert positions == list(range(1, len(ids) + 1))
    assert (
        connection.execute(text("SELECT id FROM sources WHERE kind = 'sft' ORDER BY position LIMIT 1")).scalar_one()
        == ids[-1]
    )

    rl_id = connection.execute(text("SELECT id FROM sources WHERE kind = 'rl' LIMIT 1")).scalar_one()
    with pytest.raises(HTTPException) as rejected:
        app.reorder_queue(connection, app.Kind.SFT, [rl_id], ACTOR)
    assert rejected.value.status_code == 400


def test_atlas_checks_off_newly_available_sources_but_respects_a_rejection(connection: Connection) -> None:
    candid = source_id(connection, "pafitis:hardmath")
    rejected = source_id(connection, "ASDiv:asdiv")
    connection.execute(
        text("UPDATE sources SET atlas_source_id = key, atlas_status = NULL WHERE id IN (:a, :b)"),
        {"a": candid, "b": rejected},
    )
    connection.commit()

    app.apply_atlas(
        connection,
        {
            "pafitis:hardmath": {"id": "pafitis:hardmath", "status": "Available"},
            "ASDiv:asdiv": {"id": "ASDiv:asdiv", "status": "Available"},
        },
    )

    candid_row = connection.execute(text("SELECT * FROM sources WHERE id = :id"), {"id": candid}).mappings().one()
    rejected_row = connection.execute(text("SELECT * FROM sources WHERE id = :id"), {"id": rejected}).mappings().one()
    assert candid_row["atlas_status"] == "Available"
    assert candid_row["state"] == app.State.INGESTED
    assert candid_row["ingested_by"] == app.RECONCILE_ACTOR
    assert rejected_row["atlas_status"] == "Available"
    assert rejected_row["state"] == app.State.REJECTED
    assert "atlas_status:atlas_status" in events(connection, rejected)


def test_board_reports_both_queues_and_the_reconciliation(connection: Connection) -> None:
    payload = app.board_payload(connection)
    assert payload["counts"]["rl"]["total"] > 400
    assert payload["counts"]["sft"]["total"] > 40
    assert payload["counts"]["atlas_available"] > 0
    assert {source["kind"] for source in payload["sources"]} == {"rl", "sft"}
    assert payload["atlas"]["url"].startswith("https://atlas.oa.dev/")
