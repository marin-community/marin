# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The read-only query transport is enforced by Postgres, not by its own checks.

The catalog release guard probes a staged load through this transport, so these
tests prove the boundary itself: the reader role cannot write even when the
transaction mode is flipped off, the transaction mode blocks writes even when a
SECURITY DEFINER function would otherwise have the grants, and a client that
requests read-only execution refuses a response the server did not execute
read-only.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from marina.applets import AppletStore, InvalidQuery, package_applet, read_applet_package
from marina.client import applet_query
from marina.database_setup import APPLET_READER_ROLE, ensure_applet_provisioning
from marina.db import UrlDatabase
from marina.server import MarinaConfig, create_app
from marina.testing import isolated_database
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

DEMO_APPLET = Path(__file__).parents[1] / "examples" / "problem-set-app"


@pytest.fixture()
def isolated_url(database_url: str) -> Iterator[str]:
    # One throwaway database per test: these tests publish applets, and a shared
    # database would leak them into other tests' directory listings.
    with isolated_database(database_url) as url:
        yield url


@pytest.fixture()
def store(tmp_path: Path, isolated_url: str) -> Iterator[AppletStore]:
    database = UrlDatabase(isolated_url)
    applet_store = AppletStore(database)
    ensure_applet_provisioning(applet_store.engine)
    applet_store.migrate()
    try:
        yield applet_store
    finally:
        applet_store.close()


@pytest.fixture()
def applet_id(store: AppletStore) -> Iterator[uuid.UUID]:
    package = read_applet_package(package_applet(DEMO_APPLET))
    yield store.publish(package, "owner").applet_id


@pytest.fixture()
def client(tmp_path: Path, isolated_url: str) -> Iterator[TestClient]:
    database = UrlDatabase(isolated_url)
    applet_store = AppletStore(database)
    ensure_applet_provisioning(applet_store.engine)
    applet_store.migrate()
    config = MarinaConfig(data_root=str(tmp_path / "data"), iap_audience=None, database=database)
    with TestClient(create_app(config), client=("127.0.0.1", 40000)) as test_client:
        yield test_client
    applet_store.close()


@pytest.fixture()
def published(client: TestClient) -> str:
    return client.post("/api/marina/applets", content=package_applet(DEMO_APPLET)).json()["id"]


def problem_count(store: AppletStore, applet_id: uuid.UUID) -> int:
    rows = store.query(applet_id, "SELECT count(*) AS count FROM problems", {}, read_only=True)["rows"]
    return int(rows[0]["count"])


def http_problem_count(client: TestClient, applet_id: str) -> int:
    response = client.post(
        f"/a/{applet_id}/query",
        json={"sql": "SELECT count(*) AS count FROM problems", "parameters": {}, "read_only": True},
    )
    assert response.status_code == 200
    return int(response.json()["rows"][0]["count"])


def test_read_only_role_reads_tables_created_after_publish(store: AppletStore, applet_id: str) -> None:
    """Tables the app adds later through its writable transport stay readable read-only.

    The catalog release guard reads lifecycle rows the loader staged through the
    writer transport after the last publish, so the publish-time default
    privileges must keep granting the reader role SELECT on those tables.
    """
    store.query(applet_id, "CREATE TABLE staged_rows (id INTEGER PRIMARY KEY, label TEXT)", {})
    store.query(applet_id, "INSERT INTO staged_rows VALUES (1, 'later')", {})
    rows = store.query(applet_id, "SELECT label FROM staged_rows WHERE id = 1", {}, read_only=True)
    assert rows["rows"] == [{"label": "later"}]


def test_read_only_query_serves_select_and_with(store: AppletStore, applet_id: str) -> None:
    selected = store.query(applet_id, "SELECT answer FROM problems WHERE id = 1", {}, read_only=True)
    assert selected["rows"] == [{"answer": 84}]
    assert selected["read_only"] is True
    wrapped = store.query(
        applet_id,
        "WITH candidates AS (SELECT id FROM problems WHERE answer >= 40) " "SELECT count(*) AS count FROM candidates",
        {},
        read_only=True,
    )
    assert wrapped["rows"] == [{"count": 2}]
    assert wrapped["read_only"] is True


def test_read_only_query_rejects_write_statements(store: AppletStore, applet_id: str) -> None:
    statements = [
        "INSERT INTO problems VALUES (10, 'new', 0)",
        "UPDATE problems SET answer = 0",
        "DELETE FROM problems",
        "TRUNCATE problems",
        "CREATE TABLE smuggled (id INTEGER)",
        "ALTER TABLE problems ADD COLUMN smuggled INTEGER",
        "WITH moved AS (DELETE FROM problems RETURNING id) SELECT id FROM moved",
        "SELECT 1; INSERT INTO problems VALUES (11, 'split', 0)",
    ]
    for statement in statements:
        with pytest.raises(InvalidQuery):
            store.query(applet_id, statement, {}, read_only=True)
    assert problem_count(store, applet_id) == 3


def test_read_only_engine_refuses_writes_the_checks_cannot_see(store: AppletStore, applet_id: str) -> None:
    """Bypass the statement validator and write through the read-only engine itself."""
    schema = store.schema(applet_id)
    for _attempt in range(2):  # the second write runs on a reset (DISCARD ALL) connection
        with store._query_engines.engine(schema, APPLET_READER_ROLE, read_only=True) as engine:
            with engine.begin() as connection:
                with pytest.raises(DBAPIError):
                    connection.execute(text("INSERT INTO problems VALUES (10, 'engine', 0)"))
                connection.rollback()  # clear the aborted state before the block commits
    assert problem_count(store, applet_id) == 3


def test_read_only_role_is_an_independent_boundary(store: AppletStore, applet_id: str) -> None:
    """Flip the transaction mode off: the reader role still has no write grants."""
    schema = store.schema(applet_id)
    with store._query_engines.engine(schema, APPLET_READER_ROLE, read_only=True) as engine:
        with engine.connect() as connection:
            connection.execute(text("SET default_transaction_read_only = off"))
            connection.commit()
            with pytest.raises(DBAPIError):
                connection.execute(text("INSERT INTO problems VALUES (10, 'grants', 0)"))
            connection.rollback()
    assert problem_count(store, applet_id) == 3


def test_read_only_transaction_blocks_definer_function_writes(store: AppletStore, applet_id: str) -> None:
    """A SECURITY DEFINER function owns its writes; the transaction mode still refuses them."""
    function = (
        "CREATE OR REPLACE FUNCTION write_problem() RETURNS void LANGUAGE SQL SECURITY DEFINER AS "
        "$$ INSERT INTO problems VALUES (9, 'definer', 1) $$"
    )
    store.query(applet_id, function, {})
    with pytest.raises(DBAPIError) as raised:
        store.query(applet_id, "SELECT write_problem()", {}, read_only=True)
    assert "read-only transaction" in str(raised.value.orig)
    assert problem_count(store, applet_id) == 3
    # The same call through the writable transport succeeds, so the failure came from
    # the read-only execution, not from the function.
    store.query(applet_id, "SELECT write_problem()", {})
    assert problem_count(store, applet_id) == 4


def test_query_route_reports_read_only_execution(client: TestClient, published: str) -> None:
    endpoint = f"/a/{published}/query"
    normal = client.post(endpoint, json={"sql": "SELECT count(*) AS count FROM problems", "parameters": {}})
    assert normal.status_code == 200
    assert "read_only" not in normal.json()

    guarded = client.post(
        endpoint,
        json={"sql": "SELECT count(*) AS count FROM problems", "parameters": {}, "read_only": True},
    )
    assert guarded.status_code == 200
    assert guarded.json()["read_only"] is True

    mistyped = client.post(
        endpoint,
        json={"sql": "SELECT count(*) AS count FROM problems", "parameters": {}, "read_only": "yes"},
    )
    assert mistyped.status_code == 400

    writing = client.post(
        endpoint,
        json={"sql": "INSERT INTO problems VALUES (10, 'new', 0)", "parameters": {}, "read_only": True},
    )
    assert writing.status_code == 400
    assert http_problem_count(client, published) == 3


def test_versioned_query_route_reports_read_only_execution(client: TestClient, published: str) -> None:
    guarded = client.post(
        f"/a/{published}/v/1/query",
        json={"sql": "SELECT count(*) AS count FROM problems", "parameters": {}, "read_only": True},
    )
    assert guarded.status_code == 200
    assert guarded.json()["read_only"] is True


def test_client_refuses_unconfirmed_read_only_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that ignores the read-only flag must not downgrade the transport silently."""
    sent: list[dict[str, Any]] = []
    server_ignores_flag = False

    def fake_marina_request(url: str, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if method == "GET":
            return {"authenticated_url": url}
        sent.append(kwargs["json_body"])
        if server_ignores_flag or "read_only" not in kwargs["json_body"]:
            return {"columns": [], "rows": [], "row_count": 0}
        return {"columns": [], "rows": [], "row_count": 0, "read_only": True}

    monkeypatch.setattr("marina.client.marina_request", fake_marina_request)

    plain = applet_query("https://marina.test", "00000000-0000-0000-0000-000000000001")
    assert plain("SELECT 1", {}) == {"columns": [], "rows": [], "row_count": 0}
    assert sent[-1] == {"sql": "SELECT 1", "parameters": {}}

    guarded = applet_query("https://marina.test", "00000000-0000-0000-0000-000000000001", read_only=True)
    assert guarded("SELECT 1", {})["read_only"] is True
    assert sent[-1]["read_only"] is True

    server_ignores_flag = True
    with pytest.raises(ValueError, match="read-only"):
        guarded("SELECT 1", {})
    assert len(sent) == 3  # the refused exchange posted once and nothing followed
