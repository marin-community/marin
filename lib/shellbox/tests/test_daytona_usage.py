# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check inventory-based capacity reports at SDK and HTTP boundaries."""

import asyncio
import json
import sys
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

pytest.importorskip("daytona")

from daytona import AsyncDaytona, DaytonaConfig
from daytona_api_client_async import SandboxDesiredState, SandboxState
from rigging.secrets import SECRETS_DIR_ENV
from shellbox.backends.daytona import usage_cli
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.usage import (
    INVENTORY_READ_ATTEMPTS,
    OrganizationLimits,
    SandboxProfile,
    account_usage_from_client,
    usage_report,
)


class FlakyInventoryClient:
    """Yield one pre-set row sequence per whole-inventory read."""

    def __init__(self, passes):
        self.passes = passes
        self.reads = 0

    def list(self, **_kwargs):
        self.reads += 1
        rows = self.passes[min(self.reads, len(self.passes)) - 1]

        async def iterate():
            for row in rows:
                yield row

        return iterate()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None


LIMITS = OrganizationLimits(100, 100, 100, SandboxProfile(4, 8, 10))


@pytest.fixture(autouse=True)
def isolated_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path / "secrets"))


def sandbox(
    identifier,
    state=SandboxState.STARTED,
    *,
    organization_id="org",
    cpu=2,
    memory=4,
    disk=10,
    desired_state=SandboxDesiredState.STARTED,
):
    return SimpleNamespace(
        id=identifier,
        state=state,
        organization_id=organization_id,
        cpu=cpu,
        memory=memory,
        disk=disk,
        desired_state=desired_state,
    )


class InventoryClient:
    def __init__(self, rows):
        self.rows = rows

    def list(self, **_kwargs):
        async def iterate():
            for row in self.rows:
                yield row

        return iterate()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None


def test_usage_reads_every_http_page_and_never_calls_organization_api():
    async def scenario():
        requests = []
        states = ["started", "starting", "creating", "stopped", "archived", "error"]

        async def endpoint(request):
            if request.headers.get("Upgrade", "").lower() == "websocket":
                websocket = web.WebSocketResponse()
                await websocket.prepare(request)
                async for _ in websocket:
                    pass
                return websocket
            requests.append((request.method, request.path, request.query.get("cursor")))
            if request.method != "GET" or request.path != "/sandbox":
                return web.json_response({"message": "API key denied"}, status=403)
            offset = 0 if "cursor" not in request.query else 2
            rows = [
                {
                    "id": f"sandbox-{index}",
                    "organizationId": "org",
                    "name": f"sandbox-{index}",
                    "target": "us" if index < 2 else "eu",
                    "state": state,
                    "user": "root",
                    "public": False,
                    "cpu": 2,
                    "gpu": 0,
                    "memory": 4,
                    "disk": 10,
                    "labels": {},
                    "toolboxProxyUrl": "https://fixture.invalid/toolbox",
                }
                for index, state in enumerate(states)
            ]
            if offset and (request.query.get("sort"), request.query.get("order")) != ("createdAt", "asc"):
                # Activity changes after the first page move its last row past
                # the cursor in the provider's mutable default ordering.
                rows = [rows[0], rows[2], rows[1], *rows[3:]]
            return web.json_response(
                {"items": rows[:2] if offset == 0 else rows[2:], "nextCursor": "second" if offset == 0 else None}
            )

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", endpoint)
        async with TestServer(app) as server:
            async with AsyncDaytona(
                DaytonaConfig(api_key="fixture", api_url=str(server.make_url("")).rstrip("/"))
            ) as client:
                usage = await account_usage_from_client(client, LIMITS)
        report = usage_report(usage, SandboxProfile(2, 4, 10))
        assert requests == [("GET", "/sandbox", None), ("GET", "/sandbox", "second")]
        assert report["organization_id"] == "org"
        assert report["sandboxes"] == {
            "total": 6,
            "started": 1,
            "compute_charged": 3,
            "disk_charged": 4,
            "by_state": dict.fromkeys(states, 1),
        }
        assert report["resources"]["cpu"] == {"quota": 100, "used": 6, "remaining": 94, "available": 74}
        assert report["resources"]["memory_gib"]["used"] == 12
        assert report["resources"]["disk_gib"]["used"] == 40
        assert report["resources"]["memory_gib"]["quota"] == pytest.approx(100_000_000_000 / 2**30)
        assert report["max_concurrency"]["limit"] == 3

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("state", "desired_state", "compute", "disk"),
    [
        (SandboxState.CREATING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.RESTORING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.STARTED, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.STARTING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.STOPPING, SandboxDesiredState.STOPPED, 2, 10),
        (SandboxState.PENDING_BUILD, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.BUILDING_SNAPSHOT, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.UNKNOWN, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.PULLING_SNAPSHOT, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.FORKING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.PAUSING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.RESUMING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.STOPPED, SandboxDesiredState.STOPPED, 0, 10),
        (SandboxState.PAUSED, SandboxDesiredState.STOPPED, 0, 10),
        (SandboxState.ARCHIVING, SandboxDesiredState.STOPPED, 0, 10),
        (SandboxState.RESIZING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.RESIZING, SandboxDesiredState.STOPPED, 0, 10),
        (SandboxState.SNAPSHOTTING, SandboxDesiredState.STARTED, 2, 10),
        (SandboxState.SNAPSHOTTING, SandboxDesiredState.STOPPED, 0, 10),
        (SandboxState.ARCHIVED, SandboxDesiredState.STOPPED, 0, 0),
        (SandboxState.DESTROYED, SandboxDesiredState.STOPPED, 0, 0),
        (SandboxState.ERROR, SandboxDesiredState.STARTED, 0, 0),
    ],
)
def test_provider_transition_and_stopped_state_allocations_reduce_headroom(state, desired_state, compute, disk):
    row = sandbox("one", state, desired_state=desired_state)
    report = usage_report(asyncio.run(account_usage_from_client(InventoryClient([row]), LIMITS)))
    assert report["resources"]["cpu"]["used"] == compute
    assert report["resources"]["memory_gib"]["used"] == compute * 2
    assert report["resources"]["disk_gib"]["used"] == disk


@pytest.mark.parametrize(
    ("limits", "row", "expected"),
    [
        (OrganizationLimits(100, 1000, 1000, SandboxProfile(4, 8, 10)), sandbox("cpu", cpu=70), 5),
        (OrganizationLimits(1000, 100, 1000, SandboxProfile(4, 8, 10)), sandbox("memory", memory=65), 2),
        (OrganizationLimits(1000, 1000, 100, SandboxProfile(4, 8, 10)), sandbox("disk", disk=70), 0),
    ],
)
def test_capacity_reserves_total_quota_and_uses_the_binding_resource(limits, row, expected):
    usage = asyncio.run(account_usage_from_client(InventoryClient([row]), limits))
    report = usage_report(usage, SandboxProfile(2, 4, 10))
    assert report["max_concurrency"]["limit"] == expected


@pytest.mark.parametrize("profile", [SandboxProfile(5, 4, 10), SandboxProfile(2, 9, 10), SandboxProfile(2, 4, 11)])
def test_oversized_profile_cannot_be_admitted_even_with_free_quota(profile):
    usage = asyncio.run(account_usage_from_client(InventoryClient([]), LIMITS))
    report = usage_report(usage, profile)
    assert report["max_concurrency"]["limit"] == 0
    assert len(report["max_concurrency"]["exceeds_per_sandbox_maximum"]) == 1


def test_empty_inventory_reports_unused_quota_without_other_api_access():
    usage = asyncio.run(account_usage_from_client(InventoryClient([]), LIMITS))
    report = usage_report(usage, SandboxProfile(2, 4, 10), headroom=0)
    assert report["organization_id"] is None
    assert report["sandboxes"] == {"total": 0, "started": 0, "compute_charged": 0, "disk_charged": 0, "by_state": {}}
    assert report["max_concurrency"]["limit"] == 9


@pytest.mark.parametrize(
    "rows",
    [
        [sandbox("same"), sandbox("same")],
        [sandbox("one"), sandbox("two", organization_id="other")],
        [sandbox("missing-cpu", cpu=None)],
        [sandbox("missing-memory", memory=None)],
        [sandbox("missing-disk", disk=None)],
        [sandbox("stopped-missing-disk", SandboxState.STOPPED, disk=None)],
        [sandbox("unknown-state", state=None)],
        [sandbox("resizing-unknown-desired", SandboxState.RESIZING, desired_state=None)],
    ],
)
def test_uncertain_inventory_cannot_report_free_capacity(rows):
    with pytest.raises(ValueError):
        asyncio.run(account_usage_from_client(InventoryClient(rows), LIMITS))


def test_usage_cli_all_applies_each_org_quota_and_hides_credentials(monkeypatch, capsys):
    clients = {
        "eval-secret": InventoryClient([sandbox("eval", organization_id="eval-org")]),
        "rl-secret": InventoryClient([]),
        "data-secret": InventoryClient([sandbox("data", organization_id="data-org", cpu=1900)]),
    }
    monkeypatch.setattr(DaytonaConnection, "client_factory", lambda self: lambda: clients[self.api_key])
    for name, secret in (("EVAL", "eval-secret"), ("RL", "rl-secret"), ("DATA", "data-secret")):
        monkeypatch.setenv(f"DAYTONA_{name}_API_KEY", secret)
    monkeypatch.setattr(
        sys, "argv", ["shellbox-daytona-usage", "--all", "--cpu", "2", "--memory-gib", "4", "--disk-gib", "10", "--json"]
    )
    usage_cli.main()
    output = capsys.readouterr().out
    reports = json.loads(output)
    assert reports["eval"]["resources"]["cpu"]["quota"] == 2500
    assert reports["rl"]["resources"]["memory_gib"]["quota"] == pytest.approx(12_000_000_000_000 / 2**30)
    assert reports["data"]["resources"]["disk_gib"]["quota"] == pytest.approx(10_000_000_000_000 / 2**30)
    assert reports["data"]["max_concurrency"]["limit"] == 0
    assert reports["data"]["resources"]["cpu"]["remaining"] == 100
    assert reports["data"]["resources"]["cpu"]["available"] == 0
    assert reports["rl"]["organization_id"] is None
    assert all(secret not in output for secret in clients)


@pytest.mark.parametrize(
    ("key_env", "options"), [("SELECTED_DAYTONA_KEY", ["--limits", "data"]), ("DAYTONA_DATA_API_KEY", [])]
)
@pytest.mark.parametrize("credential_source", ["environment", "file", "file-over-environment"])
def test_usage_cli_selects_inferred_or_explicit_account_limits(
    tmp_path, monkeypatch, capsys, key_env, options, credential_source
):
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(key_env, raising=False)
    if credential_source == "environment":
        monkeypatch.setenv(key_env, "selected-secret")
    else:
        (tmp_path / key_env).write_text("selected-secret")
        if credential_source == "file-over-environment":
            monkeypatch.setenv(key_env, "stale-environment-secret")
    clients = {"selected-secret": InventoryClient([sandbox("one")])}
    monkeypatch.setattr(DaytonaConnection, "client_factory", lambda self: lambda: clients[self.api_key])
    monkeypatch.setattr(sys, "argv", ["shellbox-daytona-usage", "--api-key-env", key_env, *options, "--json"])
    usage_cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["account"] == "data"
    assert report["resources"]["cpu"]["quota"] == 2000
    assert report["resources"]["cpu"]["used"] == 2


def test_usage_cli_refuses_other_accounts_when_the_selected_secret_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    monkeypatch.delenv("DAYTONA_DATA_API_KEY", raising=False)
    monkeypatch.setenv("DAYTONA_API_KEY", "other-account")
    (tmp_path / "DAYTONA_RL_API_KEY").write_text("rl-account")
    monkeypatch.setattr(sys, "argv", ["shellbox-daytona-usage", "--api-key-env", "DAYTONA_DATA_API_KEY", "--json"])
    with pytest.raises(SystemExit, match="Missing Daytona credential: DAYTONA_DATA_API_KEY"):
        usage_cli.main()


def test_usage_cli_missing_keys_are_explicit_in_all_account_report(monkeypatch, capsys):
    for name in usage_cli.ACCOUNT_KEY_ENVS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["shellbox-daytona-usage", "--all", "--json"])
    usage_cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "eval": {"skipped": "missing DAYTONA_EVAL_API_KEY"},
        "rl": {"skipped": "missing DAYTONA_RL_API_KEY"},
        "data": {"skipped": "missing DAYTONA_DATA_API_KEY"},
    }


def test_inventory_rereads_after_a_repeated_id_and_reports_once():
    """A duplicated ID on one pagination pass is retried whole-inventory, not failed."""
    duplicate_pass = [sandbox("s-1"), sandbox("s-2"), sandbox("s-1")]
    clean_pass = [sandbox("s-1"), sandbox("s-2"), sandbox("s-3")]
    client = FlakyInventoryClient([duplicate_pass, clean_pass])

    async def scenario():
        return await account_usage_from_client(client, LIMITS)

    report = asyncio.run(scenario())
    assert client.reads == 2
    assert report.compute_sandboxes == 3


def test_inventory_fails_closed_after_the_bounded_retries():
    """Every pass repeating an ID still fails closed after INVENTORY_READ_ATTEMPTS reads."""
    duplicate_pass = [sandbox("s-1"), sandbox("s-1")]
    client = FlakyInventoryClient([duplicate_pass])

    async def scenario():
        return await account_usage_from_client(client, LIMITS)

    with pytest.raises(ValueError, match="Repeated sandbox ID in paginated inventory; retry the reading"):
        asyncio.run(scenario())
    assert client.reads == INVENTORY_READ_ATTEMPTS


def test_rejected_inventory_closes_each_provider_context_before_returning():
    context = ContextVar("inventory-request")
    closed = []

    class ContextInventory(FlakyInventoryClient):
        def list(self, **kwargs):
            rows = super().list(**kwargs)
            read_number = self.reads

            async def iterate():
                token = context.set(read_number)
                try:
                    async for row in rows:
                        yield row
                finally:
                    await rows.aclose()
                    context.reset(token)
                    closed.append(read_number)

            return iterate()

    async def scenario():
        client = ContextInventory([[sandbox("same"), sandbox("same")]])
        with pytest.raises(ValueError, match="Repeated sandbox ID"):
            await account_usage_from_client(client, LIMITS)
        assert closed == list(range(1, INVENTORY_READ_ATTEMPTS + 1))

    asyncio.run(scenario())
