# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gzip
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Request, Response
from fastmcp import Client
from fastmcp.exceptions import ToolError
from marina.applet_mcp import ReleasedApplications
from marina.applets import (
    AppletConflict,
    AppletForbidden,
    AppletRuntime,
    AppletStore,
    package_applet,
    read_applet_package,
)
from marina.auth import ADMIN_ROLE, USER_ROLE, CfAccessConfig, build_policy, parse_cf_access_service_tokens
from marina.db import UrlDatabase
from marina.http_encoding import API_GZIP_MIN_BYTES
from marina.mcp import marina_mcp
from marina.preview import install_preview_sources
from marina.runtime import JobPermission, JobRunner, RuntimeConfig
from marina.server import (
    AGENT_ORIGIN_ENV,
    CANONICAL_ORIGIN_ENV,
    CF_ACCESS_ALLOWED_DOMAINS_ENV,
    CF_ACCESS_AUDIENCE_ENV,
    CF_ACCESS_SERVICE_TOKENS_ENV,
    CF_ACCESS_TEAM_DOMAIN_ENV,
    DATA_ROOT_ENV,
    MARINA_SURFACE_ENV,
    MCP_PATH,
    MCP_READ_PATH,
    REQUIRE_REGISTERED_APPS_ENV,
    AgentPanelService,
    MarinaConfig,
    MarinaSurface,
    call_applet_api,
    create_app,
)
from marina.sources import discover_apps, load_manifest
from marina.testing import isolated_database
from mcp_types import LATEST_PROTOCOL_VERSION
from rigging.auth import CF_ACCESS_JWT_ASSERTION_HEADER
from rigging.server_auth import ANONYMOUS_ADMIN, CfAccessServiceToken, identity_scope
from starlette.testclient import TestClient

TASKTROVE_MANIFEST = """
title = "TaskTrove"
description = "Browse tasks."
connect_src = ["https://huggingface.co"]
build_command = "true"
"""


def write_app(apps_dir: Path, name: str, manifest: str = TASKTROVE_MANIFEST, built: bool = True) -> Path:
    root = apps_dir / name
    root.mkdir(parents=True)
    (root / "applet.toml").write_text(f'name = "{name}"\n' + manifest)
    if built:
        (root / "dist" / "static").mkdir(parents=True)
        (root / "dist" / "index.html").write_text("<title>TaskTrove</title>")
        (root / "dist" / "static" / "app.js").write_text("console.log(1)")
        with gzip.open(root / "dist" / "labels.json.gz", "wt") as f:
            f.write('{"a": 1}')
    return root


def write_api_app(apps_dir: Path, name: str) -> Path:
    sys.modules.pop(f"{name}.app", None)
    sys.modules.pop(name, None)
    root = write_app(apps_dir, name)
    (root / "__init__.py").write_text("")
    (root / "applet.toml").write_text((root / "applet.toml").read_text() + 'python_entrypoint = "app:create_api"\n')
    (root / "app.py").write_text(
        """from fastapi import FastAPI, Request
from marina.apps import RegisteredApi, Services, registered_api
from marina.mcp import OperationRisk, operation_extension
from pydantic import BaseModel
from rigging.server_auth import get_verified_identity


class FeedbackRequest(BaseModel):
    grade: int


class FeedbackResponse(BaseModel):
    body: dict[str, int]
    query: str | None
    request_id: str | None


class IdentityResponse(BaseModel):
    user: str


def create_api(_services: Services) -> RegisteredApi:
    api = FastAPI()

    @api.post(
        "/feedback",
        operation_id="feedback",
        description="Record one feedback grade for a search execution.",
        response_model=FeedbackResponse,
        openapi_extra=operation_extension(OperationRisk.WRITE),
    )
    async def feedback(body: FeedbackRequest, request: Request, execution: str | None = None) -> FeedbackResponse:
        return FeedbackResponse(body=body.model_dump(), query=execution, request_id=request.headers.get("x-request-id"))

    @api.get(
        "/whoami",
        operation_id="whoami",
        description="Return the verified Marina caller.",
        response_model=IdentityResponse,
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    async def whoami() -> IdentityResponse:
        return IdentityResponse(user=get_verified_identity().user_id)

    @api.get(
        "/internal",
        operation_id="internal_secret",
        description="An ordinary HTTP route that agents must not discover.",
    )
    async def internal() -> dict[str, bool]:
        return {"secret": True}

    return registered_api(api)
"""
    )
    return root


def config_for(tmp_path: Path, source_database: str) -> MarinaConfig:
    data_root = tmp_path / "data"
    (data_root / "tasktrove").mkdir(parents=True, exist_ok=True)
    database = UrlDatabase(source_database)
    install_preview_sources(tmp_path / "apps", database)
    return MarinaConfig(data_root=str(data_root), database=database)


@pytest.fixture
def source_database(database_url: str):
    with isolated_database(database_url) as url:
        yield url


@pytest.fixture
def client(tmp_path: Path, source_database: str) -> TestClient:
    write_app(tmp_path / "apps", "tasktrove")
    config = config_for(tmp_path, source_database)
    (tmp_path / "data" / "tasktrove" / "sources.json").write_text('[{"source": "a"}]')
    (tmp_path / "data" / "tasktrove" / "tasks.parquet").write_bytes(b"0123456789")
    with gzip.open(tmp_path / "data" / "tasktrove" / "labels.json.gz", "wt") as f:
        f.write("[1, 2]")
    return TestClient(create_app(config), client=("127.0.0.1", 40000))


def test_manifest_rejects_unknown_keys(tmp_path: Path) -> None:
    root = write_app(tmp_path, "bad", manifest=TASKTROVE_MANIFEST + 'hostname = "x"\n')
    with pytest.raises(ValueError, match="unknown keys"):
        load_manifest(root)


def test_manifest_parses_agent_panel_configuration(tmp_path: Path) -> None:
    manifest = load_manifest(
        write_app(
            tmp_path,
            "tasktrove",
            manifest=TASKTROVE_MANIFEST
            + """
[agent]
profile = "marina"
repository = "marin-community/marin"
starters = ["What is on this page?"]
""",
        )
    )

    assert manifest.agent is not None
    assert manifest.agent.profile == "marina"
    assert manifest.agent.repository == "marin-community/marin"
    assert manifest.agent.starters == ("What is on this page?",)


def test_discovery_skips_shared_directories_and_removed_apps_cached_output(tmp_path: Path) -> None:
    write_app(tmp_path, "tasktrove")
    (tmp_path / "_shared").mkdir()
    (tmp_path / "removed-app" / "dist").mkdir(parents=True)
    (tmp_path / "removed-app" / "dist" / "index.html").write_text("cached build")
    assert [app.name for app in discover_apps(tmp_path)] == ["tasktrove"]


def test_app_directory_and_identity(client: TestClient) -> None:
    apps = client.get("/api/marina/apps").json()["apps"]
    assert [app["path"] for app in apps] == ["/tasktrove/"]
    me = client.get("/api/marina/me").json()
    assert me == {"user": "anonymous", "role": "admin"}


def test_agent_config_and_csp_are_enabled_by_app_manifest(tmp_path: Path, source_database: str) -> None:
    manifest = (
        TASKTROVE_MANIFEST
        + """
[agent]
profile = "marina"
repository = "marin-community/marin"
starters = ["What is on this page?"]
"""
    )
    write_app(tmp_path / "apps", "tasktrove", manifest=manifest)
    write_app(tmp_path / "apps", "plain")
    config = replace(
        config_for(tmp_path, source_database),
        agent_panel=AgentPanelService("https://loom.example"),
    )

    with TestClient(create_app(config), client=("127.0.0.1", 40000)) as configured:
        assert configured.get("/api/marina/agent/config", params={"app": "tasktrove"}).json() == {
            "enabled": True,
            "origin": "https://loom.example",
            "profile": "marina",
            "repository": "marin-community/marin",
            "starters": ["What is on this page?"],
        }
        assert configured.get("/api/marina/agent/config", params={"app": "plain"}).json() == {"enabled": False}
        assert "https://loom.example" in configured.get("/tasktrove/").headers["content-security-policy"]
        assert "https://loom.example" not in configured.get("/plain/").headers["content-security-policy"]


def test_agent_origin_rejects_insecure_remote_service(tmp_path: Path, source_database: str) -> None:
    write_app(tmp_path / "apps", "tasktrove")
    config = replace(config_for(tmp_path, source_database), agent_panel=AgentPanelService("http://loom.example"))

    with pytest.raises(ValueError, match=AGENT_ORIGIN_ENV):
        create_app(config)


def test_registered_application_is_searchable_and_callable_over_mcp(tmp_path: Path, source_database: str) -> None:
    write_api_app(tmp_path / "apps", "tasktrove")
    config = config_for(tmp_path, source_database)
    store = AppletStore(UrlDatabase(source_database))
    selected = store.named_applet("tasktrove")
    registered = AppletRuntime(store, config.data_root).registered_api(selected.id, selected.current_version)
    assert registered is not None
    server = marina_mcp({"tasktrove": registered.mcp})

    async def exercise_mcp():
        async with Client(server) as client:
            tools = await client.list_tools()
            found = await client.call_tool("find_tool", {"query": "record a feedback grade"})
            hidden = await client.call_tool("find_tool", {"query": "internal secret"})
            called = await client.call_tool(
                "call_tool",
                {"name": "tasktrove_feedback", "arguments": {"grade": 10, "execution": "17"}},
            )
            identity = await client.call_tool("call_tool", {"name": "tasktrove_whoami", "arguments": {}})
            return tools, found, hidden, called, identity

    with identity_scope(ANONYMOUS_ADMIN):
        tools, found, hidden, called, identity = asyncio.run(exercise_mcp())

    assert {tool.name for tool in tools} == {"find_tool", "call_tool"}
    (found_tool,) = found.data
    assert found_tool["name"] == "tasktrove_feedback"
    assert found_tool["inputSchema"]["required"] == ["grade"]
    assert found_tool["inputSchema"]["properties"]["grade"]["type"] == "integer"
    assert found_tool["outputSchema"]["properties"]["body"]["type"] == "object"
    assert found_tool["annotations"] == {
        "readOnlyHint": False,
        "destructiveHint": False,
        "openWorldHint": False,
    }
    assert found_tool["_meta"]["marina"] == {"risk": "write"}
    assert hidden.data == []
    assert called.data == {"body": {"grade": 10}, "query": "17", "request_id": None}
    assert identity.data == {"user": "anonymous"}

    async def exercise_read_mcp():
        read_server = marina_mcp({"tasktrove": registered.read_mcp})
        async with Client(read_server) as read_client:
            found_write = await read_client.call_tool("find_tool", {"query": "record a feedback grade"})
            found_read = await read_client.call_tool("find_tool", {"query": "verified Marina caller"})
            with pytest.raises(ToolError, match="Unknown tool"):
                await read_client.call_tool(
                    "call_tool",
                    {"name": "tasktrove_feedback", "arguments": {"grade": 10}},
                )
            return found_write, found_read

    with identity_scope(ANONYMOUS_ADMIN):
        found_write, found_read = asyncio.run(exercise_read_mcp())

    assert found_write.data == []
    assert [tool["name"] for tool in found_read.data] == ["tasktrove_whoami"]
    store.engine.dispose()


def test_mcp_is_served_over_authenticated_streamable_http(tmp_path: Path, source_database: str) -> None:
    write_api_app(tmp_path / "apps", "tasktrove")
    with TestClient(create_app(config_for(tmp_path, source_database)), client=("127.0.0.1", 40000)) as client:
        response = client.post(
            f"{MCP_PATH}/",
            headers={"accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        called = client.post(
            f"{MCP_PATH}/",
            headers={"accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "call_tool",
                    "arguments": {"name": "tasktrove_whoami", "arguments": {}},
                },
            },
        )
        read_initialized = client.post(
            f"{MCP_READ_PATH}/",
            headers={"accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": {
                    "protocolVersion": LATEST_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "Marina"
    assert called.status_code == 200
    assert read_initialized.status_code == 200
    assert called.json()["result"]["structuredContent"] == {"user": "anonymous"}


def test_static_file_and_spa_fallback(client: TestClient) -> None:
    file = client.get("/tasktrove/static/app.js")
    assert file.status_code == 200 and file.text == "console.log(1)"
    route = client.get("/tasktrove/s/some-source")
    assert route.status_code == 200 and "<title>TaskTrove</title>" in route.text
    assert "https://huggingface.co" in route.headers["content-security-policy"]
    assert client.get("/tasktrove", follow_redirects=False).headers["location"] == "/tasktrove/"


@pytest.mark.parametrize(
    ("accept_encoding", "size", "status", "extra_headers", "encoding", "varies"),
    [
        ("gzip", API_GZIP_MIN_BYTES + 1, 200, {}, "gzip", True),
        ("br, *;q=1, gzip;q=0", API_GZIP_MIN_BYTES + 1, 200, {}, None, True),
        ("gzip", API_GZIP_MIN_BYTES, 200, {}, None, False),
        ("gzip", API_GZIP_MIN_BYTES + 1, 206, {"Content-Range": "bytes 0-1024/2048"}, None, False),
        ("gzip", API_GZIP_MIN_BYTES + 1, 200, {"Content-Encoding": "gzip"}, "gzip", True),
        ("gzip", API_GZIP_MIN_BYTES + 1, 200, {"ETag": '"revision"'}, None, False),
        ("gzip", API_GZIP_MIN_BYTES + 1, 200, {"Cache-Control": "private, no-transform"}, None, False),
        ("gzip", API_GZIP_MIN_BYTES + 1, 200, {"Content-Digest": "sha-256=:YWJj:"}, None, False),
    ],
)
def test_applet_api_content_encoding(accept_encoding, size, status, extra_headers, encoding, varies):
    body = b"x" * size
    encoded = gzip.compress(body, compresslevel=1, mtime=0)
    upstream = FastAPI()

    @upstream.get("/payload")
    async def payload():
        headers = {"Vary": "Accept-Language", **extra_headers}
        if "Content-Encoding" in extra_headers:
            headers["Vary"] += ", Accept-Encoding"
            return Response(encoded, status_code=status, headers=headers)
        return Response(body, status_code=status, headers=headers)

    kernel = FastAPI()

    @kernel.get("/api/payload")
    async def api(request: Request):
        return await call_applet_api(upstream, request, "payload")

    headers = {"Accept-Encoding": accept_encoding}
    if status == 206:
        headers["Range"] = "bytes=0-1024"
    with TestClient(kernel) as client, client.stream("GET", "/api/payload", headers=headers) as response:
        assert response.status_code == status
        assert response.headers.get("Content-Encoding") == encoding
        assert response.headers["Vary"] == ("Accept-Language, Accept-Encoding" if varies else "Accept-Language")
        for name, value in extra_headers.items():
            assert response.headers[name] == value
        wire = b"".join(response.iter_raw())
    assert (gzip.decompress(wire) if encoding else wire) == body
    if "Content-Encoding" in extra_headers:
        assert wire == encoded


def test_precompressed_file_served_with_encoding(client: TestClient) -> None:
    response = client.get("/tasktrove/labels.json")
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"a": 1}


def test_data_files_come_from_the_data_root(client: TestClient) -> None:
    plain = client.get("/tasktrove/data/sources.json")
    assert plain.status_code == 200 and plain.json() == [{"source": "a"}]
    assert plain.headers["cache-control"] == "private, max-age=300"
    compressed = client.get("/tasktrove/data/labels.json")
    assert compressed.headers["content-encoding"] == "gzip" and compressed.json() == [1, 2]
    assert client.get("/tasktrove/data/missing.json").status_code == 404
    assert client.get("/tasktrove/data/..%2Fother%2Fx").status_code == 404


def test_data_files_come_from_the_manifest_url(tmp_path: Path, source_database: str) -> None:
    app_data = tmp_path / "release"
    app_data.mkdir()
    (app_data / "manifest.json").write_text('{"clean_tasks": 1450969}')
    write_app(
        tmp_path / "apps",
        "tasktrove",
        manifest=TASKTROVE_MANIFEST + f'data_url = "{app_data}"\n',
    )
    config = replace(config_for(tmp_path, source_database), data_root=str(tmp_path / "unused"))

    with TestClient(create_app(config), client=("127.0.0.1", 40000)) as app_client:
        response = app_client.get("/tasktrove/data/manifest.json")

    assert response.status_code == 200
    assert response.json() == {"clean_tasks": 1450969}


def test_data_files_support_head_and_byte_ranges(client: TestClient) -> None:
    head = client.head("/tasktrove/data/tasks.parquet")
    assert head.status_code == 200 and head.content == b""
    assert head.headers["accept-ranges"] == "bytes" and head.headers["content-length"] == "10"

    middle = client.get("/tasktrove/data/tasks.parquet", headers={"Range": "bytes=2-5"})
    assert middle.status_code == 206 and middle.content == b"2345"
    assert middle.headers["content-range"] == "bytes 2-5/10"

    suffix = client.get("/tasktrove/data/tasks.parquet", headers={"Range": "bytes=-3"})
    assert suffix.status_code == 206 and suffix.content == b"789"
    assert client.get("/tasktrove/data/tasks.parquet", headers={"Range": "bytes=10-"}).status_code == 416


def test_data_file_range_uses_s3_compatible_arguments(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"0123456789"

    class S3Filesystem:
        def isfile(self, _path: str) -> bool:
            return True

        def size(self, _path: str) -> int:
            return len(content)

        def cat_file(
            self,
            _path: str,
            version_id: str | None = None,
            start: int | None = None,
            end: int | None = None,
        ) -> bytes:
            assert version_id is None
            return content[start:end]

    monkeypatch.setattr("marina.server.filesystem_for", lambda _url: (S3Filesystem(), "release"))

    response = client.get("/tasktrove/data/tasks.parquet", headers={"Range": "bytes=2-5"})

    assert response.status_code == 206
    assert response.content == b"2345"


def test_non_loopback_without_edge_auth_is_denied(tmp_path: Path, source_database: str) -> None:
    write_app(tmp_path / "apps", "tasktrove")
    app = create_app(config_for(tmp_path, source_database))
    remote = TestClient(app, client=("10.0.0.7", 1234))
    assert remote.get("/api/marina/me").status_code == 401
    assert remote.post(f"{MCP_PATH}/").status_code == 401
    assert remote.get("/healthz").status_code == 200


def test_public_applet_surface_config_does_not_require_cf_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / "data"))
    monkeypatch.setenv(MARINA_SURFACE_ENV, MarinaSurface.PUBLIC_APPLETS)
    for name in (
        CF_ACCESS_TEAM_DOMAIN_ENV,
        CF_ACCESS_AUDIENCE_ENV,
        CF_ACCESS_ALLOWED_DOMAINS_ENV,
        CF_ACCESS_SERVICE_TOKENS_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    config = MarinaConfig.from_env()

    assert config.cf_access is None
    assert config.surface is MarinaSurface.PUBLIC_APPLETS


def test_an_app_named_for_a_kernel_route_is_rejected(tmp_path: Path, source_database: str) -> None:
    # The kernel's routes are installed first and FastAPI keeps the first match, so such an
    # app would silently lose those paths rather than fail.
    write_app(tmp_path / "apps", "healthz")
    with pytest.raises(ValueError, match="healthz"):
        create_app(config_for(tmp_path, source_database))


def aliased_client(tmp_path: Path, source_database: str) -> TestClient:
    write_api_app(tmp_path / "apps", "tasktrove")
    config = replace(
        config_for(tmp_path, source_database),
        host_apps={"old.example": "tasktrove"},
        canonical_origin="https://marina.example",
    )
    return TestClient(create_app(config), client=("127.0.0.1", 40000))


def test_aliased_host_redirects_into_its_app_on_the_canonical_origin(tmp_path: Path, source_database: str) -> None:
    client = aliased_client(tmp_path, source_database)
    response = client.get("/wiki/59?x=1", headers={"host": "old.example"}, follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "https://marina.example/tasktrove/wiki/59?x=1"
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/", headers={"host": "other.example"}).status_code == 200


def test_aliased_host_does_not_prefix_a_path_already_inside_its_app(tmp_path: Path, source_database: str) -> None:
    # A link written or cached against the alias's own prefix must not collect a second copy.
    client = aliased_client(tmp_path, source_database)
    for path in ("/tasktrove", "/tasktrove/", "/tasktrove/wiki/59"):
        response = client.get(path, headers={"host": "old.example"}, follow_redirects=False)
        assert response.headers["location"] == f"https://marina.example{path}"


def test_aliased_host_keeps_another_apps_name_inside_its_own_app(tmp_path: Path, source_database: str) -> None:
    # The alias belongs to one app, so a path is that app's even when it reads like another
    # app's name: an app could otherwise shadow a route the alias's own app serves.
    client = aliased_client(tmp_path, source_database)
    response = client.get("/notes/", headers={"host": "old.example"}, follow_redirects=False)
    assert response.headers["location"] == "https://marina.example/tasktrove/notes/"


def test_aliased_host_serves_legacy_api_path_without_a_redirect(tmp_path: Path, source_database: str) -> None:
    client = aliased_client(tmp_path, source_database)
    response = client.post(
        "/api/feedback?execution=17",
        headers={"host": "old.example", "x-request-id": "request-42"},
        json={"grade": 10},
        follow_redirects=False,
    )
    assert response.status_code == 200
    assert response.json() == {"body": {"grade": 10}, "query": "17", "request_id": "request-42"}


def test_a_page_whose_path_merely_starts_with_an_app_still_redirects(tmp_path: Path, source_database: str) -> None:
    client = aliased_client(tmp_path, source_database)
    response = client.get("/wiki/api/59", headers={"host": "old.example"}, follow_redirects=False)
    assert response.status_code == 307


def test_aliased_hosts_need_a_canonical_origin(tmp_path: Path, source_database: str) -> None:
    write_app(tmp_path / "apps", "tasktrove")
    config = replace(config_for(tmp_path, source_database), host_apps={"old.example": "tasktrove"})
    with pytest.raises(ValueError, match=CANONICAL_ORIGIN_ENV):
        create_app(config)


def test_named_release_updates_workers_and_mcp_without_restart(tmp_path: Path, source_database: str) -> None:
    source = write_api_app(tmp_path / "apps", "tasktrove")
    old_chunk = source / "dist/static/old.123.js"
    old_chunk.write_text("old_chunk()")
    config = config_for(tmp_path, source_database)
    store = AppletStore(UrlDatabase(source_database))
    selected = store.named_applet("tasktrove")
    with (
        TestClient(create_app(config), client=("127.0.0.1", 40000)) as first_worker,
        TestClient(create_app(config), client=("127.0.0.1", 40000)) as second_worker,
    ):
        assert first_worker.get("/tasktrove/api/whoami").json() == {"user": "anonymous"}
        runtime = AppletRuntime(store, config.data_root)
        server = marina_mcp({}, providers=[ReleasedApplications(store, runtime, read_only=True)])

        async def exercise_release():
            async with Client(server) as mcp:
                before = await mcp.call_tool("find_tool", {"query": "verified Marina caller"})
                (source / "app.py").write_text(
                    (source / "app.py")
                    .read_text()
                    .replace('operation_id="whoami"', 'operation_id="whoami_v2"')
                    .replace(
                        "IdentityResponse(user=get_verified_identity().user_id)", 'IdentityResponse(user="revision-two")'
                    )
                )
                old_chunk.unlink()
                (source / "dist/index.html").write_text("<h1>Revision two</h1>")
                released = second_worker.post(
                    f"/api/marina/applets/{selected.id}", params={"base_version": 1}, content=package_applet(source)
                )
                assert released.status_code == 201, released.text
                after = await mcp.call_tool("find_tool", {"query": "verified Marina caller"})
                called = await mcp.call_tool("call_tool", {"name": "tasktrove_whoami_v2", "arguments": {}})
                return before.data, after.data, called.data

        with identity_scope(ANONYMOUS_ADMIN):
            before, after, called = asyncio.run(exercise_release())
        assert [tool["name"] for tool in before] == ["tasktrove_whoami"]
        assert [tool["name"] for tool in after] == ["tasktrove_whoami_v2"]
        assert called == {"user": "revision-two"}
        assert first_worker.get("/tasktrove/api/whoami").json() == {"user": "revision-two"}
        assert first_worker.get("/tasktrove/static/old.123.js").text == "old_chunk()"
        page = first_worker.get("/tasktrove/")
        assert page.text == "<h1>Revision two</h1>"
        assert page.headers["cache-control"] == "private, no-cache"
        # Files on disk and an unrelated application release cannot select this app's revision.
        (source / "app.py").write_text('raise RuntimeError("unreleased source")')
        other = write_app(tmp_path / "other", "other")
        store.publish(read_applet_package(package_applet(other)), "anonymous", operators=frozenset({"anonymous"}))
        with TestClient(create_app(config), client=("127.0.0.1", 40000)) as restarted:
            assert restarted.get("/tasktrove/api/whoami").json() == {"user": "revision-two"}
            assert restarted.get("/tasktrove/").text == "<h1>Revision two</h1>"
        assert store.current_version(selected.id) == 2
    store.engine.dispose()


def test_named_registration_is_explicit_unique_and_required_for_cutover(tmp_path: Path, source_database: str) -> None:
    source = write_app(tmp_path / "apps", "tasktrove")
    config = config_for(tmp_path, source_database)
    store = AppletStore(UrlDatabase(source_database))
    selected = store.named_applet("tasktrove")
    runtime = RuntimeConfig(required_apps={"tasktrove": UUID(int=101)})
    gated = replace(config, runtime=runtime, require_registered_apps=True)
    with pytest.raises(RuntimeError, match="Release named applications"):
        create_app(gated)
    other = write_app(tmp_path / "other", "other")
    with TestClient(create_app(replace(config, runtime=runtime)), client=("127.0.0.1", 40000)) as client:
        attempted = client.post(
            f"/api/marina/applets/{UUID(int=101)}", params={"base_version": 0}, content=package_applet(other)
        )
        assert attempted.status_code == 400
    package = read_applet_package(package_applet(source))
    with pytest.raises(AppletForbidden):
        store.publish(package, "other", UUID(int=101), 0)
    with pytest.raises(AppletConflict):
        store.publish(package, "other", UUID(int=101), 0, frozenset({"other"}))
    assert store.named_applet("tasktrove").id == selected.id
    ready = replace(gated, runtime=RuntimeConfig(required_apps={"tasktrove": selected.id}))
    with TestClient(create_app(ready), client=("127.0.0.1", 40000)) as client:
        assert client.get("/tasktrove/").status_code == 200
        response = client.put(f"/api/marina/applets/{selected.id}/mode", json={"mode": "public", "base_version": 1})
        assert response.status_code == 400
    store.engine.dispose()


@pytest.mark.parametrize("capability", ["jobs", "data_url"])
def test_release_rejects_capabilities_outside_app_permissions(
    tmp_path: Path, source_database: str, capability: str
) -> None:
    source = write_app(tmp_path / "apps", "tasktrove")
    config = config_for(tmp_path, source_database)
    store = AppletStore(UrlDatabase(source_database))
    selected = store.named_applet("tasktrove")
    runtime = RuntimeConfig(
        runners=(JobRunner("hourly", "0 * * * *", 60, 1, 1, ("TOKEN",)),),
        job_permissions={UUID(int=999): JobPermission("hourly", ("TOKEN",))},
        data_urls={"tasktrove": ("s3://allowed/tasks/",)},
    )
    declaration = 'data_url = "s3://elsewhere/private/"\n'
    if capability == "jobs":
        (source / "work.py").write_text("def main():\n    pass\n")
        declaration = '[[jobs]]\nname = "work"\nmodule = "work"\nrunner = "hourly"\ntimeout = 10\nsecrets = ["TOKEN"]\n'
    manifest = source / "applet.toml"
    manifest.write_text(manifest.read_text() + declaration)
    with TestClient(create_app(replace(config, runtime=runtime)), client=("127.0.0.1", 40000)) as client:
        response = client.post(
            f"/api/marina/applets/{selected.id}", params={"base_version": 1}, content=package_applet(source)
        )
        assert response.status_code == 400, response.text
        assert store.current_version(selected.id) == 1
    store.engine.dispose()


def test_backend_factory_retries_after_transient_failure(tmp_path: Path, source_database: str) -> None:
    source = write_api_app(tmp_path / "apps", "tasktrove")
    marker = tmp_path / "database-ready"
    (source / "app.py").write_text(
        "from pathlib import Path\n"
        + (source / "app.py")
        .read_text()
        .replace(
            "    api = FastAPI()",
            f"    if not Path({str(marker)!r}).exists():\n"
            '        raise OSError("temporarily unavailable")\n    api = FastAPI()',
        )
    )
    config = config_for(tmp_path, source_database)
    with TestClient(create_app(config), client=("127.0.0.1", 40000)) as client:
        assert client.get("/tasktrove/api/whoami").status_code == 503
        marker.touch()
        response = client.get("/tasktrove/api/whoami")
        assert response.status_code == 200
        assert response.json() == {"user": "anonymous"}


def test_cf_access_auth_grants_admin_to_allowed_humans_and_user_role_to_service_tokens(
    tmp_path: Path, source_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    fake_jwks = SimpleNamespace(get_signing_key_from_jwt=lambda _token: SimpleNamespace(key=public_key))
    team_domain = "openathena.cloudflareaccess.com"
    audience = "marina-aud-123"

    real_build_policy = build_policy
    monkeypatch.setattr(
        "marina.server.build_policy",
        lambda cf_access=None: real_build_policy(cf_access, cf_jwks_client=fake_jwks),
    )

    write_app(tmp_path / "apps", "tasktrove")
    config = replace(
        config_for(tmp_path, source_database),
        cf_access=CfAccessConfig(
            team_domain=team_domain,
            audience=audience,
            allowed_domains=frozenset({"openathena.ai"}),
            service_tokens=parse_cf_access_service_tokens("svc-abc.access=marina-loom"),
        ),
    )

    def sign(claims: dict[str, object]) -> str:
        now = int(time.time())
        payload = {"iss": f"https://{team_domain}", "aud": [audience], "iat": now, "exp": now + 300, **claims}
        return jwt.encode(payload, private_key, algorithm="RS256")

    # Non-loopback peer forces edge-assertion verification.
    with TestClient(create_app(config), client=("198.51.100.10", 44321)) as client:
        assert client.get("/api/marina/me").status_code == 401

        allowed_user = client.get(
            "/api/marina/me",
            headers={CF_ACCESS_JWT_ASSERTION_HEADER: sign({"email": "Alice@OpenAthena.ai"})},
        )
        assert allowed_user.status_code == 200
        assert allowed_user.json() == {"user": "alice@openathena.ai", "role": ADMIN_ROLE}

        disallowed_user = client.get(
            "/api/marina/me",
            headers={CF_ACCESS_JWT_ASSERTION_HEADER: sign({"email": "outsider@example.com"})},
        )
        assert disallowed_user.status_code == 401

        service_token = client.get(
            "/api/marina/me",
            headers={CF_ACCESS_JWT_ASSERTION_HEADER: sign({"common_name": "svc-abc.access"})},
        )
        assert service_token.status_code == 200
        assert service_token.json() == {"user": "marina-loom", "role": USER_ROLE}

        unknown_token = client.get(
            "/api/marina/me",
            headers={CF_ACCESS_JWT_ASSERTION_HEADER: sign({"common_name": "other.access"})},
        )
        assert unknown_token.status_code == 401


def test_config_from_env_parses_cf_access_and_require_registered_apps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        CF_ACCESS_TEAM_DOMAIN_ENV,
        CF_ACCESS_AUDIENCE_ENV,
        CF_ACCESS_ALLOWED_DOMAINS_ENV,
        CF_ACCESS_SERVICE_TOKENS_ENV,
        REQUIRE_REGISTERED_APPS_ENV,
        MARINA_SURFACE_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(DATA_ROOT_ENV, "s3://marin-us-east-02a/marin/marina-data")
    monkeypatch.setenv(CF_ACCESS_TEAM_DOMAIN_ENV, "openathena.cloudflareaccess.com")
    monkeypatch.setenv(CF_ACCESS_AUDIENCE_ENV, "aud-tag")
    monkeypatch.setenv(CF_ACCESS_ALLOWED_DOMAINS_ENV, "openathena.ai")
    monkeypatch.setenv(
        CF_ACCESS_SERVICE_TOKENS_ENV,
        json.dumps({"loom.access": {"user_id": "loom-bot"}}),
    )
    monkeypatch.setenv(REQUIRE_REGISTERED_APPS_ENV, "true")

    config = MarinaConfig.from_env()
    assert config.has_edge_auth is True
    assert config.require_registered_apps is True
    assert config.cf_access is not None
    assert config.cf_access.allowed_domains == frozenset({"openathena.ai"})
    assert config.cf_access.service_tokens == {"loom.access": CfAccessServiceToken(user_id="loom-bot", role=USER_ROLE)}

    assert parse_cf_access_service_tokens("a.access=bot-a, b.access=bot-b") == {
        "a.access": CfAccessServiceToken(user_id="bot-a", role=USER_ROLE),
        "b.access": CfAccessServiceToken(user_id="bot-b", role=USER_ROLE),
    }

    monkeypatch.delenv(CF_ACCESS_AUDIENCE_ENV)
    with pytest.raises(ValueError, match=CF_ACCESS_AUDIENCE_ENV):
        MarinaConfig.from_env()
