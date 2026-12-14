# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for OpenBao workload-identity secret helpers."""

import json
import stat
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from rigging.openbao import (
    OpenBaoError,
    infer_openbao_token_user,
    kv_v2_delete_metadata,
    kv_v2_list,
    kv_v2_read,
    kv_v2_write,
    lookup_self_token,
)
from rigging.openbao_secrets import (
    IRIS_TASK_OPENBAO_ROLE,
    MAX_RESPONSE_BYTES,
    OpenBaoSecretError,
    expand_user_secret_ref,
    fetch_and_materialize_with_jwt,
    fetch_openbao_secrets,
    jwt_login_openbao,
    materialize_secrets_to_dir,
    read_secret_dir,
    revoke_self_token,
    secret_groups_for_refs,
    user_owner_for_secret_ref,
    validate_openbao_addr,
    validate_openbao_user_segment,
    validate_secret_ref,
)
from rigging.secrets import (
    OPENBAO_MANAGED_SECRET_NAMES_FILENAME,
    forwarded_secrets,
    list_secret_names,
    openbao_managed_secret_names,
)
from rigging.timing import ExponentialBackoff


class _FakeOpenBaoServer:
    """In-memory HTTP fake implementing OpenBao JWT login, KV v2 reads, and revoke-self."""

    def __init__(self) -> None:
        self.kv_data: dict[str, dict[str, str]] = {}
        self.active_task_tokens: dict[str, dict[str, Any]] = {}
        self.revoked_tokens: list[str] = []
        self.login_requests: list[tuple[str, dict[str, Any]]] = []
        self.transient_503_remaining: int = 0
        self.redirect_next: bool = False
        self.oversized_next: bool = False
        self.revoke_fails: bool = False
        self._token_counter = 0

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                del fmt, args

            def _send_json(self, status: int, body: dict[str, Any] | None = None) -> None:
                raw = b"" if body is None else json.dumps(body).encode("utf-8")
                self.send_response(status)
                if raw:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_POST(self) -> None:
                if server_ref.redirect_next:
                    server_ref.redirect_next = False
                    self.send_response(302)
                    self.send_header("Location", "https://evil.example.com/steal")
                    self.end_headers()
                    return
                if server_ref.transient_503_remaining > 0:
                    server_ref.transient_503_remaining -= 1
                    self._send_json(503, {"errors": ["OpenBao is sealed"]})
                    return

                path = urllib.parse.unquote(self.path)
                if path.startswith("/v1/auth/") and path.endswith("/login"):
                    auth_path = path[len("/v1/auth/") : -len("/login")]
                    body = self._read_json()
                    server_ref.login_requests.append((auth_path, body))
                    jwt_val = body.get("jwt", "")
                    role = body.get("role", "")
                    if role != IRIS_TASK_OPENBAO_ROLE:
                        self._send_json(400, {"errors": [f"role {role!r} could not be found"]})
                        return
                    if not isinstance(jwt_val, str) or not jwt_val.startswith("valid-jwt:"):
                        self._send_json(403, {"errors": ["invalid jwt signature"]})
                        return
                    # Encoding format in tests: "valid-jwt:<user>:<comma-groups>"
                    _, user, raw_groups = jwt_val.split(":", 2)
                    groups = {g for g in raw_groups.split(",") if g}
                    server_ref._token_counter += 1
                    client_token = f"hvs.task-{server_ref._token_counter:04d}"
                    server_ref.active_task_tokens[client_token] = {"user": user, "role": role, "groups": groups}
                    self._send_json(200, {"auth": {"client_token": client_token, "lease_duration": 300}})
                    return

                if path == "/v1/auth/token/revoke-self":
                    token = self.headers.get("X-Vault-Token", "")
                    if server_ref.revoke_fails:
                        self._send_json(500, {"errors": ["revoke unavailable"]})
                        return
                    server_ref.active_task_tokens.pop(token, None)
                    server_ref.revoked_tokens.append(token)
                    self._send_json(204, None)
                    return

                if path.startswith("/v1/secret/data/"):
                    token = self.headers.get("X-Vault-Token", "")
                    meta = server_ref.active_task_tokens.get(token)
                    if meta is None:
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    subpath = path[len("/v1/secret/data/") :]
                    if not self._authorized_for_subpath(meta, subpath):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    body = self._read_json()
                    data = body.get("data")
                    if not isinstance(data, dict):
                        self._send_json(400, {"errors": ["missing data map"]})
                        return
                    server_ref.kv_data[subpath] = {str(k): str(v) for k, v in data.items()}
                    self._send_json(200, {"data": {"version": 1}})
                    return

                self._send_json(404, {"errors": ["not found"]})

            def _authorized_for_subpath(self, meta: dict[str, Any], subpath: str) -> bool:
                if subpath.startswith("tasks/users/"):
                    parts = subpath.split("/", 3)
                    return len(parts) >= 3 and parts[2] == meta["user"]
                if subpath.startswith("tasks/teams/"):
                    parts = subpath.split("/", 3)
                    return len(parts) >= 3 and parts[2] in meta["groups"]
                return False

            def do_DELETE(self) -> None:
                path = urllib.parse.unquote(self.path)
                if path.startswith("/v1/secret/metadata/"):
                    token = self.headers.get("X-Vault-Token", "")
                    meta = server_ref.active_task_tokens.get(token)
                    if meta is None:
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    subpath = path[len("/v1/secret/metadata/") :]
                    if not self._authorized_for_subpath(meta, subpath):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    server_ref.kv_data.pop(subpath, None)
                    self._send_json(204, None)
                    return
                self._send_json(404, {"errors": ["not found"]})

            def do_GET(self) -> None:
                if server_ref.redirect_next:
                    server_ref.redirect_next = False
                    self.send_response(307)
                    self.send_header("Location", "https://evil.example.com/steal")
                    self.end_headers()
                    return
                if server_ref.oversized_next:
                    server_ref.oversized_next = False
                    payload = b"{" + b"a" * (MAX_RESPONSE_BYTES + 128) + b"}"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if server_ref.transient_503_remaining > 0:
                    server_ref.transient_503_remaining -= 1
                    self._send_json(503, {"errors": ["transient leader failover"]})
                    return

                parsed = urllib.parse.urlsplit(self.path)
                path = urllib.parse.unquote(parsed.path)
                query = urllib.parse.parse_qs(parsed.query)

                if path == "/v1/auth/token/lookup-self":
                    token = self.headers.get("X-Vault-Token", "")
                    meta = server_ref.active_task_tokens.get(token)
                    if meta is None:
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    self._send_json(
                        200,
                        {
                            "data": {
                                "display_name": meta.get("display_name", f"oidc-{meta['user']}"),
                                "path": meta.get("path", "auth/oidc/oidc/callback"),
                                "meta": meta.get("token_meta", {"role": "human-s3"}),
                            }
                        },
                    )
                    return

                if path.startswith("/v1/secret/metadata/") and query.get("list") == ["true"]:
                    token = self.headers.get("X-Vault-Token", "")
                    meta = server_ref.active_task_tokens.get(token)
                    if meta is None:
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    prefix = path[len("/v1/secret/metadata/") :].strip("/")
                    if not self._authorized_for_subpath(meta, prefix):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    prefix_slash = f"{prefix}/"
                    children: set[str] = set()
                    for stored_path in server_ref.kv_data:
                        if not stored_path.startswith(prefix_slash):
                            continue
                        rest = stored_path[len(prefix_slash) :]
                        if "/" in rest:
                            children.add(rest.split("/", 1)[0] + "/")
                        elif rest:
                            children.add(rest)
                    if not children:
                        self._send_json(404, {"errors": []})
                        return
                    self._send_json(200, {"data": {"keys": sorted(children)}})
                    return

                if path.startswith("/v1/secret/data/"):
                    token = self.headers.get("X-Vault-Token", "")
                    meta = server_ref.active_task_tokens.get(token)
                    if meta is None:
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    subpath = path[len("/v1/secret/data/") :]
                    if not self._authorized_for_subpath(meta, subpath):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    stored = server_ref.kv_data.get(subpath)
                    if stored is None:
                        self._send_json(404, {"errors": []})
                        return
                    self._send_json(200, {"data": {"data": stored}})
                    return

                self._send_json(404, {"errors": ["not found"]})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def fake_openbao() -> Iterator[_FakeOpenBaoServer]:
    server = _FakeOpenBaoServer()
    try:
        yield server
    finally:
        server.close()


@pytest.mark.parametrize(
    ("ref", "expected_owner"),
    [
        ("secret/tasks/users/alice@openathena.ai/hf", "alice@openathena.ai"),
        ("secret/tasks/users/alice+dev@openathena.ai/env/keys", "alice+dev@openathena.ai"),
        ("secret/tasks/teams/research/wandb", None),
        ("secret/tasks/teams/research/eval/keys", None),
    ],
)
def test_validate_secret_ref_accepts_scoped_task_paths(ref: str, expected_owner: str | None) -> None:
    assert validate_secret_ref(ref) == ref
    assert user_owner_for_secret_ref(ref) == expected_owner


@pytest.mark.parametrize(
    "bad_ref",
    [
        "",
        "/secret/tasks/users/alice@openathena.ai/hf",
        "secret/tasks/users/alice@openathena.ai/hf/",
        "secret/tasks/users/alice@openathena.ai/../bob@openathena.ai/hf",
        "secret/tasks/users/../teams/research/wandb",
        "secret/tasks/users/+/hf",
        "secret/tasks/users/*/hf",
        "secret/tasks/users/alice@openathena.ai",
        "secret/tasks/teams/research",
        "secret/iris/hub/signing-key",
        "secret/marin/pulumi",
        "cubbyhole/job",
        "teams/research/wandb",
        "secret/tasks/users/alice@openathena.ai/hf?version=1",
        "secret/tasks/users/alice@openathena.ai/hf#frag",
        "secret/tasks/users/alice@openathena.ai/hf\nnewline",
    ],
)
def test_validate_secret_ref_rejects_unscoped_or_traversal_paths(bad_ref: str) -> None:
    with pytest.raises(ValueError):
        validate_secret_ref(bad_ref)


@pytest.mark.parametrize(
    "bad_user",
    ["", ".", "..", "+", "*", "alice/bob", "alice*bob", "alice bob", "alice\nbob"],
)
def test_validate_openbao_user_segment_rejects_acl_injection_and_wildcards(bad_user: str) -> None:
    with pytest.raises(ValueError):
        validate_openbao_user_segment(bad_user)


def test_expand_user_secret_ref_replaces_me_shorthand_and_leaves_explicit_refs() -> None:
    assert (
        expand_user_secret_ref("secret/tasks/users/me/env/hf", "alice@openathena.ai")
        == "secret/tasks/users/alice@openathena.ai/env/hf"
    )
    assert (
        expand_user_secret_ref("secret/tasks/teams/research/wandb", "alice@openathena.ai")
        == "secret/tasks/teams/research/wandb"
    )
    with pytest.raises(ValueError):
        expand_user_secret_ref("secret/tasks/users/me/hf", "me")


def test_secret_groups_for_refs_extracts_and_rejects_malformed_groups() -> None:
    assert secret_groups_for_refs(["secret/tasks/users/alice@openathena.ai/hf"]) == ()
    assert secret_groups_for_refs(
        ["secret/tasks/users/alice@openathena.ai/hf", "secret/tasks/teams/research/wandb"]
    ) == ("research",)
    assert secret_groups_for_refs(["secret/tasks/teams/infra-admin/keys"]) == ("infra-admin",)

    with pytest.raises(ValueError, match="invalid secret group"):
        secret_groups_for_refs(["secret/tasks/teams/Bad_Group/keys"])


def test_validate_openbao_addr_enforces_https_and_rejects_injection() -> None:
    assert validate_openbao_addr("https://openbao.oa.dev/") == "https://openbao.oa.dev"
    assert validate_openbao_addr("http://127.0.0.1:8200") == "http://127.0.0.1:8200"

    for bad in (
        "http://openbao.oa.dev",
        "https://user:pass@openbao.oa.dev",
        "https://openbao.oa.dev/v1/secret",
        "https://openbao.oa.dev?foo=bar",
        "https://openbao.oa.dev#frag",
        "https://openbao.oa.dev\r\nX-Injected: 1",
    ):
        with pytest.raises(ValueError):
            validate_openbao_addr(bad)


def test_jwt_login_fetch_merge_and_revoke_round_trip(fake_openbao: _FakeOpenBaoServer, tmp_path: Path) -> None:
    fake_openbao.kv_data["tasks/teams/research/defaults"] = {
        "WANDB_API_KEY": "team-wandb-key",
        "HF_TOKEN": "team-hf-default",
    }
    user_ref = "secret/tasks/users/alice@openathena.ai/hf"
    fake_openbao.kv_data["tasks/users/alice@openathena.ai/hf"] = {"HF_TOKEN": "alice-hf-override"}

    task_token = jwt_login_openbao(
        fake_openbao.url,
        auth_path="iris-jwt-cw-rno2a",
        jwt_token="valid-jwt:alice@openathena.ai:research",
    )
    fetched = fetch_openbao_secrets(
        fake_openbao.url,
        task_token,
        ["secret/tasks/teams/research/defaults", user_ref],
    )
    assert fetched == {"WANDB_API_KEY": "team-wandb-key", "HF_TOKEN": "alice-hf-override"}

    out_dir = tmp_path / "secrets"
    env = materialize_secrets_to_dir(
        fetched,
        output_dir=out_dir,
        base_secrets={"STORAGE_KEY": "broker-val", "HF_TOKEN": "stale-base"},
        file_mode=0o400,
    )
    assert (out_dir / "HF_TOKEN").read_text(encoding="utf-8") == "alice-hf-override"
    assert (out_dir / "WANDB_API_KEY").read_text(encoding="utf-8") == "team-wandb-key"
    assert (out_dir / "STORAGE_KEY").read_text(encoding="utf-8") == "broker-val"
    assert stat.S_IMODE((out_dir / "HF_TOKEN").stat().st_mode) == 0o400
    assert env["HF_TOKEN_PATH"] == str(out_dir / "HF_TOKEN")
    assert (out_dir / OPENBAO_MANAGED_SECRET_NAMES_FILENAME).read_text(encoding="utf-8") == "HF_TOKEN\nWANDB_API_KEY\n"
    assert stat.S_IMODE((out_dir / OPENBAO_MANAGED_SECRET_NAMES_FILENAME).stat().st_mode) == 0o400
    assert OPENBAO_MANAGED_SECRET_NAMES_FILENAME not in list_secret_names(directory=out_dir)
    assert openbao_managed_secret_names(directory=out_dir) == frozenset({"HF_TOKEN", "WANDB_API_KEY"})

    revoke_self_token(fake_openbao.url, task_token)
    assert task_token in fake_openbao.revoked_tokens
    with pytest.raises(OpenBaoSecretError, match="HTTP 403"):
        fetch_openbao_secrets(fake_openbao.url, task_token, [user_ref])


def test_http_client_refuses_redirects_retries_503_and_caps_response_size(
    fake_openbao: _FakeOpenBaoServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rigging.openbao.DEFAULT_RETRY_BACKOFF",
        ExponentialBackoff(initial=0.001, maximum=0.001, factor=1.0, jitter=0.0),
    )

    fake_openbao.transient_503_remaining = 2
    token = jwt_login_openbao(
        fake_openbao.url,
        auth_path="iris-jwt-cw-rno2a",
        jwt_token="valid-jwt:alice@openathena.ai:",
    )
    assert token.startswith("hvs.task-")

    fake_openbao.redirect_next = True
    with pytest.raises(OpenBaoSecretError, match="redirect"):
        fetch_openbao_secrets(fake_openbao.url, token, ["secret/tasks/users/alice@openathena.ai/env/1"])

    fake_openbao.oversized_next = True
    with pytest.raises(OpenBaoSecretError, match="maximum size"):
        fetch_openbao_secrets(fake_openbao.url, token, ["secret/tasks/users/alice@openathena.ai/env/1"])


def test_fetch_and_materialize_with_jwt_merges_and_revokes_even_on_fetch_failure(
    fake_openbao: _FakeOpenBaoServer, tmp_path: Path
) -> None:
    fake_openbao.kv_data["tasks/users/alice@openathena.ai/hf"] = {"HF_TOKEN": "hf_secret_value"}
    merge_dir = tmp_path / "merge"
    merge_dir.mkdir()
    (merge_dir / "EXISTING").write_text("from-merge", encoding="utf-8")
    out_dir = tmp_path / "out"

    fetch_and_materialize_with_jwt(
        fake_openbao.url,
        auth_path="iris-jwt-cw-rno2a",
        jwt_token="valid-jwt:alice@openathena.ai:",
        secret_refs=["secret/tasks/users/alice@openathena.ai/hf"],
        output_dir=out_dir,
        base_secrets=read_secret_dir(merge_dir),
        file_mode=0o440,
    )
    assert (out_dir / "HF_TOKEN").read_text(encoding="utf-8") == "hf_secret_value"
    assert (out_dir / "EXISTING").read_text(encoding="utf-8") == "from-merge"
    assert stat.S_IMODE((out_dir / "HF_TOKEN").stat().st_mode) == 0o440
    assert len(fake_openbao.revoked_tokens) == 1
    assert not fake_openbao.active_task_tokens

    # Even when fetching a missing secret fails, the ephemeral 5m token is revoked in finally.
    with pytest.raises(OpenBaoSecretError, match="HTTP 404"):
        fetch_and_materialize_with_jwt(
            fake_openbao.url,
            auth_path="iris-jwt-cw-rno2a",
            jwt_token="valid-jwt:alice@openathena.ai:",
            secret_refs=["secret/tasks/users/alice@openathena.ai/does-not-exist"],
            output_dir=out_dir,
        )
    assert len(fake_openbao.revoked_tokens) == 2
    assert not fake_openbao.active_task_tokens


def test_forwarded_secrets_excludes_openbao_managed_names_while_preserving_base_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "secrets"
    materialize_secrets_to_dir(
        {"HF_TOKEN": "hf_from_openbao", "WANDB_API_KEY": "wandb_from_openbao"},
        output_dir=out_dir,
        base_secrets={"CW_KEY_ID": "broker-id", "CW_KEY_SECRET": "broker-secret"},
        file_mode=0o440,
    )
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(out_dir))
    monkeypatch.setenv("HF_TOKEN", "stale_env_hf")
    monkeypatch.setenv("WANDB_API_KEY", "stale_env_wandb")

    assert forwarded_secrets() == {"CW_KEY_ID": "broker-id", "CW_KEY_SECRET": "broker-secret"}


def test_kv_v2_write_read_list_delete_round_trip(fake_openbao: _FakeOpenBaoServer) -> None:
    token = "hvs.human-alice"
    fake_openbao.active_task_tokens[token] = {"user": "alice@openathena.ai", "groups": {"research"}}

    assert kv_v2_list(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai") == ()

    kv_v2_write(
        fake_openbao.url,
        token,
        "secret",
        "tasks/users/alice@openathena.ai/hf",
        {"HF_TOKEN": "hf_secret_123"},
    )
    kv_v2_write(
        fake_openbao.url,
        token,
        "secret",
        "tasks/users/alice@openathena.ai/env/wandb",
        {"WANDB_API_KEY": "wandb_secret_456"},
    )

    assert kv_v2_read(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai/hf") == {
        "HF_TOKEN": "hf_secret_123"
    }
    assert kv_v2_list(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai") == ("env/", "hf")
    assert kv_v2_list(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai/env") == ("wandb",)

    kv_v2_delete_metadata(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai/hf")
    assert kv_v2_list(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai") == ("env/",)

    with pytest.raises(OpenBaoError) as exc_info:
        kv_v2_read(fake_openbao.url, token, "secret", "tasks/users/alice@openathena.ai/hf")
    assert exc_info.value.status_code == 404

    with pytest.raises(OpenBaoError) as forbidden:
        kv_v2_write(
            fake_openbao.url,
            token,
            "secret",
            "tasks/users/bob@openathena.ai/hf",
            {"HF_TOKEN": "never-echo-this-secret"},
        )
    assert forbidden.value.status_code == 403
    assert "never-echo-this-secret" not in str(forbidden.value)


def test_lookup_self_token_and_infer_openbao_token_user(fake_openbao: _FakeOpenBaoServer) -> None:
    token = "hvs.human-oidc"
    fake_openbao.active_task_tokens[token] = {
        "user": "alice@openathena.ai",
        "groups": set(),
        "display_name": "oidc-alice@openathena.ai",
        "path": "auth/oidc/oidc/callback",
    }

    info = lookup_self_token(fake_openbao.url, token)
    assert infer_openbao_token_user(info) == "alice@openathena.ai"
    assert infer_openbao_token_user({"display_name": "token", "meta": {"email": "bob@openathena.ai"}}) == (
        "bob@openathena.ai"
    )
    assert infer_openbao_token_user({"display_name": "root", "path": "auth/token/root"}) is None

    with pytest.raises(OpenBaoError) as exc_info:
        lookup_self_token(fake_openbao.url, "hvs.expired")
    assert exc_info.value.status_code == 403
