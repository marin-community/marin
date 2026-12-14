# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for `iris secret` OpenBao CLI subcommands."""

import json
import subprocess
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from iris.cli.secret import secret
from iris.cluster.config import AuthConfig, IrisClusterConfig


class _FakeOpenBaoServer:
    """In-memory HTTP fake supporting OpenBao token lookup and KV v2 operations."""

    def __init__(self) -> None:
        self.kv_data: dict[str, dict[str, str]] = {}
        self.tokens: dict[str, dict[str, Any]] = {}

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

            def _authorized(self, meta: dict[str, Any], subpath: str) -> bool:
                if meta.get("admin"):
                    return True
                if subpath.startswith("tasks/users/"):
                    parts = subpath.split("/", 3)
                    return len(parts) >= 3 and parts[2] == meta["user"]
                if subpath.startswith("tasks/teams/"):
                    parts = subpath.split("/", 3)
                    return len(parts) >= 3 and parts[2] in meta.get("groups", set())
                return False

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = urllib.parse.unquote(parsed.path)
                query = urllib.parse.parse_qs(parsed.query)
                token = self.headers.get("X-Vault-Token", "")
                meta = server_ref.tokens.get(token)
                if meta is None:
                    self._send_json(403, {"errors": ["permission denied"]})
                    return

                if path == "/v1/auth/token/lookup-self":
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
                    prefix = path[len("/v1/secret/metadata/") :].strip("/")
                    if not self._authorized(meta, prefix):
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
                    subpath = path[len("/v1/secret/data/") :]
                    if not self._authorized(meta, subpath):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    stored = server_ref.kv_data.get(subpath)
                    if stored is None:
                        self._send_json(404, {"errors": []})
                        return
                    self._send_json(200, {"data": {"data": stored}})
                    return

                self._send_json(404, {"errors": ["not found"]})

            def do_POST(self) -> None:
                path = urllib.parse.unquote(self.path)
                token = self.headers.get("X-Vault-Token", "")
                meta = server_ref.tokens.get(token)
                if meta is None:
                    self._send_json(403, {"errors": ["permission denied"]})
                    return

                if path.startswith("/v1/secret/data/"):
                    subpath = path[len("/v1/secret/data/") :]
                    if not self._authorized(meta, subpath):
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

            def do_DELETE(self) -> None:
                path = urllib.parse.unquote(self.path)
                token = self.headers.get("X-Vault-Token", "")
                meta = server_ref.tokens.get(token)
                if meta is None:
                    self._send_json(403, {"errors": ["permission denied"]})
                    return

                if path.startswith("/v1/secret/metadata/"):
                    subpath = path[len("/v1/secret/metadata/") :]
                    if not self._authorized(meta, subpath):
                        self._send_json(403, {"errors": ["permission denied"]})
                        return
                    server_ref.kv_data.pop(subpath, None)
                    self._send_json(204, None)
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


def _invoke_secret(
    args: list[str],
    *,
    config: IrisClusterConfig | None = None,
    cluster_name: str | None = "marin",
    input_text: str | None = None,
):
    return CliRunner().invoke(
        secret,
        args,
        input=input_text,
        obj={"config": config, "cluster_name": cluster_name},
    )


def test_secret_put_merge_list_delete_round_trip(
    fake_openbao: _FakeOpenBaoServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BAO_ADDR", raising=False)
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    token = "hvs.alice-oidc-token"
    fake_openbao.tokens[token] = {"user": "alice@openathena.ai", "groups": {"research"}}
    (tmp_path / ".vault-token").write_text(token + "\n", encoding="utf-8")

    config = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr=fake_openbao.url))
    hf_file = tmp_path / "hf-token"
    hf_file.write_text("hf_secret_from_file\n", encoding="utf-8")
    extra_file = tmp_path / "extra-key"
    extra_file.write_text("extra_secret_val\n", encoding="utf-8")

    put_res = _invoke_secret(["put", "hf", "HF_TOKEN", f"file:{hf_file}"], config=config)
    assert put_res.exit_code == 0, put_res.output
    assert "--secret-ref secret/tasks/users/me/hf" in put_res.output
    assert "hf_secret_from_file" not in put_res.output
    assert fake_openbao.kv_data["tasks/users/alice@openathena.ai/hf"] == {"HF_TOKEN": "hf_secret_from_file"}

    merge_res = _invoke_secret(["put", "hf", "--merge", "--from-file", f"EXTRA_KEY={extra_file}"], config=config)
    assert merge_res.exit_code == 0, merge_res.output
    assert "extra_secret_val" not in merge_res.output
    assert fake_openbao.kv_data["tasks/users/alice@openathena.ai/hf"] == {
        "HF_TOKEN": "hf_secret_from_file",
        "EXTRA_KEY": "extra_secret_val",
    }

    stdin_res = _invoke_secret(
        ["put", "env/wandb", "--stdin", "WANDB_API_KEY"],
        config=config,
        input_text="wandb_stdin_secret\n",
    )
    assert stdin_res.exit_code == 0, stdin_res.output
    assert "wandb_stdin_secret" not in stdin_res.output
    assert fake_openbao.kv_data["tasks/users/alice@openathena.ai/env/wandb"] == {"WANDB_API_KEY": "wandb_stdin_secret"}

    prompt_res = _invoke_secret(["put", "prompted", "SERVICE_KEY"], config=config, input_text="prompt_secret_val\n")
    assert prompt_res.exit_code == 0, prompt_res.output
    assert "prompt_secret_val" not in prompt_res.output
    assert fake_openbao.kv_data["tasks/users/alice@openathena.ai/prompted"] == {"SERVICE_KEY": "prompt_secret_val"}

    list_res = _invoke_secret(["list", "--keys"], config=config)
    assert list_res.exit_code == 0, list_res.output
    assert "secret/tasks/users/me/hf" in list_res.output
    assert "EXTRA_KEY, HF_TOKEN" in list_res.output
    assert "secret/tasks/users/me/env/wandb" in list_res.output
    assert "WANDB_API_KEY" in list_res.output
    for secret_val in ("hf_secret_from_file", "extra_secret_val", "wandb_stdin_secret", "prompt_secret_val"):
        assert secret_val not in list_res.output

    del_res = _invoke_secret(["delete", "hf"], config=config)
    assert del_res.exit_code == 0, del_res.output
    assert "tasks/users/alice@openathena.ai/hf" not in fake_openbao.kv_data

    after_del = _invoke_secret(["list"], config=config)
    assert after_del.exit_code == 0, after_del.output
    assert "secret/tasks/users/me/hf" not in after_del.output
    assert "secret/tasks/users/me/env/wandb" in after_del.output


def test_secret_put_team_and_explicit_user_and_env_ref(
    fake_openbao: _FakeOpenBaoServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BAO_TOKEN", "hvs.operator")
    monkeypatch.setenv("MY_TEAM_KEY", "team-secret-value")
    fake_openbao.tokens["hvs.operator"] = {"user": "alice@openathena.ai", "groups": {"research"}, "admin": True}

    team_res = _invoke_secret(
        ["--openbao-addr", fake_openbao.url, "put", "wandb", "--team", "research", "WANDB_API_KEY", "env:MY_TEAM_KEY"],
        config=None,
    )
    assert team_res.exit_code == 0, team_res.output
    assert "--secret-ref secret/tasks/teams/research/wandb" in team_res.output
    assert "team-secret-value" not in team_res.output
    assert fake_openbao.kv_data["tasks/teams/research/wandb"] == {"WANDB_API_KEY": "team-secret-value"}

    user_res = _invoke_secret(
        [
            "--openbao-addr",
            fake_openbao.url,
            "put",
            "hf",
            "--user",
            "bob@openathena.ai",
            "--stdin",
            "HF_TOKEN",
        ],
        config=None,
        input_text="bob_hf_val\n",
    )
    assert user_res.exit_code == 0, user_res.output
    assert "--secret-ref secret/tasks/users/bob@openathena.ai/hf" in user_res.output
    assert fake_openbao.kv_data["tasks/users/bob@openathena.ai/hf"] == {"HF_TOKEN": "bob_hf_val"}

    both_res = _invoke_secret(
        ["--openbao-addr", fake_openbao.url, "list", "--team", "research", "--user", "bob@openathena.ai"],
        config=None,
    )
    assert both_res.exit_code != 0
    assert "Cannot combine --team and --user" in both_res.output


def test_secret_auth_and_address_errors_are_actionable(
    fake_openbao: _FakeOpenBaoServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BAO_ADDR", raising=False)
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    no_addr = _invoke_secret(["list"], config=None, cluster_name=None)
    assert no_addr.exit_code != 0
    assert "No OpenBao address configured" in no_addr.output

    config = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr=fake_openbao.url))
    no_token = _invoke_secret(["list"], config=config, cluster_name="marin")
    assert no_token.exit_code != 0
    assert "iris --cluster=marin secret login" in no_token.output

    monkeypatch.setenv("BAO_TOKEN", "hvs.expired-token")
    expired = _invoke_secret(["list"], config=config, cluster_name="marin")
    assert expired.exit_code != 0
    assert "iris --cluster=marin secret login" in expired.output


def test_secret_login_runs_bao_with_cluster_addr_and_reports_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BAO_ADDR", raising=False)
    config = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr="https://openbao.oa.dev"))

    captured: dict[str, Any] = {}

    def fake_run(argv, *, env, check):
        captured["argv"] = argv
        captured["bao_addr"] = env.get("BAO_ADDR")
        captured["check"] = check
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr("iris.cli.secret.shutil.which", lambda name: "/usr/local/bin/bao" if name == "bao" else None)
    monkeypatch.setattr("iris.cli.secret.subprocess.run", fake_run)

    res = _invoke_secret(["login"], config=config)
    assert res.exit_code == 0, res.output
    assert captured["argv"] == ["/usr/local/bin/bao", "login", "-method=oidc", "-role=human-s3"]
    assert captured["bao_addr"] == "https://openbao.oa.dev"

    monkeypatch.setattr("iris.cli.secret.shutil.which", lambda name: None)
    missing = _invoke_secret(["login"], config=config)
    assert missing.exit_code != 0
    assert "brew install openbao" in missing.output
