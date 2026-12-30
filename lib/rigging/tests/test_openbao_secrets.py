# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for OpenBao workload-identity secret helpers."""

import stat
from collections.abc import Iterator
from pathlib import Path

import pytest
from rigging.openbao import (
    OpenBaoAddrMissingError,
    OpenBaoClient,
    OpenBaoError,
    infer_openbao_token_user,
    resolve_openbao_addr,
    validate_openbao_addr,
)
from rigging.openbao_secrets import (
    expand_user_secret_ref,
    fetch_and_materialize_with_jwt,
    fetch_openbao_secrets,
    materialize_secrets_to_dir,
    read_secret_dir,
    secret_groups_for_refs,
    user_owner_for_secret_ref,
    validate_openbao_user_segment,
    validate_secret_ref,
)
from rigging.secrets import (
    OPENBAO_MANAGED_SECRET_NAMES_FILENAME,
    forwarded_secrets,
    list_secret_names,
    openbao_managed_secret_names,
)
from rigging.testing import FakeOpenBaoServer
from rigging.timing import ExponentialBackoff


@pytest.fixture
def fake_openbao() -> Iterator[FakeOpenBaoServer]:
    server = FakeOpenBaoServer()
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


def test_jwt_login_fetch_merge_and_revoke_round_trip(fake_openbao: FakeOpenBaoServer, tmp_path: Path) -> None:
    fake_openbao.kv_data["tasks/teams/research/defaults"] = {
        "WANDB_API_KEY": "team-wandb-key",
        "HF_TOKEN": "team-hf-default",
    }
    user_ref = "secret/tasks/users/alice@openathena.ai/hf"
    fake_openbao.kv_data["tasks/users/alice@openathena.ai/hf"] = {"HF_TOKEN": "alice-hf-override"}

    client = OpenBaoClient.from_jwt(
        fake_openbao.url,
        auth_path="iris-jwt-cw-rno2a",
        jwt_token="valid-jwt:alice@openathena.ai:research",
    )
    fetched = fetch_openbao_secrets(
        client,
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

    client.revoke_self()
    assert client.token in fake_openbao.revoked_tokens
    with pytest.raises(OpenBaoError, match="HTTP 403"):
        fetch_openbao_secrets(client, [user_ref])


def test_http_client_refuses_redirects_retries_503_and_caps_response_size(
    fake_openbao: FakeOpenBaoServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rigging.openbao.DEFAULT_RETRY_BACKOFF",
        ExponentialBackoff(initial=0.001, maximum=0.001, factor=1.0, jitter=0.0),
    )

    fake_openbao.transient_503_remaining = 2
    client = OpenBaoClient.from_jwt(
        fake_openbao.url,
        auth_path="iris-jwt-cw-rno2a",
        jwt_token="valid-jwt:alice@openathena.ai:",
    )
    assert client.token.startswith("hvs.task-")

    fake_openbao.redirect_next = True
    with pytest.raises(OpenBaoError, match="redirect"):
        fetch_openbao_secrets(client, ["secret/tasks/users/alice@openathena.ai/env/1"])

    fake_openbao.oversized_next = True
    with pytest.raises(OpenBaoError, match="maximum size"):
        fetch_openbao_secrets(client, ["secret/tasks/users/alice@openathena.ai/env/1"])


def test_fetch_and_materialize_with_jwt_merges_and_revokes_even_on_fetch_failure(
    fake_openbao: FakeOpenBaoServer, tmp_path: Path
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
    with pytest.raises(OpenBaoError, match="HTTP 404"):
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


def test_forwarded_secrets_skips_empty_env_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path / "empty"))
    monkeypatch.setenv("WANDB_API_KEY", "")
    monkeypatch.setenv("HF_TOKEN", "   ")

    assert forwarded_secrets() == {}


def test_openbao_client_kv_write_read_list_delete_round_trip(fake_openbao: FakeOpenBaoServer) -> None:
    token = "hvs.human-alice"
    fake_openbao.active_task_tokens[token] = {"user": "alice@openathena.ai", "groups": {"research"}}
    client = OpenBaoClient(fake_openbao.url, token)
    assert token not in repr(client)

    prefix = "secret/tasks/users/alice@openathena.ai"
    assert client.kv_list(prefix) == ()

    client.kv_write(f"{prefix}/hf", {"HF_TOKEN": "hf_secret_123"})
    client.kv_write(f"{prefix}/env/wandb", {"WANDB_API_KEY": "wandb_secret_456"})

    assert client.kv_read(f"{prefix}/hf") == {"HF_TOKEN": "hf_secret_123"}
    assert client.kv_list(prefix) == ("env/", "hf")
    assert client.kv_list(prefix, recursive=True) == ("env/wandb", "hf")

    client.kv_delete(f"{prefix}/hf")
    assert client.kv_list(prefix, recursive=True) == ("env/wandb",)

    with pytest.raises(OpenBaoError) as exc_info:
        client.kv_read(f"{prefix}/hf")
    assert exc_info.value.status_code == 404

    with pytest.raises(OpenBaoError) as forbidden:
        client.kv_write("secret/tasks/users/bob@openathena.ai/hf", {"HF_TOKEN": "never-echo-this-secret"})
    assert forbidden.value.status_code == 403
    assert "never-echo-this-secret" not in str(forbidden.value)


def test_openbao_client_lookup_infer_user_and_token_validity(fake_openbao: FakeOpenBaoServer) -> None:
    token = "hvs.human-oidc"
    fake_openbao.active_task_tokens[token] = {
        "user": "alice@openathena.ai",
        "groups": set(),
        "display_name": "oidc-alice@openathena.ai",
        "path": "auth/oidc/oidc/callback",
    }

    client = OpenBaoClient(fake_openbao.url, token)
    assert client.is_token_valid() is True
    assert client.infer_user() == "alice@openathena.ai"

    expired = OpenBaoClient(fake_openbao.url, "hvs.expired")
    assert expired.is_token_valid() is False
    with pytest.raises(OpenBaoError) as exc_info:
        expired.lookup_self()
    assert exc_info.value.status_code == 403


def test_resolve_openbao_addr_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAO_ADDR", "https://env.openbao.example/")
    assert resolve_openbao_addr(explicit="https://cli.openbao.example/", config_addr="https://cfg.openbao.example") == (
        "https://cli.openbao.example"
    )
    assert resolve_openbao_addr(config_addr="https://cfg.openbao.example/") == "https://cfg.openbao.example"
    assert resolve_openbao_addr() == "https://env.openbao.example"

    monkeypatch.delenv("BAO_ADDR", raising=False)
    assert resolve_openbao_addr(default="https://default.openbao.example") == "https://default.openbao.example"
    with pytest.raises(OpenBaoAddrMissingError):
        resolve_openbao_addr()


@pytest.mark.parametrize(
    ("token_info", "expected"),
    [
        ({"display_name": "oidc-alice@openathena.ai", "path": "auth/oidc/oidc/callback"}, "alice@openathena.ai"),
        ({"display_name": "token", "meta": {"email": "bob@openathena.ai"}}, "bob@openathena.ai"),
        ({"display_name": "root", "path": "auth/token/root"}, None),
    ],
)
def test_infer_openbao_token_user_extracts_identity_or_none(token_info: dict[str, object], expected: str | None) -> None:
    assert infer_openbao_token_user(token_info) == expected
