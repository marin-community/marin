# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for `iris secret` OpenBao CLI subcommands."""

import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from iris.cli.secret import secret
from iris.cluster.config import AuthConfig, IrisClusterConfig
from rigging.testing import FakeOpenBaoServer


@pytest.fixture
def fake_openbao() -> Iterator[FakeOpenBaoServer]:
    server = FakeOpenBaoServer()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def logged_in_openbao(
    fake_openbao: FakeOpenBaoServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[FakeOpenBaoServer, IrisClusterConfig, Path]:
    monkeypatch.delenv("BAO_ADDR", raising=False)
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    token = "hvs.alice-oidc-token"
    fake_openbao.active_task_tokens[token] = {"user": "alice@openathena.ai", "groups": {"research"}}
    (tmp_path / ".vault-token").write_text(token + "\n", encoding="utf-8")
    config = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr=fake_openbao.url))
    return fake_openbao, config, tmp_path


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


def test_secret_put_writes_from_file_env_stdin_and_prompt_without_leaking_values(
    logged_in_openbao: tuple[FakeOpenBaoServer, IrisClusterConfig, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, config, tmp_path = logged_in_openbao
    hf_file = tmp_path / "hf-token"
    hf_file.write_text("hf_secret_from_file\n", encoding="utf-8")
    monkeypatch.setenv("MY_ENV_SECRET", "env_secret_val")

    file_res = _invoke_secret(["put", "hf", "HF_TOKEN", f"file:{hf_file}"], config=config)
    assert file_res.exit_code == 0, file_res.output
    assert "--secret-ref secret/tasks/users/me/hf" in file_res.output
    assert "hf_secret_from_file" not in file_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/hf"] == {"HF_TOKEN": "hf_secret_from_file"}

    env_res = _invoke_secret(["put", "envkey", "API_KEY", "env:MY_ENV_SECRET"], config=config)
    assert env_res.exit_code == 0, env_res.output
    assert "env_secret_val" not in env_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/envkey"] == {"API_KEY": "env_secret_val"}

    stdin_res = _invoke_secret(
        ["put", "env/wandb", "--stdin", "WANDB_API_KEY"],
        config=config,
        input_text="wandb_stdin_secret\n",
    )
    assert stdin_res.exit_code == 0, stdin_res.output
    assert "wandb_stdin_secret" not in stdin_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/env/wandb"] == {"WANDB_API_KEY": "wandb_stdin_secret"}

    prompt_res = _invoke_secret(["put", "prompted", "SERVICE_KEY"], config=config, input_text="prompt_secret_val\n")
    assert prompt_res.exit_code == 0, prompt_res.output
    assert "prompt_secret_val" not in prompt_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/prompted"] == {"SERVICE_KEY": "prompt_secret_val"}


def test_secret_put_merge_creates_on_404_preserves_existing_and_rejects_non_string(
    logged_in_openbao: tuple[FakeOpenBaoServer, IrisClusterConfig, Path],
) -> None:
    server, config, tmp_path = logged_in_openbao
    first_file = tmp_path / "first"
    first_file.write_text("first_secret\n", encoding="utf-8")
    second_file = tmp_path / "second"
    second_file.write_text("second_secret\n", encoding="utf-8")

    # --merge on an absent path (404) creates the secret cleanly.
    create_res = _invoke_secret(["put", "bundle", "--merge", "--from-file", f"HF_TOKEN={first_file}"], config=config)
    assert create_res.exit_code == 0, create_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/bundle"] == {"HF_TOKEN": "first_secret"}

    # --merge on an existing path preserves untouched keys.
    merge_res = _invoke_secret(["put", "bundle", "--merge", "--from-file", f"EXTRA_KEY={second_file}"], config=config)
    assert merge_res.exit_code == 0, merge_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/bundle"] == {
        "HF_TOKEN": "first_secret",
        "EXTRA_KEY": "second_secret",
    }

    # --merge fails explicitly if the existing secret contains a non-string value instead of dropping it.
    server.kv_data["tasks/users/alice@openathena.ai/mixed"] = {"STRUCTURED": {"nested": True}}
    mixed_res = _invoke_secret(["put", "mixed", "--merge", "--from-file", f"HF_TOKEN={first_file}"], config=config)
    assert mixed_res.exit_code != 0
    assert "must be a string" in mixed_res.output
    assert server.kv_data["tasks/users/alice@openathena.ai/mixed"] == {"STRUCTURED": {"nested": True}}


def test_secret_put_rejects_non_env_key_names_without_echoing_value(
    logged_in_openbao: tuple[FakeOpenBaoServer, IrisClusterConfig, Path],
) -> None:
    server, config, _ = logged_in_openbao
    accidental_token = "hf_AccidentallyPastedSecretToken12345"

    res = _invoke_secret(["put", "hf", accidental_token], config=config)
    assert res.exit_code != 0
    assert accidental_token not in res.output
    assert "tasks/users/alice@openathena.ai/hf" not in server.kv_data


def test_secret_list_shows_nested_paths_and_keys_without_values(
    logged_in_openbao: tuple[FakeOpenBaoServer, IrisClusterConfig, Path],
) -> None:
    server, config, _ = logged_in_openbao
    server.kv_data["tasks/users/alice@openathena.ai/hf"] = {"HF_TOKEN": "hf_val_hidden", "EXTRA": "extra_hidden"}
    server.kv_data["tasks/users/alice@openathena.ai/env/wandb"] = {"WANDB_API_KEY": "wandb_val_hidden"}

    res = _invoke_secret(["list", "--keys"], config=config)
    assert res.exit_code == 0, res.output
    assert "secret/tasks/users/me/hf" in res.output
    assert "EXTRA, HF_TOKEN" in res.output
    assert "secret/tasks/users/me/env/wandb" in res.output
    assert "WANDB_API_KEY" in res.output
    for secret_val in ("hf_val_hidden", "extra_hidden", "wandb_val_hidden"):
        assert secret_val not in res.output


def test_secret_delete_requires_confirmation_and_supports_yes_flag(
    logged_in_openbao: tuple[FakeOpenBaoServer, IrisClusterConfig, Path],
) -> None:
    server, config, _ = logged_in_openbao
    server.kv_data["tasks/users/alice@openathena.ai/hf"] = {"HF_TOKEN": "hf_val"}
    server.kv_data["tasks/users/alice@openathena.ai/wandb"] = {"WANDB_API_KEY": "wandb_val"}

    aborted = _invoke_secret(["delete", "hf"], config=config, input_text="n\n")
    assert aborted.exit_code == 0, aborted.output
    assert "tasks/users/alice@openathena.ai/hf" in server.kv_data

    confirmed = _invoke_secret(["delete", "hf"], config=config, input_text="y\n")
    assert confirmed.exit_code == 0, confirmed.output
    assert "tasks/users/alice@openathena.ai/hf" not in server.kv_data

    forced = _invoke_secret(["delete", "--yes", "wandb"], config=config)
    assert forced.exit_code == 0, forced.output
    assert "tasks/users/alice@openathena.ai/wandb" not in server.kv_data


def test_secret_addr_precedence_prefers_explicit_then_cluster_then_env(
    fake_openbao: FakeOpenBaoServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BAO_TOKEN", "hvs.alice")
    fake_openbao.active_task_tokens["hvs.alice"] = {"user": "alice@openathena.ai", "groups": set()}
    fake_openbao.kv_data["tasks/users/alice@openathena.ai/hf"] = {"HF_TOKEN": "hf_val"}

    # Cluster config beats an unrelated BAO_ADDR env var.
    monkeypatch.setenv("BAO_ADDR", "http://127.0.0.1:1")
    cluster_config = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr=fake_openbao.url))
    via_cluster = _invoke_secret(["list"], config=cluster_config)
    assert via_cluster.exit_code == 0, via_cluster.output
    assert "secret/tasks/users/me/hf" in via_cluster.output

    # Explicit --openbao-addr beats the cluster config.
    bad_cluster = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr="http://127.0.0.1:1"))
    via_explicit = _invoke_secret(["--openbao-addr", fake_openbao.url, "list"], config=bad_cluster)
    assert via_explicit.exit_code == 0, via_explicit.output
    assert "secret/tasks/users/me/hf" in via_explicit.output

    # Missing all three fails fast.
    monkeypatch.delenv("BAO_ADDR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    missing = _invoke_secret(["list"], config=None, cluster_name=None)
    assert missing.exit_code != 0
    assert "No OpenBao address configured" in missing.output


def test_secret_403_distinguishes_expired_token_from_policy_denied_path(
    logged_in_openbao: tuple[FakeOpenBaoServer, IrisClusterConfig, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, config, tmp_path = logged_in_openbao

    # Valid token denied by policy when targeting another user's vault must NOT tell user to re-login.
    policy_denied = _invoke_secret(
        ["put", "hf", "--user", "bob@openathena.ai", "--stdin", "HF_TOKEN"],
        config=config,
        input_text="val\n",
    )
    assert policy_denied.exit_code != 0
    assert "policy denied" in policy_denied.output.lower()
    assert "secret login" not in policy_denied.output

    # Expired/invalid token tells the user to run `iris --cluster=marin secret login`.
    monkeypatch.setenv("BAO_TOKEN", "hvs.expired-token")
    expired = _invoke_secret(["list"], config=config, cluster_name="marin")
    assert expired.exit_code != 0
    assert "iris --cluster=marin secret login" in expired.output

    # Missing token mentions ~/.bao-token as well as ~/.vault-token and points to login.
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    (tmp_path / ".vault-token").unlink()
    no_token = _invoke_secret(["list"], config=config, cluster_name="marin")
    assert no_token.exit_code != 0
    assert ".bao-token" in no_token.output
    assert "iris --cluster=marin secret login" in no_token.output


def test_secret_login_passes_no_print_warns_on_bao_token_and_handles_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BAO_ADDR", raising=False)
    monkeypatch.setenv("BAO_TOKEN", "hvs.stale-env-token")
    config = IrisClusterConfig(name="marin", auth=AuthConfig(openbao_api_addr="https://openbao.oa.dev"))

    captured: dict[str, Any] = {}
    exit_code = 0

    def fake_run(argv, *, env, check):
        captured["argv"] = argv
        captured["bao_addr"] = env.get("BAO_ADDR")
        return subprocess.CompletedProcess(argv, exit_code)

    monkeypatch.setattr("iris.cli.secret.shutil.which", lambda name: "/usr/local/bin/bao" if name == "bao" else None)
    monkeypatch.setattr("iris.cli.secret.subprocess.run", fake_run)

    res = _invoke_secret(["login"], config=config)
    assert res.exit_code == 0, res.output
    assert "-no-print" in captured["argv"]
    assert "role=human-s3" in captured["argv"]
    assert "-role=human-s3" not in captured["argv"]
    assert captured["bao_addr"] == "https://openbao.oa.dev"
    assert "unset BAO_TOKEN" in res.output

    exit_code = 2
    failed = _invoke_secret(["login"], config=config)
    assert failed.exit_code != 0
    assert "exit code 2" in failed.output

    monkeypatch.setattr("iris.cli.secret.shutil.which", lambda name: None)
    missing = _invoke_secret(["login"], config=config)
    assert missing.exit_code != 0
    assert "brew install openbao" in missing.output
