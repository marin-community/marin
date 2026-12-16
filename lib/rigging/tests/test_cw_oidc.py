# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for rigging.cw_oidc: OpenBao OIDC -> CoreWeave S3 exchange."""

import io
import json
import stat
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from email.message import Message
from pathlib import Path

import botocore.session
import pytest
from botocore.credentials import ProcessProvider
from rigging import openbao as rigging_openbao
from rigging.cw_oidc import (
    AWS_CREDENTIAL_PROCESS_FILENAME,
    CW_OIDC_EXCHANGE_PATH,
    DEFAULT_CW_OBJECT_ENDPOINT,
    DEFAULT_CW_ORG_ID,
    DEFAULT_OPENBAO_ADDR,
    TemporaryS3Credentials,
    exchange_oidc_for_cw_s3,
    main,
    mint_cw_s3_via_openbao,
)
from rigging.openbao import OpenBaoClient, OpenBaoError


@dataclass(frozen=True)
class RecordedRequest:
    method: str
    url: str
    headers: dict[str, str]
    body: dict[str, object] | None


class _FakeHttpResponse:
    def __init__(self, payload: object, *, status: int = 200) -> None:
        self.status = status
        self._data = json.dumps(payload).encode("utf-8")

    def read(self, _amt: int = -1) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def _install_fake_http(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[RecordedRequest], tuple[int, object]],
) -> list[RecordedRequest]:
    recorded: list[RecordedRequest] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0.0) -> _FakeHttpResponse:
        raw_body = request.data.decode("utf-8") if isinstance(request.data, bytes) else None
        parsed_body = json.loads(raw_body) if raw_body is not None else None
        headers = {k.lower(): v for k, v in request.header_items()}
        rec = RecordedRequest(
            method=request.get_method(),
            url=request.full_url,
            headers=headers,
            body=parsed_body,
        )
        recorded.append(rec)
        status, payload = handler(rec)
        if not (200 <= status < 300):
            error_bytes = json.dumps(payload).encode("utf-8") if not isinstance(payload, str) else payload.encode()
            raise urllib.error.HTTPError(
                url=rec.url,
                code=status,
                msg="HTTP Error",
                hdrs=Message(),
                fp=io.BytesIO(error_bytes),
            )
        return _FakeHttpResponse(payload, status=status)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(rigging_openbao._NO_REDIRECT_OPENER, "open", fake_urlopen)
    return recorded


def test_k8s_sa_login_via_mint_cw_s3_reads_sa_token_and_fetches_oidc_jwt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    sa_token_file = tmp_path / "token"
    sa_token_file.write_text("  k8s-sa-jwt-value\n", encoding="utf-8")

    def handler(req: RecordedRequest) -> tuple[int, object]:
        if req.url.endswith("/login"):
            return 200, {"auth": {"client_token": "s.openbao-client-token"}}
        if "/v1/identity/oidc/token/" in req.url:
            return 200, {"data": {"token": "eyJhbGciOiJSUzI1NiJ9.payload.sig"}}
        return 200, {
            "access_key_id": "CW_AKIA_K8S",
            "secret_access_key": "k8s-secret",
            "expiration": "2026-12-07T21:30:00Z",
        }

    requests = _install_fake_http(monkeypatch, handler)

    creds = mint_cw_s3_via_openbao(
        "cw-iris-spoke",
        bao_addr="https://openbao.example.com/",
        k8s_role="iris-worker",
        k8s_mount="kubernetes-cw",
        sa_token_path=sa_token_file,
    )

    assert creds.access_key_id == "CW_AKIA_K8S"
    assert requests[0].method == "POST"
    assert requests[0].url == "https://openbao.example.com/v1/auth/kubernetes-cw/login"
    assert requests[0].body == {"role": "iris-worker", "jwt": "k8s-sa-jwt-value"}
    assert requests[1].url == "https://openbao.example.com/v1/identity/oidc/token/cw-iris-spoke"
    assert requests[1].headers["x-vault-token"] == "s.openbao-client-token"


def test_openbao_client_from_jwt_http_error_includes_status_and_body(monkeypatch: pytest.MonkeyPatch):
    _install_fake_http(
        monkeypatch,
        lambda _req: (403, {"errors": ["permission denied"]}),
    )

    with pytest.raises(OpenBaoError, match=r"HTTP 403.*permission denied"):
        OpenBaoClient.from_jwt(
            DEFAULT_OPENBAO_ADDR,
            auth_path="kubernetes",
            role="iris-worker",
            jwt_token="some-jwt",
            allow_http=True,
        )


def test_openbao_client_oidc_token_sends_vault_header_and_extracts_jwt(monkeypatch: pytest.MonkeyPatch):
    requests = _install_fake_http(
        monkeypatch,
        lambda _req: (200, {"data": {"token": "eyJhbGciOiJSUzI1NiJ9.payload.sig"}}),
    )

    client = OpenBaoClient("https://openbao.example.com", "s.client-token")
    oidc_jwt = client.oidc_token("cw-human")

    assert oidc_jwt == "eyJhbGciOiJSUzI1NiJ9.payload.sig"
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url == "https://openbao.example.com/v1/identity/oidc/token/cw-human"
    assert requests[0].headers["x-vault-token"] == "s.client-token"


def test_openbao_client_oidc_token_missing_token_raises(monkeypatch: pytest.MonkeyPatch):
    _install_fake_http(monkeypatch, lambda _req: (200, {"data": {}}))

    client = OpenBaoClient(DEFAULT_OPENBAO_ADDR, "s.client-token")
    with pytest.raises(OpenBaoError, match=r"data\.token"):
        client.oidc_token("cw-human")


@pytest.mark.parametrize(
    "response_payload,expected",
    [
        (
            {
                "access_key_id": "CW_AKIA_SNAKE",
                "secret_access_key": "snake-secret-val",
                "expires_at": "2026-12-07T21:30:00Z",
            },
            TemporaryS3Credentials(
                access_key_id="CW_AKIA_SNAKE",
                secret_access_key="snake-secret-val",
                expiration="2026-12-07T21:30:00Z",
                session_token=None,
            ),
        ),
        (
            {
                "AccessKeyId": "CW_AKIA_PASCAL",
                "SecretAccessKey": "pascal-secret-val",
                "Expiration": "2026-12-07T22:00:00Z",
                "SessionToken": "tok-123",
            },
            TemporaryS3Credentials(
                access_key_id="CW_AKIA_PASCAL",
                secret_access_key="pascal-secret-val",
                expiration="2026-12-07T22:00:00Z",
                session_token="tok-123",
            ),
        ),
        (
            {
                "credentials": {
                    "access_key_id": "CW_AKIA_NESTED",
                    "secret_access_key": "nested-secret-val",
                    "expiration": "2026-12-07T23:00:00Z",
                }
            },
            TemporaryS3Credentials(
                access_key_id="CW_AKIA_NESTED",
                secret_access_key="nested-secret-val",
                expiration="2026-12-07T23:00:00Z",
                session_token=None,
            ),
        ),
    ],
)
def test_exchange_oidc_for_cw_s3_parses_response_variants_anonymously(
    monkeypatch: pytest.MonkeyPatch,
    response_payload: dict[str, object],
    expected: TemporaryS3Credentials,
):
    requests = _install_fake_http(monkeypatch, lambda _req: (200, response_payload))

    creds = exchange_oidc_for_cw_s3("oidc.jwt.value", duration_seconds=1800)

    assert creds == expected
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url == f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}"
    assert "authorization" not in requests[0].headers
    assert requests[0].body == {
        "oidcToken": "oidc.jwt.value",
        "orgId": DEFAULT_CW_ORG_ID,
        "durationSeconds": 1800,
    }


def test_exchange_oidc_for_cw_s3_rejects_missing_secret_fields(monkeypatch: pytest.MonkeyPatch):
    _install_fake_http(monkeypatch, lambda _req: (200, {"access_key_id": "CW_ONLY_KEY"}))

    with pytest.raises(RuntimeError, match="incomplete credentials"):
        exchange_oidc_for_cw_s3("oidc.jwt.value")


def test_temporary_s3_credentials_redacts_secrets_in_repr_and_formats_credential_process():
    without_session = TemporaryS3Credentials(
        access_key_id="CW_AKIA_1",
        secret_access_key="super-secret-value",
        expiration="2026-12-07T21:30:00Z",
    )
    assert "super-secret-value" not in repr(without_session)
    assert without_session.to_credential_process_dict() == {
        "Version": 1,
        "AccessKeyId": "CW_AKIA_1",
        "SecretAccessKey": "super-secret-value",
        "Expiration": "2026-12-07T21:30:00Z",
    }

    with_session = TemporaryS3Credentials(
        access_key_id="CW_AKIA_2",
        secret_access_key="another-secret",
        expiration="2026-12-07T21:30:00Z",
        session_token="session-secret",
    )
    assert "another-secret" not in repr(with_session)
    assert "session-secret" not in repr(with_session)
    assert with_session.to_credential_process_dict()["SessionToken"] == "session-secret"


def test_mint_cw_s3_via_openbao_resolves_token_from_home_file_and_exchanges(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".bao-token").write_text("s.home-bao-token\n", encoding="utf-8")

    def router(req: RecordedRequest) -> tuple[int, object]:
        if req.url == f"{DEFAULT_OPENBAO_ADDR}/v1/identity/oidc/token/cw-human":
            assert req.headers["x-vault-token"] == "s.home-bao-token"
            return 200, {"data": {"token": "minted-oidc-jwt"}}
        if req.url == f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}":
            assert req.body == {
                "oidcToken": "minted-oidc-jwt",
                "orgId": DEFAULT_CW_ORG_ID,
                "durationSeconds": 3600,
            }
            return 200, {
                "accessKeyId": "CW_TEMP_KEY",
                "secretKey": "cw-temp-secret",
                "expiry": "2026-12-07T21:30:00Z",
                "principalName": "role/https://openbao.oa.dev/v1/identity/oidc:ent-1",
                "attributes": {},
            }
        raise AssertionError(f"unexpected request: {req}")

    _install_fake_http(monkeypatch, router)

    creds = mint_cw_s3_via_openbao("cw-human")
    assert creds.to_credential_process_dict() == {
        "Version": 1,
        "AccessKeyId": "CW_TEMP_KEY",
        "SecretAccessKey": "cw-temp-secret",
        "Expiration": "2026-12-07T21:30:00Z",
    }


def test_mint_cw_s3_via_openbao_falls_back_to_k8s_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    sa_file = tmp_path / "sa-token"
    sa_file.write_text("k8s-jwt", encoding="utf-8")

    def router(req: RecordedRequest) -> tuple[int, object]:
        if req.url == f"{DEFAULT_OPENBAO_ADDR}/v1/auth/kubernetes/login":
            assert req.body == {"role": "iris-worker", "jwt": "k8s-jwt"}
            return 200, {"auth": {"client_token": "s.k8s-bao-token"}}
        if req.url == f"{DEFAULT_OPENBAO_ADDR}/v1/identity/oidc/token/cw-worker":
            assert req.headers["x-vault-token"] == "s.k8s-bao-token"
            return 200, {"data": {"token": "worker-oidc-jwt"}}
        if req.url == f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}":
            return 200, {
                "AccessKeyId": "CW_WORKER_KEY",
                "SecretAccessKey": "cw-worker-secret",
                "Expiration": "2026-12-07T21:30:00Z",
            }
        raise AssertionError(f"unexpected request: {req}")

    _install_fake_http(monkeypatch, router)

    creds = mint_cw_s3_via_openbao("cw-worker", k8s_role="iris-worker", sa_token_path=sa_file)
    assert creds.access_key_id == "CW_WORKER_KEY"
    assert creds.secret_access_key == "cw-worker-secret"


def test_mint_cw_s3_via_openbao_without_token_or_k8s_role_gives_remediation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.delenv("BAO_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    with pytest.raises(RuntimeError, match="bao login -method=oidc"):
        mint_cw_s3_via_openbao("cw-human")


def test_main_outputs_valid_credential_process_json_and_env_exports(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setenv("BAO_TOKEN", "s.env-token")
    monkeypatch.delenv("BAO_ADDR", raising=False)

    def router(req: RecordedRequest) -> tuple[int, object]:
        if req.url == f"{DEFAULT_OPENBAO_ADDR}/v1/identity/oidc/token/cw-human":
            return 200, {"data": {"token": "cli-oidc-jwt"}}
        if req.url == f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}":
            return 200, {
                "access_key_id": "CW_CLI_KEY",
                "secret_access_key": "cli-secret",
                "expiration": "2026-12-07T21:30:00Z",
            }
        raise AssertionError(f"unexpected request: {req}")

    _install_fake_http(monkeypatch, router)

    assert main(["--role", "cw-human"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed == {
        "Version": 1,
        "AccessKeyId": "CW_CLI_KEY",
        "SecretAccessKey": "cli-secret",
        "Expiration": "2026-12-07T21:30:00Z",
    }

    assert main(["--role", "cw-human", "--format", "env"]) == 0
    env_output = capsys.readouterr().out
    assert "export AWS_ACCESS_KEY_ID=CW_CLI_KEY" in env_output
    assert "export AWS_SECRET_ACCESS_KEY=cli-secret" in env_output
    assert "export CW_KEY_ID=CW_CLI_KEY" in env_output
    assert "export CW_KEY_SECRET=cli-secret" in env_output


def test_main_writes_credential_process_pair_and_rotates_via_new_inode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.setenv("BAO_TOKEN", "s.env-token")
    monkeypatch.delenv("BAO_ADDR", raising=False)
    minted_responses = iter(
        [
            {
                "access_key_id": "CW_FILE_V1",
                "secret_access_key": "file-secret-v1",
                "session_token": "file-session-v1",
                "expiration": "2099-12-07T21:30:00Z",
            },
            {
                "access_key_id": "CW_FILE_V2",
                "secret_access_key": "file-secret-v2",
                "session_token": "file-session-v2",
                "expiration": "2099-12-07T22:30:00Z",
            },
        ]
    )

    def router(req: RecordedRequest) -> tuple[int, object]:
        if req.url == f"{DEFAULT_OPENBAO_ADDR}/v1/identity/oidc/token/cw-marina":
            return 200, {"data": {"token": "marina-oidc-jwt"}}
        if req.url == f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}":
            return 200, next(minted_responses)
        raise AssertionError(f"unexpected request: {req}")

    _install_fake_http(monkeypatch, router)
    output_file = tmp_path / "creds" / ".aws-credentials"
    cred_json_file = output_file.parent / AWS_CREDENTIAL_PROCESS_FILENAME

    assert main(["--role", "cw-marina", "--output-file", str(output_file)]) == 0
    assert stat.S_IMODE(output_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(cred_json_file.stat().st_mode) == 0o600
    assert json.loads(cred_json_file.read_text(encoding="utf-8")) == {
        "Version": 1,
        "AccessKeyId": "CW_FILE_V1",
        "SecretAccessKey": "file-secret-v1",
        "Expiration": "2099-12-07T21:30:00Z",
        "SessionToken": "file-session-v1",
    }

    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(output_file))
    monkeypatch.delenv("AWS_CONFIG_FILE", raising=False)
    session = botocore.session.Session()
    loaded = ProcessProvider(profile_name="default", load_config=lambda: session.full_config).load()
    assert loaded is not None
    frozen = loaded.get_frozen_credentials()
    assert (frozen.access_key, frozen.secret_key, frozen.token) == (
        "CW_FILE_V1",
        "file-secret-v1",
        "file-session-v1",
    )

    original_json_inode = cred_json_file.stat().st_ino
    assert main(["--role", "cw-marina", "--output-file", str(output_file)]) == 0
    assert cred_json_file.stat().st_ino != original_json_inode
    assert json.loads(cred_json_file.read_text(encoding="utf-8"))["AccessKeyId"] == "CW_FILE_V2"


def test_main_refresh_loop_retries_promptly_after_transient_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    outcomes: list[TemporaryS3Credentials | Exception] = [
        TemporaryS3Credentials("CW_V1", "secret-1", "2026-12-07T21:30:00Z", "tok-1"),
        RuntimeError("transient OpenBao outage"),
        TemporaryS3Credentials("CW_V2", "secret-2", "2026-12-07T22:30:00Z", "tok-2"),
    ]
    calls = iter(outcomes)
    sleeps: list[float] = []

    class _StopLoop(BaseException):
        pass

    def fake_mint(*_args: object, **_kwargs: object) -> TemporaryS3Credentials:
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise _StopLoop

    monkeypatch.setattr("rigging.cw_oidc.mint_cw_s3_via_openbao", fake_mint)
    monkeypatch.setattr("rigging.cw_oidc.time.sleep", fake_sleep)
    output_file = tmp_path / ".aws-credentials"

    with pytest.raises(_StopLoop):
        main(["--role", "cw-marina", "--output-file", str(output_file), "--refresh-interval", "2400"])

    assert sleeps == [2400, 60, 2400]
    cred_json = json.loads((tmp_path / AWS_CREDENTIAL_PROCESS_FILENAME).read_text(encoding="utf-8"))
    assert cred_json["AccessKeyId"] == "CW_V2"


def test_mint_cw_s3_via_openbao_allows_non_loopback_http_only_for_k8s_role(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    non_loopback_http = "http://openbao.openbao.svc.cluster.local:8200"
    monkeypatch.setenv("BAO_TOKEN", "s.personal-token")

    with pytest.raises(ValueError, match="https://"):
        mint_cw_s3_via_openbao("cw-human", bao_addr=non_loopback_http)

    with pytest.raises(ValueError, match="https://"):
        mint_cw_s3_via_openbao("cw-human", bao_addr=non_loopback_http, bao_token="s.explicit-token")

    with pytest.raises(ValueError, match="https://"):
        main(["--role", "cw-human", "--bao-addr", non_loopback_http])

    sa_file = tmp_path / "sa-token"
    sa_file.write_text("k8s-jwt", encoding="utf-8")

    def router(req: RecordedRequest) -> tuple[int, object]:
        if req.url == f"{non_loopback_http}/v1/auth/kubernetes/login":
            return 200, {"auth": {"client_token": "s.k8s-bao-token"}}
        if req.url == f"{non_loopback_http}/v1/identity/oidc/token/cw-worker":
            return 200, {"data": {"token": "worker-oidc-jwt"}}
        if req.url == f"{DEFAULT_CW_OBJECT_ENDPOINT}{CW_OIDC_EXCHANGE_PATH}":
            return 200, {
                "AccessKeyId": "CW_CLUSTER_KEY",
                "SecretAccessKey": "cw-cluster-secret",
                "Expiration": "2026-12-07T23:00:00Z",
            }
        raise AssertionError(f"unexpected request: {req}")

    _install_fake_http(monkeypatch, router)

    creds = mint_cw_s3_via_openbao(
        "cw-worker",
        bao_addr=non_loopback_http,
        k8s_role="iris-worker",
        sa_token_path=sa_file,
    )
    assert creds.access_key_id == "CW_CLUSTER_KEY"
