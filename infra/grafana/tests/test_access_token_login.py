# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grafana signs a user in only with a Cloudflare Access token that it can verify.

The test runs the pinned Grafana base image with the auth settings of this
directory's Dockerfile. A local key set stands in for the Cloudflare team's
signing keys, so tokens signed by the test key play the part of Access tokens.
"""

import json
import re
import shlex
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"
ACCESS_LOGIN = ROOT / "access_login.sh"

TEAM_DOMAIN = "marin-test.cloudflareaccess.com"
AUDIENCE = "a" * 64
KEY_ID = "test-signing-key"
EMAIL = "someone@openathena.ai"
STARTUP_TIMEOUT = 120.0

pytestmark = pytest.mark.docker


def _grafana_image() -> str:
    (image,) = re.findall(r"^FROM (grafana/grafana:\S+)", DOCKERFILE.read_text(), flags=re.MULTILINE)
    return image


def _auth_environment() -> dict[str, str]:
    """The GF_AUTH_*, GF_USERS_* and GF_SECURITY_* settings that the Dockerfile's ENV lines set."""
    joined = DOCKERFILE.read_text().replace("\\\n", " ")
    environment = {}
    for line in joined.splitlines():
        if not line.startswith("ENV "):
            continue
        for assignment in shlex.split(line.removeprefix("ENV ")):
            name, value = assignment.split("=", 1)
            if name.startswith(("GF_AUTH_", "GF_USERS_", "GF_SECURITY_")):
                environment[name] = value
    return environment


def _expected_claims() -> str:
    """The GF_AUTH_JWT_EXPECT_CLAIMS that access_login.sh builds for the test team and audience."""
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; printf "%s" "$GF_AUTH_JWT_EXPECT_CLAIMS"', "access_login", str(ACCESS_LOGIN)],
        env={"CF_ACCESS_TEAM_DOMAIN": TEAM_DOMAIN, "CF_ACCESS_AUDIENCE": AUDIENCE, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout


def _token(key: rsa.RSAPrivateKey, *, audience: str = AUDIENCE, team_domain: str = TEAM_DOMAIN) -> str:
    now = int(time.time())
    claims = {
        "aud": [audience],
        "email": EMAIL,
        "exp": now + 600,
        "iat": now,
        "iss": f"https://{team_domain}",
        "sub": str(uuid.uuid4()),
        "type": "app",
    }
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": KEY_ID})


def _write_key_set(keys_dir: Path, signing_key: rsa.RSAPrivateKey) -> None:
    """Write the public key as a JWK set that the container's grafana user can read."""
    public_key = json.loads(RSAAlgorithm.to_jwk(signing_key.public_key()))
    (keys_dir / "certs.json").write_text(json.dumps({"keys": [{**public_key, "kid": KEY_ID, "alg": "RS256"}]}))
    keys_dir.chmod(0o755)
    (keys_dir / "certs.json").chmod(0o644)


@pytest.fixture(scope="module")
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def grafana_url(signing_key: rsa.RSAPrivateKey, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    keys_dir = tmp_path_factory.mktemp("access-keys")
    _write_key_set(keys_dir, signing_key)

    environment = {
        **_auth_environment(),
        # The claims come from access_login.sh. A key set file replaces the key set URL
        # that it builds, so the test needs no network.
        "GF_AUTH_JWT_JWK_SET_FILE": "/access-keys/certs.json",
        "GF_AUTH_JWT_EXPECT_CLAIMS": _expected_claims(),
    }
    command = ["docker", "run", "--detach", "--rm", "--publish", "127.0.0.1::3000"]
    command += ["--volume", f"{keys_dir}:/access-keys:ro"]
    for name, value in environment.items():
        command += ["--env", f"{name}={value}"]
    command.append(_grafana_image())
    container = subprocess.run(command, capture_output=True, text=True, check=True, timeout=600).stdout.strip()
    try:
        port = (
            subprocess.run(
                ["docker", "port", container, "3000/tcp"], capture_output=True, text=True, check=True, timeout=30
            )
            .stdout.split(":")[-1]
            .strip()
        )
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while True:
            try:
                if httpx.get(f"{url}/api/health", timeout=5).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True, check=False)
                raise AssertionError(f"Grafana did not become healthy:\n{logs.stdout}{logs.stderr}")
            time.sleep(1)
        yield url
    finally:
        subprocess.run(["docker", "rm", "--force", container], capture_output=True, check=False, timeout=60)


def test_forged_email_header_gets_no_session(grafana_url: str):
    response = httpx.get(f"{grafana_url}/api/user", headers={"Cf-Access-Authenticated-User-Email": EMAIL})

    assert response.status_code == 401


def test_request_without_token_gets_no_session(grafana_url: str):
    assert httpx.get(f"{grafana_url}/api/user").status_code == 401


def test_token_for_another_application_gets_no_session(grafana_url: str, signing_key: rsa.RSAPrivateKey):
    token = _token(signing_key, audience="b" * 64)

    response = httpx.get(f"{grafana_url}/api/user", headers={"Cf-Access-Jwt-Assertion": token})

    assert response.status_code == 401


def test_token_from_another_team_gets_no_session(grafana_url: str, signing_key: rsa.RSAPrivateKey):
    token = _token(signing_key, team_domain="another-team.cloudflareaccess.com")

    response = httpx.get(f"{grafana_url}/api/user", headers={"Cf-Access-Jwt-Assertion": token})

    assert response.status_code == 401


def test_token_signed_by_an_unknown_key_gets_no_session(grafana_url: str):
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    response = httpx.get(f"{grafana_url}/api/user", headers={"Cf-Access-Jwt-Assertion": _token(other_key)})

    assert response.status_code == 401


def test_valid_access_token_signs_in_its_email_as_editor(grafana_url: str, signing_key: rsa.RSAPrivateKey):
    headers = {"Cf-Access-Jwt-Assertion": _token(signing_key)}

    user = httpx.get(f"{grafana_url}/api/user", headers=headers)
    orgs = httpx.get(f"{grafana_url}/api/user/orgs", headers=headers)

    assert user.status_code == 200
    assert user.json()["email"] == EMAIL
    assert [org["role"] for org in orgs.json()] == ["Editor"]
