# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""access_login.sh turns the deployment's Cloudflare Access values into Grafana's JWT settings."""

import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "access_login.sh"
TEAM_DOMAIN = "openathena-ai-pages.cloudflareaccess.com"
AUDIENCE = "0123456789abcdef" * 4
PRINT_SETTINGS = 'source "$1"; printf "%s\\n%s\\n" "$GF_AUTH_JWT_JWK_SET_URL" "$GF_AUTH_JWT_EXPECT_CLAIMS"'


def _source(team_domain: str, audience: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", PRINT_SETTINGS, "access_login", str(SCRIPT)],
        env={"CF_ACCESS_TEAM_DOMAIN": team_domain, "CF_ACCESS_AUDIENCE": audience, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_access_values_become_the_key_set_url_and_expected_claims():
    result = _source(TEAM_DOMAIN, AUDIENCE)

    assert result.returncode == 0, result.stderr
    key_set_url, expected_claims = result.stdout.splitlines()
    assert key_set_url == f"https://{TEAM_DOMAIN}/cdn-cgi/access/certs"
    assert json.loads(expected_claims) == {"aud": AUDIENCE, "iss": f"https://{TEAM_DOMAIN}"}


@pytest.mark.parametrize(
    ("team_domain", "audience", "message"),
    [
        (TEAM_DOMAIN, "set-from-control-plane-output-grafanaAccessAud", "CF_ACCESS_AUDIENCE must be"),
        (TEAM_DOMAIN, "", "CF_ACCESS_AUDIENCE must be"),
        ("openathena-ai-pages.example.com", AUDIENCE, "CF_ACCESS_TEAM_DOMAIN must be"),
        ("", AUDIENCE, "CF_ACCESS_TEAM_DOMAIN must be"),
    ],
)
def test_container_stops_on_a_missing_or_malformed_access_value(team_domain: str, audience: str, message: str):
    result = _source(team_domain, audience)

    assert result.returncode == 1
    assert message in result.stderr
    assert result.stdout == ""
