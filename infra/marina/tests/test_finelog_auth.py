# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marina.finelog_auth import (
    DEFAULT_FINELOG_ISSUER,
    FINELOG_JWT_AUDIENCE,
    finelog_auth_cache_key,
    finelog_jwt_interceptors,
    finelog_url_from_env,
)
from rigging.auth import BearerTokenInjector
from rigging.token_authority import JwksVerifier, generate_ed25519_keypair


def test_finelog_jwt_interceptors_rejects_invalid_pem() -> None:
    with pytest.raises(ValueError, match="FINELOG_SIGNING_KEY"):
        finelog_jwt_interceptors(environ={"FINELOG_SIGNING_KEY": "not-a-pem"})


def test_finelog_url_and_jwt_interceptors_from_env() -> None:
    assert finelog_url_from_env("ZEPHYR_FINELOG_URL", environ={}) is None
    assert (
        finelog_url_from_env(
            "ZEPHYR_FINELOG_URL",
            environ={"MARINA_FINELOG_URL": "http://finelog-hub:10001"},
        )
        == "http://finelog-hub:10001"
    )
    assert (
        finelog_url_from_env(
            "ZEPHYR_FINELOG_URL",
            environ={
                "ZEPHYR_FINELOG_URL": "http://zephyr-finelog:10001",
                "MARINA_FINELOG_URL": "http://finelog-hub:10001",
            },
        )
        == "http://zephyr-finelog:10001"
    )

    assert finelog_jwt_interceptors(environ={}) == ()
    assert finelog_auth_cache_key(environ={}) == (None, DEFAULT_FINELOG_ISSUER)

    keypair = generate_ed25519_keypair()
    env = {"FINELOG_SIGNING_KEY": keypair.private_pem, "FINELOG_SIGNING_ISSUER": "marina-cw"}
    digest, issuer = finelog_auth_cache_key(environ=env)
    assert digest is not None and keypair.private_pem not in digest
    assert issuer == "marina-cw"

    interceptors = finelog_jwt_interceptors(environ=env)
    assert len(interceptors) == 1
    assert isinstance(interceptors[0], BearerTokenInjector)
    assert interceptors[0].header == "authorization"
    first = interceptors[0]._provider.get_token()
    assert interceptors[0]._provider.get_token() == first
    verifier = JwksVerifier(
        issuers={"marina-cw": [keypair.public_pem]},
        expected_audiences=frozenset({FINELOG_JWT_AUDIENCE}),
    )
    claims = verifier.verify(first)
    assert claims.iss == "marina-cw"
    assert claims.sub == "marina-cw"
    assert claims.aud == FINELOG_JWT_AUDIENCE
