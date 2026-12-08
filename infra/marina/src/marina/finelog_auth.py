# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared Finelog URL and Ed25519 JWT authentication helpers for Marina apps."""

import hashlib
import os
import threading
import time
from collections.abc import Mapping

from rigging.auth import BearerTokenInjector
from rigging.secrets import get_secret
from rigging.token_authority import JwtSigner, signing_key_from_private_pem

MARINA_FINELOG_URL_ENV = "MARINA_FINELOG_URL"
FINELOG_SIGNING_KEY_ENV = "FINELOG_SIGNING_KEY"
FINELOG_SIGNING_ISSUER_ENV = "FINELOG_SIGNING_ISSUER"
DEFAULT_FINELOG_ISSUER = "marina"
FINELOG_JWT_AUDIENCE = "finelog"
FINELOG_JWT_TTL = 300
FINELOG_JWT_REFRESH_MARGIN = 60


class Ed25519TokenProvider:
    """Mint and cache short-lived EdDSA JWTs accepted by Finelog Hub's jwt auth layer."""

    def __init__(self, private_key_pem: str, *, issuer: str = DEFAULT_FINELOG_ISSUER) -> None:
        try:
            signing_key = signing_key_from_private_pem(private_key_pem)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{FINELOG_SIGNING_KEY_ENV} must be a valid Ed25519 private key PEM") from exc
        self._signer = JwtSigner(signing_key, issuer=issuer)
        self._lock = threading.Lock()
        self._cached_token: str | None = None
        self._usable_until = 0.0

    def get_token(self) -> str:
        with self._lock:
            now_mono = time.monotonic()
            if self._cached_token is not None and now_mono < self._usable_until:
                return self._cached_token
            token = self._signer.mint(
                {"sub": self._signer.issuer},
                audience=FINELOG_JWT_AUDIENCE,
                ttl_seconds=FINELOG_JWT_TTL,
            )
            self._cached_token = token
            self._usable_until = now_mono + FINELOG_JWT_TTL - FINELOG_JWT_REFRESH_MARGIN
            return token


def finelog_url_from_env(*app_env_names: str, environ: Mapping[str, str] | None = None) -> str | None:
    """Return the first non-empty Finelog URL from app-specific variables or ``MARINA_FINELOG_URL``."""
    env = os.environ if environ is None else environ
    for name in (*app_env_names, MARINA_FINELOG_URL_ENV):
        value = (env.get(name) or "").strip()
        if value:
            return value
    return None


def _signing_key_and_issuer(environ: Mapping[str, str] | None = None) -> tuple[str | None, str]:
    if environ is not None:
        key_pem = (environ.get(FINELOG_SIGNING_KEY_ENV) or "").strip() or None
        issuer = (environ.get(FINELOG_SIGNING_ISSUER_ENV) or "").strip() or DEFAULT_FINELOG_ISSUER
    else:
        key_pem = (get_secret(FINELOG_SIGNING_KEY_ENV) or "").strip() or None
        issuer = (os.environ.get(FINELOG_SIGNING_ISSUER_ENV) or "").strip() or DEFAULT_FINELOG_ISSUER
    return key_pem, issuer


def finelog_auth_cache_key(environ: Mapping[str, str] | None = None) -> tuple[str | None, str]:
    """Stable cache key for the current Finelog signing configuration without storing raw key material."""
    key_pem, issuer = _signing_key_and_issuer(environ)
    digest = hashlib.sha256(key_pem.encode("utf-8")).hexdigest()[:16] if key_pem else None
    return digest, issuer


def finelog_jwt_interceptors(environ: Mapping[str, str] | None = None) -> tuple:
    """Return a Connect interceptor minting Ed25519 bearer JWTs when ``FINELOG_SIGNING_KEY`` is configured."""
    key_pem, issuer = _signing_key_and_issuer(environ)
    if not key_pem:
        return ()
    return (BearerTokenInjector(Ed25519TokenProvider(key_pem, issuer=issuer), "authorization"),)
