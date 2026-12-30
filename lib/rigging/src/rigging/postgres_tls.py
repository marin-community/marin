# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared PostgreSQL TLS/mTLS configuration and certificate reload cache for ``pg8000``.

``pg8000`` does not parse libpq query parameters (``sslmode``, ``sslrootcert``,
``sslcert``, ``sslkey``) itself and expects an ``ssl.SSLContext`` (or ``False``)
in ``connect_args["ssl_context"]``. This module normalizes PostgreSQL URLs for
``pg8000``, validates ``sslmode`` without silent plaintext downgrades, and caches
constructed ``ssl.SSLContext`` instances keyed by certificate file mtimes so
cert-manager rotations take effect on new connections.
"""

from __future__ import annotations

import os
import ssl
import threading
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SUPPORTED_SSLMODES = frozenset({"disable", "require", "verify-ca", "verify-full"})
_DOWNGRADE_SSLMODES = frozenset({"allow", "prefer"})
_LIBPQ_TLS_PARAMS = frozenset({"sslmode", "sslrootcert", "sslcert", "sslkey"})


def build_ssl_context(
    *,
    sslmode: str | None,
    sslrootcert: str | None,
    sslcert: str | None,
    sslkey: str | None,
) -> ssl.SSLContext:
    """Build an ``ssl.SSLContext`` implementing libpq TLS/mTLS semantics for ``pg8000``."""
    ctx = ssl.create_default_context(cafile=sslrootcert)
    if sslmode == "require" and sslrootcert is None:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    elif sslmode == "verify-ca":
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
    else:
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
    if sslcert is not None and sslkey is not None:
        ctx.load_cert_chain(certfile=sslcert, keyfile=sslkey)
    return ctx


class TlsContextCache:
    """Cache an ``ssl.SSLContext`` keyed by mounted file mtimes so rotated certs reload on new connections."""

    def __init__(
        self,
        *,
        sslmode: str | None,
        sslrootcert: str | None,
        sslcert: str | None,
        sslkey: str | None,
    ) -> None:
        self._sslmode = sslmode
        self._sslrootcert = sslrootcert
        self._sslcert = sslcert
        self._sslkey = sslkey
        self._lock = threading.Lock()
        self._cached_mtimes: tuple[int | None, int | None, int | None] | None = None
        self._cached_context: ssl.SSLContext | None = None

    def _file_mtimes(self) -> tuple[int | None, int | None, int | None]:
        return (
            os.stat(self._sslrootcert).st_mtime_ns if self._sslrootcert is not None else None,
            os.stat(self._sslcert).st_mtime_ns if self._sslcert is not None else None,
            os.stat(self._sslkey).st_mtime_ns if self._sslkey is not None else None,
        )

    def get_context(self) -> ssl.SSLContext:
        """Return a cached context when file mtimes match, or rebuild from disk after rotation."""
        mtimes = self._file_mtimes()
        with self._lock:
            if self._cached_context is not None and self._cached_mtimes == mtimes:
                return self._cached_context
            context = build_ssl_context(
                sslmode=self._sslmode,
                sslrootcert=self._sslrootcert,
                sslcert=self._sslcert,
                sslkey=self._sslkey,
            )
            self._cached_context = context
            self._cached_mtimes = mtimes
            return context


@dataclass(frozen=True)
class PreparedPg8000Connection:
    """Normalized URL, initial ``connect_args``, and optional reload cache for a ``pg8000`` engine."""

    url: str
    connect_args: dict[str, object]
    tls_cache: TlsContextCache | None


def prepare_pg8000_connection(
    url: str,
    *,
    sslrootcert: str | None = None,
    sslcert: str | None = None,
    sslkey: str | None = None,
) -> PreparedPg8000Connection:
    """Normalize a PostgreSQL URL for ``pg8000`` and prepare its TLS/mTLS ``connect_args``.

    Strips libpq ``sslmode``, ``sslrootcert``, ``sslcert``, and ``sslkey`` from the URL
    query and maps them to ``ssl_context``: ``disable`` sets ``ssl_context=False``;
    ``require`` without a CA encrypts without certificate verification; ``verify-ca``
    verifies the CA chain without hostname matching; ``verify-full`` or any supplied CA
    path enforces both CA and hostname verification; and ``sslcert`` + ``sslkey`` loads
    a client certificate chain for mTLS.

    Explicitly rejects ``sslmode=prefer`` and ``sslmode=allow`` because ``pg8000`` cannot
    negotiate TLS fallback and stripping them would silently downgrade to plaintext.
    """
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme in {"postgresql", "postgres"}:
        normalized_scheme = "postgresql+pg8000"
    elif scheme in {"postgresql+pg8000", "postgres+pg8000"}:
        normalized_scheme = "postgresql+pg8000"
    else:
        return PreparedPg8000Connection(url=url, connect_args={}, tls_cache=None)

    tls_params: dict[str, str | None] = {}
    remaining_query: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key in _LIBPQ_TLS_PARAMS:
            tls_params[key] = value.strip() or None
        else:
            remaining_query.append((key, value))

    raw_sslmode = tls_params.get("sslmode")
    sslmode = raw_sslmode.lower() if raw_sslmode is not None else None
    effective_rootcert = sslrootcert or tls_params.get("sslrootcert")
    effective_cert = sslcert or tls_params.get("sslcert")
    effective_key = sslkey or tls_params.get("sslkey")

    if sslmode in _DOWNGRADE_SSLMODES:
        raise ValueError(
            f"unsupported sslmode {sslmode!r}: pg8000 does not support plaintext TLS fallback; "
            f"use one of {sorted(SUPPORTED_SSLMODES)}"
        )
    if sslmode is not None and sslmode not in SUPPORTED_SSLMODES:
        raise ValueError(f"unsupported sslmode {sslmode!r}; expected one of {sorted(SUPPORTED_SSLMODES)}")
    if bool(effective_cert) != bool(effective_key):
        raise ValueError("sslcert and sslkey must both be set or both be unset")
    if sslmode == "disable" and any((effective_rootcert, effective_cert, effective_key)):
        raise ValueError("sslmode=disable cannot be combined with TLS certificate parameters")

    cleaned_url = urlunsplit((normalized_scheme, parts.netloc, parts.path, urlencode(remaining_query), parts.fragment))
    if sslmode == "disable":
        return PreparedPg8000Connection(url=cleaned_url, connect_args={"ssl_context": False}, tls_cache=None)
    if any((effective_rootcert, effective_cert, effective_key)):
        cache = TlsContextCache(
            sslmode=sslmode,
            sslrootcert=effective_rootcert,
            sslcert=effective_cert,
            sslkey=effective_key,
        )
        return PreparedPg8000Connection(
            url=cleaned_url,
            connect_args={"ssl_context": cache.get_context()},
            tls_cache=cache,
        )
    if sslmode in {"require", "verify-ca", "verify-full"}:
        ctx = build_ssl_context(sslmode=sslmode, sslrootcert=None, sslcert=None, sslkey=None)
        return PreparedPg8000Connection(url=cleaned_url, connect_args={"ssl_context": ctx}, tls_cache=None)
    return PreparedPg8000Connection(url=cleaned_url, connect_args={}, tls_cache=None)


def pg8000_url_and_connect_args(
    url: str,
    *,
    sslrootcert: str | None = None,
    sslcert: str | None = None,
    sslkey: str | None = None,
) -> tuple[str, dict[str, object]]:
    """Return ``(cleaned_url, connect_args)`` for a ``pg8000`` PostgreSQL connection."""
    prepared = prepare_pg8000_connection(url, sslrootcert=sslrootcert, sslcert=sslcert, sslkey=sslkey)
    return prepared.url, prepared.connect_args
