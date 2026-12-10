# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TLS constants and CA-aware HTTP client helper for Iris controller RPCs.

In-cluster CoreWeave task Pods, init containers, and logship sidecars trust the
controller's internal OpenBao CA via ``IRIS_TLS_CA_FILE`` without overriding
``SSL_CERT_FILE`` (which would replace the system trust store and break public
HTTPS to Hugging Face, PyPI, GitHub, W&B, and object storage).
"""

import os
import threading
from pathlib import Path
from urllib.parse import urlparse

from pyqwest import SyncClient, SyncHTTPTransport

IRIS_TLS_CA_FILE_ENV = "IRIS_TLS_CA_FILE"

CONTROLLER_TLS_DIR = "/etc/iris/tls"
CONTROLLER_TLS_CERT_FILE = f"{CONTROLLER_TLS_DIR}/tls.crt"
CONTROLLER_TLS_KEY_FILE = f"{CONTROLLER_TLS_DIR}/tls.key"

CONTROLLER_CA_DIR = "/etc/iris/ca"
CONTROLLER_CA_FILE = f"{CONTROLLER_CA_DIR}/ca.crt"

_IN_CLUSTER_SUFFIXES = (".svc.cluster.local", ".svc")
_CONTROLLER_ADDR_ENVS = ("IRIS_CONTROLLER_ADDRESS", "IRIS_CONTROLLER_URL")

_cache_lock = threading.Lock()
_client_cache: dict[Path, tuple[int, int, SyncClient]] = {}


def _origin(url: str) -> tuple[str, str, int | None] | None:
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.hostname:
        return None
    return (parsed.scheme.lower(), parsed.hostname.lower(), parsed.port)


def _uses_ambient_internal_ca(address: str) -> bool:
    """Return True when ``address`` targets the in-cluster controller rather than a public HTTPS origin."""
    target = _origin(address)
    if target is None:
        return False
    _, hostname, _ = target
    if hostname.endswith(_IN_CLUSTER_SUFFIXES):
        return True
    for env_name in _CONTROLLER_ADDR_ENVS:
        env_url = os.environ.get(env_name, "").strip()
        if env_url and _origin(env_url) == target:
            return True
    return False


def controller_http_client(address: str) -> SyncClient | None:
    """Return a CA-pinned ``pyqwest.SyncClient`` for in-cluster HTTPS controller URLs, or ``None``.

    Returns ``None`` (letting ``connectrpc`` use its shared default transport) when
    ``address`` is not ``https://``, does not target an in-cluster ``.svc`` /
    ``.svc.cluster.local`` host or ``IRIS_CONTROLLER_ADDRESS``, or ``IRIS_TLS_CA_FILE``
    is unset. Public Let's Encrypt controllers (e.g. ``https://iris.oa.dev``) keep
    the default public root store.
    """
    if not address.startswith("https://") or not _uses_ambient_internal_ca(address):
        return None
    resolved = os.environ.get(IRIS_TLS_CA_FILE_ENV, "").strip()
    if not resolved:
        return None

    path = Path(resolved)
    stat = path.stat()
    key = (stat.st_mtime_ns, stat.st_size)
    with _cache_lock:
        cached = _client_cache.get(path)
        if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
            return cached[2]
        ca_pem = path.read_bytes()
        client = SyncClient(SyncHTTPTransport(tls_ca_cert=ca_pem))
        _client_cache[path] = (key[0], key[1], client)
        return client
