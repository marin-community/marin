# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Live Iris job status and finelog logs for evaldash.

When ``MARINA_IRIS_URL`` or ``MARINA_FINELOG_URL`` are configured, RPCs target those URLs
directly, attaching Cloudflare Access service-token headers (for Iris) and Ed25519 JWT
bearer tokens (for Finelog) whenever the corresponding credentials are configured. Otherwise
internal IPs are resolved from GCE instance filters and cached briefly. RPCs use the
generated Connect clients and protobuf messages; successful responses are serialized with
protobuf's canonical JSON conversion.

When a backend is unreachable, discovery or RPC failures become reachable=False payloads so
the dashboard can show recorded fallback data instead of failing the whole run-detail request.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from connectrpc.errors import ConnectError
from finelog.rpc import logging_pb2
from finelog.rpc.logging_connect import LogServiceClientSync
from google.protobuf.json_format import MessageToDict
from google.protobuf.message import Message
from iris.rpc import controller_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from marina.discovery import resolve_internal_ip
from marina.finelog_auth import finelog_jwt_interceptors, finelog_url_from_env
from rigging.auth import CfAccessServiceTokenInjector
from rigging.secrets import get_secret

logger = logging.getLogger(__name__)

PROJECT = "hai-gcp-models"
ZONE = "us-central1-a"

MARINA_IRIS_URL_ENV = "MARINA_IRIS_URL"
IRIS_CF_ACCESS_CLIENT_ID_ENV = "IRIS_CF_ACCESS_CLIENT_ID"
IRIS_CF_ACCESS_CLIENT_SECRET_ENV = "IRIS_CF_ACCESS_CLIENT_SECRET"

CONTROLLER_FILTER = "labels.iris-marin-controller=true AND status=RUNNING"
CONTROLLER_PORT = 10000
FINELOG_FILTER = "name = finelog-marin"
FINELOG_PORT = 10001

IP_CACHE_TTL = 300.0
RPC_TIMEOUT = 4.0

ResponseT = TypeVar("ResponseT")


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:400]


def _message_dict(message: Message) -> dict:
    return MessageToDict(
        message,
        preserving_proto_field_name=True,
        always_print_fields_with_no_presence=True,
    )


@dataclass
class _CachedIp:
    ip: str
    expires_at: float


class ClusterGateway:
    """Resolve Iris/Finelog endpoints and query them through generated Connect clients."""

    def __init__(
        self,
        *,
        timeout: float = RPC_TIMEOUT,
        ip_ttl: float = IP_CACHE_TTL,
        iris_url: str | None = None,
        iris_cf_client_id: str | None = None,
        iris_cf_client_secret: str | None = None,
        finelog_url: str | None = None,
        finelog_interceptors: tuple = (),
    ) -> None:
        self._timeout_ms = int(timeout * 1000)
        self._ip_ttl = ip_ttl
        self._lock = threading.Lock()
        self._ips: dict[str, _CachedIp] = {}
        self._iris_url = (iris_url or "").strip().rstrip("/") or None
        self._iris_interceptors: tuple = (
            (CfAccessServiceTokenInjector(client_id=iris_cf_client_id, client_secret=iris_cf_client_secret),)
            if iris_cf_client_id and iris_cf_client_secret
            else ()
        )
        self._finelog_url = (finelog_url or "").strip().rstrip("/") or None
        self._finelog_interceptors: tuple = tuple(finelog_interceptors)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        timeout: float = RPC_TIMEOUT,
        ip_ttl: float = IP_CACHE_TTL,
    ) -> ClusterGateway:
        """Resolve Iris and Finelog URLs and credentials once from the process environment."""
        env = os.environ if environ is None else environ
        if environ is not None:
            client_id = (env.get(IRIS_CF_ACCESS_CLIENT_ID_ENV) or "").strip() or None
            client_secret = (env.get(IRIS_CF_ACCESS_CLIENT_SECRET_ENV) or "").strip() or None
        else:
            client_id = get_secret(IRIS_CF_ACCESS_CLIENT_ID_ENV)
            client_secret = get_secret(IRIS_CF_ACCESS_CLIENT_SECRET_ENV)
        return cls(
            timeout=timeout,
            ip_ttl=ip_ttl,
            iris_url=env.get(MARINA_IRIS_URL_ENV),
            iris_cf_client_id=client_id,
            iris_cf_client_secret=client_secret,
            finelog_url=finelog_url_from_env(environ=env),
            finelog_interceptors=finelog_jwt_interceptors(environ=environ),
        )

    def _resolve(self, instance_filter: str, port: int) -> str:
        now = time.monotonic()
        with self._lock:
            cached = self._ips.get(instance_filter)
            if cached is not None and cached.expires_at > now:
                return f"http://{cached.ip}:{port}"
        ip = resolve_internal_ip(PROJECT, ZONE, instance_filter, timeout=self._timeout_ms / 1000)
        with self._lock:
            self._ips[instance_filter] = _CachedIp(ip, now + self._ip_ttl)
        logger.info("resolved %s to %s", instance_filter, ip)
        return f"http://{ip}:{port}"

    def _invalidate(self, instance_filter: str) -> None:
        with self._lock:
            self._ips.pop(instance_filter, None)

    def _call(
        self,
        explicit_url: str | None,
        instance_filter: str,
        port: int,
        rpc: Callable[[str], ResponseT],
    ) -> ResponseT:
        """Run one RPC against ``explicit_url``, or re-resolve GCE once after a ConnectError."""
        if explicit_url is not None:
            return rpc(explicit_url)
        for attempt in range(2):
            address = self._resolve(instance_filter, port)
            try:
                return rpc(address)
            except ConnectError:
                self._invalidate(instance_filter)
                if attempt == 1:
                    raise
        raise AssertionError("unreachable")

    def job_status(self, job_path: str) -> dict:
        """Return canonical protobuf JSON for one Iris job and its tasks."""

        def fetch(address: str):
            client = ControllerServiceClientSync(
                address=address,
                timeout_ms=self._timeout_ms,
                interceptors=self._iris_interceptors,
            )
            try:
                status = client.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=job_path))
                tasks = client.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=job_path))
                return status.job, tasks.tasks
            finally:
                client.close()

        try:
            job, tasks = self._call(self._iris_url, CONTROLLER_FILTER, CONTROLLER_PORT, fetch)
        except Exception as exc:
            logger.info("iris controller unreachable for %s: %s", job_path, exc)
            return {
                "reachable": False,
                "error": f"iris controller unreachable — {_describe(exc)}",
                "job": None,
                "tasks": [],
            }
        return {
            "reachable": True,
            "error": None,
            "job": _message_dict(job),
            "tasks": [_message_dict(task) for task in tasks],
        }

    def fetch_logs(self, job_path: str, *, max_lines: int, substring: str | None) -> dict:
        """Return canonical protobuf JSON for the latest finelog entries under one Iris job."""
        source = f"{job_path.rstrip('/')}/"
        request = logging_pb2.FetchLogsRequest(
            source=source,
            match_scope=logging_pb2.MATCH_SCOPE_PREFIX,
            max_lines=max_lines,
            tail=True,
            substring=substring or "",
        )

        def fetch(address: str):
            client = LogServiceClientSync(
                address=address,
                timeout_ms=self._timeout_ms,
                interceptors=self._finelog_interceptors,
            )
            try:
                return client.fetch_logs(request)
            finally:
                client.close()

        try:
            response = self._call(self._finelog_url, FINELOG_FILTER, FINELOG_PORT, fetch)
        except Exception as exc:
            logger.info("finelog unreachable for %s: %s", source, exc)
            return {
                "reachable": False,
                "error": f"finelog unreachable — {_describe(exc)}",
                "source": source,
                "entries": [],
            }
        return {
            "reachable": True,
            "error": None,
            "source": source,
            "entries": [_message_dict(entry) for entry in response.entries],
        }
