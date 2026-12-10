# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Live Iris job status and Finelog logs for EvalDash.

RPCs target ``MARINA_IRIS_URL`` (with optional Cloudflare Access service-token headers) and
``MARINA_FINELOG_URL`` (with optional Ed25519 JWT bearer tokens) using the generated Connect
clients and protobuf messages; successful responses are serialized with protobuf's canonical
JSON conversion.

When a backend is unconfigured or unreachable, failures become ``reachable=False`` payloads so
the dashboard can show recorded fallback data instead of failing the whole run-detail request.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from finelog.rpc import logging_pb2
from finelog.rpc.logging_connect import LogServiceClientSync
from google.protobuf.json_format import MessageToDict
from google.protobuf.message import Message
from iris.rpc import controller_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from marina.finelog_auth import MARINA_FINELOG_URL_ENV, finelog_jwt_interceptors, finelog_url_from_env
from rigging.auth import CfAccessServiceTokenInjector
from rigging.secrets import get_secret

logger = logging.getLogger(__name__)

MARINA_IRIS_URL_ENV = "MARINA_IRIS_URL"
IRIS_CF_ACCESS_CLIENT_ID_ENV = "IRIS_CF_ACCESS_CLIENT_ID"
IRIS_CF_ACCESS_CLIENT_SECRET_ENV = "IRIS_CF_ACCESS_CLIENT_SECRET"

RPC_TIMEOUT = 4.0


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:400]


def _message_dict(message: Message) -> dict:
    return MessageToDict(
        message,
        preserving_proto_field_name=True,
        always_print_fields_with_no_presence=True,
    )


class ClusterGateway:
    """Query Iris and Finelog endpoints directly through generated Connect clients."""

    def __init__(
        self,
        *,
        timeout: float = RPC_TIMEOUT,
        iris_url: str | None = None,
        iris_cf_client_id: str | None = None,
        iris_cf_client_secret: str | None = None,
        finelog_url: str | None = None,
        finelog_interceptors: tuple = (),
    ) -> None:
        self._timeout_ms = int(timeout * 1000)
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
            iris_url=env.get(MARINA_IRIS_URL_ENV),
            iris_cf_client_id=client_id,
            iris_cf_client_secret=client_secret,
            finelog_url=finelog_url_from_env(environ=env),
            finelog_interceptors=finelog_jwt_interceptors(environ=environ),
        )

    def job_status(self, job_path: str) -> dict:
        """Return canonical protobuf JSON for one Iris job and its tasks."""
        if self._iris_url is None:
            return {
                "reachable": False,
                "error": f"{MARINA_IRIS_URL_ENV} is not configured",
                "job": None,
                "tasks": [],
            }
        client = ControllerServiceClientSync(
            address=self._iris_url,
            timeout_ms=self._timeout_ms,
            interceptors=self._iris_interceptors,
        )
        try:
            status = client.get_job_status(controller_pb2.Controller.GetJobStatusRequest(job_id=job_path))
            tasks = client.list_tasks(controller_pb2.Controller.ListTasksRequest(job_id=job_path))
            job, task_list = status.job, tasks.tasks
        except Exception as exc:
            logger.info("iris controller unreachable for %s: %s", job_path, exc)
            return {
                "reachable": False,
                "error": f"iris controller unreachable — {_describe(exc)}",
                "job": None,
                "tasks": [],
            }
        finally:
            client.close()
        return {
            "reachable": True,
            "error": None,
            "job": _message_dict(job),
            "tasks": [_message_dict(task) for task in task_list],
        }

    def fetch_logs(self, job_path: str, *, max_lines: int, substring: str | None) -> dict:
        """Return a reachability payload with canonical protobuf JSON entries for one Iris job."""
        source = f"{job_path.rstrip('/')}/"
        if self._finelog_url is None:
            return {
                "reachable": False,
                "error": f"{MARINA_FINELOG_URL_ENV} is not configured",
                "source": source,
                "entries": [],
            }
        request = logging_pb2.FetchLogsRequest(
            source=source,
            match_scope=logging_pb2.MATCH_SCOPE_PREFIX,
            max_lines=max_lines,
            tail=True,
            substring=substring or "",
        )
        client = LogServiceClientSync(
            address=self._finelog_url,
            timeout_ms=self._timeout_ms,
            interceptors=self._finelog_interceptors,
        )
        try:
            response = client.fetch_logs(request)
        except Exception as exc:
            logger.info("finelog unreachable for %s: %s", source, exc)
            return {
                "reachable": False,
                "error": f"finelog unreachable — {_describe(exc)}",
                "source": source,
                "entries": [],
            }
        finally:
            client.close()
        return {
            "reachable": True,
            "error": None,
            "source": source,
            "entries": [_message_dict(entry) for entry in response.entries],
        }
