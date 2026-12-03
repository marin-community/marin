# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the Ortet GLM relay to us-central2 difficulty children.

The relay's registered address is CoreWeave-private, and every Iris proxy hop
strips caller ``Authorization`` while the relay requires its own bearer, so
campaign children (GCP us-central2, pinned there by the regional ledger and
TPU pools) can neither dial the relay directly nor send it a credential through
the proxy chain. This job runs on the relay's cluster, injects the relay bearer
server-side, and registers a dot-free endpoint name — the hub's native proxy
decodes ``/proxy/`` names by replacing every dot with a slash, so names like
``glm-5.3`` are unaddressable through it.

Children reach the forwarder through the hub proxy path
``http://<IRIS_CONTROLLER_ADDRESS>/proxy/benfeuer.difficulty-glm-forwarder.glm53/v1/...``
as anonymous admin via the hub's trusted CIDRs, so the forwarder needs no
caller credential. It is an HTTP conduit with a fixed injected credential: it
forwards method, path, query and body to the relay and copies the relay's
status, content type and body back. A relay transport failure answers a
synthesized 502 so proxy hops and clients see a clean upstream failure
instead of a hang.
"""

import argparse
import logging
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import EndpointAccess
from rigging.connect import proxy_path
from rigging.secrets import require_secret

from experiments.post_training.glm import (
    GLM_BULK_TOKEN_ENV,
    GLM_MODEL,
    resolve_glm_base_url,
)
from experiments.post_training.task_curation.difficulty_provider import (
    MODEL_REQUEST_TIMEOUT,
    bearer_headers,
)

LOGGER = logging.getLogger(__name__)

FORWARDER_ENDPOINT_NAME = "glm53"
"""Dot-free endpoint segment; see the module docstring for why it must not contain a dot."""

FORWARDER_PROXY_TIMEOUT_SECONDS = 1800.0
"""Per-endpoint proxy timeout covering the longest difficulty completion plus retries."""

FORWARDER_JOB = "/benfeuer/difficulty-glm-forwarder"
FORWARDER_ENDPOINT = f"{FORWARDER_JOB}/{FORWARDER_ENDPOINT_NAME}"


class ForwarderHTTPServer(ThreadingHTTPServer):
    daemon_threads = True


def forwarder_handler(upstream_root: str, bearer: str) -> type[BaseHTTPRequestHandler]:
    headers = bearer_headers(bearer)
    upstream = httpx.Client(headers=headers, timeout=MODEL_REQUEST_TIMEOUT)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format, *args):
            LOGGER.debug("forwarder %s %s", self.command, self.path)

        def _respond(self, status: int, content: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def _forward(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else None
            try:
                response = upstream.request(
                    self.command,
                    f"{upstream_root}{self.path}",
                    content=body,
                    headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                )
            except httpx.HTTPError as error:
                LOGGER.warning(
                    "Relay transport failed for %s %s: %s: %s",
                    self.command,
                    self.path,
                    type(error).__name__,
                    str(error)[:200],
                )
                self._respond(
                    502,
                    b'{"error":{"type":"relay_transport_failed","message":"the GLM relay did not answer"}}',
                    "application/json",
                )
                return
            self._respond(
                response.status_code,
                response.content,
                response.headers.get("Content-Type", "application/json"),
            )

        do_GET = _forward
        do_POST = _forward
        do_DELETE = _forward

    return Handler


def job_advertise_host() -> str:
    info = get_job_info()
    if info is None or not info.advertise_host:
        raise RuntimeError("The forwarder requires an in-job advertise host")
    return info.advertise_host


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--relay-job",
        required=True,
        help=(
            "The relay's stable registered endpoint prefix, e.g. /muchanem/glm53-relay — "
            "NOT the relay's generation job id (the -e generation registers its endpoints "
            "under the stable prefix, so a generation id resolves to nothing)."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    bearer = require_secret(GLM_BULK_TOKEN_ENV)
    # resolve_glm_base_url returns the relay's OpenAI root ending in /v1; the forwarder
    # maps its own request path verbatim onto the relay root, so drop the suffix here.
    upstream_root = resolve_glm_base_url(args.relay_job).rstrip("/").removesuffix("/v1")
    ctx = iris_ctx()
    if ctx.client is None:
        raise RuntimeError("The forwarder requires an in-job Iris client")
    port = ctx.get_port("http") if ctx.ports else 0
    server = ForwarderHTTPServer(("0.0.0.0", port), forwarder_handler(upstream_root, bearer))
    address = f"http://{job_advertise_host()}:{server.server_address[1]}"
    metadata = {
        "model": GLM_MODEL,
        "kind": "glm-relay-forwarder",
        "proxy_timeout_seconds": str(FORWARDER_PROXY_TIMEOUT_SECONDS),
    }
    with ctx.registry.registered(
        FORWARDER_ENDPOINT_NAME,
        address,
        metadata,
        access=EndpointAccess.ENDPOINT_ACCESS_PRIVATE,
    ):
        LOGGER.info(
            "DIFFICULTY_GLM_FORWARDER_READY endpoint=%s address=%s upstream=%s proxy_path=%s",
            FORWARDER_ENDPOINT,
            address,
            upstream_root,
            proxy_path(FORWARDER_ENDPOINT),
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
