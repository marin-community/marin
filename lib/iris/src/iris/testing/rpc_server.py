# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ephemeral HTTP boundaries for tests of the generated RPC bindings."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Thread
from wsgiref.simple_server import make_server
from wsgiref.types import WSGIApplication


@contextmanager
def serving_rpc(application: WSGIApplication) -> Iterator[str]:
    """Serve an application on an ephemeral loopback port for one test scope."""
    with make_server("127.0.0.1", 0, application) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=5)
