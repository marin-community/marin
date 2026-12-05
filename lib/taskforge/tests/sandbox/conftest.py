# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local object-store transport for image archive and build tests."""

import hashlib
import http.server
import threading
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager

import pytest


class FakeObjectStore:
    """A path-style S3 fake: multipart uploads, GETs and DELETEs over plain HTTP."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, dict[int, bytes]] = {}
        self.deleted: list[str] = []
        self.started = 0

    @contextmanager
    def serve(self) -> Iterator[str]:
        store = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length else b""

            def do_POST(self) -> None:
                query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query, keep_blank_values=True)
                key = self.path.split("?")[0].lstrip("/")
                if "uploads" in query:
                    store.started += 1
                    upload_id = f"upload-{store.started}"
                    store.uploads[upload_id] = {}
                    body = (
                        '<?xml version="1.0"?><InitiateMultipartUploadResult>'
                        f"<UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif "uploadId" in query:
                    upload_id = query["uploadId"][0]
                    parts = store.uploads.pop(upload_id, {})
                    store.objects[key] = b"".join(parts[number] for number in sorted(parts))
                    body = b'<?xml version="1.0"?><CompleteMultipartUploadResult/>'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(400)
                    self.end_headers()

            def do_PUT(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                key = parsed.path.lstrip("/")
                body = self._body()
                if "partNumber" in query:
                    store.uploads[query["uploadId"][0]][int(query["partNumber"][0])] = body
                    self.send_response(200)
                    self.send_header("ETag", f'"{hashlib.sha256(body).hexdigest()}"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    store.objects[key] = body
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def do_GET(self) -> None:
                key = urllib.parse.urlparse(self.path).path.lstrip("/")
                body = store.objects.get(key)
                if body is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                for offset in range(0, len(body), 8 * 1024 * 1024):
                    self.wfile.write(body[offset : offset + (8 * 1024 * 1024)])

            def do_DELETE(self) -> None:
                key = urllib.parse.urlparse(self.path).path.lstrip("/")
                store.deleted.append(key)
                store.objects.pop(key, None)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - HTTP handler signature
                pass

        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join(timeout=5)


@pytest.fixture
def object_store() -> Iterator[str]:
    with FakeObjectStore().serve() as endpoint:
        yield endpoint
