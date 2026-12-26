# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Minimal read-only HTTP preview server for Atlas v2 compat_probe and local inspection."""

import html
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.projection import (
    project_api_assessment,
    project_api_load_meta,
    project_api_source_statuses,
    project_api_sources,
    project_api_status,
)


def _resolve_load_id(db: AtlasDb, query_load_id: str | None, pinned_load_id: str | None) -> str | None:
    if query_load_id:
        return query_load_id
    if pinned_load_id:
        return pinned_load_id
    current = db.get_atlas_current()
    return current.load_id if current is not None else None


def _make_handler(db: AtlasDb, pinned_load_id: str | None) -> type[BaseHTTPRequestHandler]:
    class _AtlasHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(
            self,
            title: str,
            rows: list[tuple[str, str]],
            *,
            metrics_html: str = "",
            rows_html: str | None = None,
        ) -> None:
            tr_html = (
                rows_html
                if rows_html is not None
                else "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in rows)
            )
            doc = (
                f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>"
                f"<body><h1>{html.escape(title)}</h1>{metrics_html}"
                f"<table><tbody id='rows'>{tr_html}</tbody></table></body></html>"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(doc)))
            self.end_headers()
            self.wfile.write(doc)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path
            params = parse_qs(parsed.query)
            query_load_id = params.get("load_id", [None])[0]

            if route == "/healthz":
                self._send_json(200, {"ok": True})
                return

            load_id = _resolve_load_id(db, query_load_id, pinned_load_id)
            if load_id is None:
                self._send_json(404, {"error": "no active or pinned load_id"})
                return

            try:
                if route == "/":
                    sources = project_api_sources(db, load_id)["sources"]
                    avail = [s for s in sources if s.get("status") == "Available"]
                    total_examples = sum(int(s.get("task_count") or 0) for s in avail)
                    metrics_html = (
                        f"<div id='metric-sources'>{len(avail)}</div>"
                        f"<div id='metric-examples'>{total_examples}</div>"
                        f"<div id='metric-quality'>—</div>"
                        f"<div id='origin-tabs'>All ({len(avail)})</div>"
                        f"<div id='visible-count'>{len(avail)}</div>"
                    )
                    rows_parts = []
                    for s in sources:
                        grader_label = str(s.get("grader_type") or "Pending")
                        grading_env = s.get("grading_environment")
                        req_counts = grading_env.get("required_counts") if isinstance(grading_env, dict) else None
                        if isinstance(req_counts, dict) and req_counts:
                            grading_label = ", ".join(f"{k}:{v}" for k, v in sorted(req_counts.items()))
                        else:
                            grading_label = "NOT MEASURED"
                        rows_parts.append(
                            f"<tr><td>{html.escape(str(s['id']))}</td>"
                            f"<td>{html.escape(str(s['status']))}</td>"
                            f"<td class='grader-cell'>{html.escape(grader_label)}</td>"
                            f"<td class='grading-chips'>{html.escape(grading_label)}</td></tr>"
                        )
                    rows_html = "".join(rows_parts)
                    self._send_html("RL Data Atlas", [], metrics_html=metrics_html, rows_html=rows_html)
                    return
                if route == "/status.html":
                    status_payload = project_api_status(db, load_id)
                    rows = [(k, str(v)) for k, v in status_payload["status_counts"].items()]
                    self._send_html("Atlas Status", rows)
                    return
                if route == "/difficulty.html":
                    self._send_html("Atlas Difficulty", [("load_id", load_id)])
                    return
                if route == "/curriculum.html":
                    self._send_html("Atlas Curriculum", [("load_id", load_id)])
                    return
                if route == "/api/load-meta":
                    self._send_json(200, project_api_load_meta(db, load_id))
                    return
                if route == "/api/sources":
                    self._send_json(200, project_api_sources(db, load_id))
                    return
                if route == "/api/status":
                    self._send_json(200, project_api_status(db, load_id))
                    return
                if route == "/api/source-statuses":
                    self._send_json(200, project_api_source_statuses(db, load_id))
                    return
                if route == "/api/assessment":
                    source_id = params.get("source_id", [None])[0]
                    if not source_id:
                        self._send_json(400, {"error": "missing source_id query parameter"})
                        return
                    self._send_json(200, project_api_assessment(db, load_id, source_id))
                    return
                if route == "/api/difficulty":
                    seal = db.get_difficulty_seal(load_id)
                    self._send_json(200, {"load_id": load_id, "seals": [seal] if seal is not None else []})
                    return
                if route == "/api/curriculum":
                    self._send_json(200, {"load_id": load_id, "nodes": []})
                    return
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return

            self._send_json(404, {"error": f"unknown route: {route}"})

    return _AtlasHandler


class AtlasPreviewServer:
    """In-process read-only HTTP server serving Atlas v2 API routes from an AtlasDb."""

    def __init__(
        self, db: AtlasDb, *, pinned_load_id: str | None = None, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        self._httpd = ThreadingHTTPServer((host, port), _make_handler(db, pinned_load_id))
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
        return f"http://{host_str}:{port}"

    def start(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class LocalAtlasServerFactory:
    """EphemeralServerFactory booting a real localhost AtlasPreviewServer pinned to load_id."""

    def __init__(self, db: AtlasDb) -> None:
        self._db = db

    @contextmanager
    def start(self, *, pinned_load_id: str) -> Iterator[str]:
        server = AtlasPreviewServer(self._db, pinned_load_id=pinned_load_id)
        base_url = server.start()
        try:
            yield base_url
        finally:
            server.stop()
