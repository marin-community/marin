# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Release Stage 2 (compat_probe) and Release Stage 3 (Marina deploy) adapters."""

import json
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from experiments.post_training.atlas_v2.release.compat_probe import (
    ApiProbeReport,
    StaticAssetReport,
)

DEFAULT_API_ROUTES: tuple[str, ...] = (
    "/api/sources",
    "/api/status",
    "/api/difficulty",
    "/api/curriculum",
    "/api/load-meta",
)
_REV_RE = re.compile(r"\b(v\d+)\b")

HttpGetFn = Callable[[str], tuple[int, bytes]]
CommandFn = Callable[[Sequence[str]], tuple[int, str, str]]


def _default_http_get(url: str) -> tuple[int, bytes]:
    with urlopen(url, timeout=15) as resp:
        return int(resp.status), resp.read()


def _default_command(argv: Sequence[str]) -> tuple[int, str, str]:
    proc = subprocess.run(list(argv), check=False, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


class DistMeasurementAssetValidator:
    """Validates static dist/measurements/*.json assets (blocking HTML/401 corruption)."""

    def __init__(
        self,
        dist_dir: Path,
        *,
        required_keys_by_file: dict[str, Sequence[str]] | None = None,
    ) -> None:
        self._dist_dir = dist_dir
        self._required_keys = required_keys_by_file or {}

    def validate(self, app_sha: str) -> StaticAssetReport:
        measurements_dir = self._dist_dir / "measurements"
        if not measurements_dir.exists():
            return StaticAssetReport(ok=True, checked_files=0, errors=[])

        json_files = sorted(measurements_dir.glob("*.json"))
        errors: list[str] = []
        for path in json_files:
            raw = path.read_text(encoding="utf-8", errors="replace").lstrip()
            if raw.lower().startswith(("<!doctype", "<html")):
                errors.append(f"{path.name}: HTML error body detected instead of JSON")
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}: invalid JSON ({exc})")
                continue
            if not isinstance(parsed, dict):
                errors.append(f"{path.name}: expected top-level JSON object")
                continue
            for req_key in self._required_keys.get(path.name, ()):
                if req_key not in parsed:
                    errors.append(f"{path.name}: missing required key {req_key!r}")

        return StaticAssetReport(ok=not errors, checked_files=len(json_files), errors=errors)


class HttpApiProber:
    """Probes Atlas API routes against an ephemeral server pinned to a staged load_id."""

    def __init__(
        self,
        *,
        http_get: HttpGetFn = _default_http_get,
        routes: Sequence[str] = DEFAULT_API_ROUTES,
    ) -> None:
        self._http_get = http_get
        self._routes = tuple(routes)

    def probe(self, *, base_url: str, live_counts: dict[str, int]) -> ApiProbeReport:
        errors: list[str] = []
        checked: list[str] = []
        available_sources = 0

        for route in self._routes:
            url = f"{base_url.rstrip('/')}{route}"
            try:
                status, body = self._http_get(url)
            except Exception as exc:
                errors.append(f"{route}: request error ({exc})")
                continue
            checked.append(route)
            if status != 200:
                errors.append(f"{route}: HTTP {status}")
                continue
            try:
                payload: Any = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"{route}: invalid JSON response ({exc})")
                continue
            if route == "/api/sources" and isinstance(payload, dict):
                rows = payload.get("sources")
                if isinstance(rows, list):
                    available_sources = len(rows)

        live_avail = int(live_counts.get("available_sources", 0))
        if available_sources == 0 and live_avail > 0:
            errors.append(f"/api/sources returned 0 sources while live has {live_avail}")

        return ApiProbeReport(
            ok=not errors,
            routes_checked=checked,
            available_sources=available_sources,
            errors=errors,
        )


class SubprocessMarinaDeployer:
    """MarinaClient adapter wrapping `uv run marina release` and rollback commands."""

    def __init__(self, *, app_dir: Path, run_cmd: CommandFn = _default_command) -> None:
        self._app_dir = app_dir
        self._run_cmd = run_cmd

    def release_app(self, *, app: str, app_sha: str) -> str:
        code, stdout, stderr = self._run_cmd(["uv", "run", "marina", "release", str(self._app_dir)])
        if code != 0:
            raise RuntimeError(f"marina release failed for {app}@{app_sha[:10]}: {stderr.strip()}")
        match = _REV_RE.search(stdout)
        return match.group(1) if match else f"rev-{app_sha[:8]}"

    def rollback_app(self, *, app: str, revision: str) -> None:
        code, _, stderr = self._run_cmd(["uv", "run", "marina", "apps", "rollback", app, revision])
        if code != 0:
            raise RuntimeError(f"marina rollback failed for {app} -> {revision}: {stderr.strip()}")
