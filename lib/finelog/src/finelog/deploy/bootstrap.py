# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared deployment constants and health-probe helpers for Finelog."""

CACHE_DIR = "/var/cache/finelog"

# `/health` answers 200 whenever the process is listening; the body says whether
# its namespaces accept rows (`rust/src/server/ingest_health.rs`). A namespace
# whose registration is `pending` is still starting up; `failed` is terminal for
# the running binary, so a deploy gate stops waiting on it.
HEALTH_OK = "ok"
REGISTRATION_FAILED = "registration failed"


def health_probe_command(port: int) -> str:
    """The shell command a deploy gate runs to read `/health` from the server's own host."""
    return f"curl -sf -m 5 http://localhost:{port}/health"
