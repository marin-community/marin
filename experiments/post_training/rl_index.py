# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read and write stored attempt summaries through the RL Progress applet."""

import json
import logging
from urllib.parse import urlparse

from finestore.rl.rl_progress import RL_PROGRESS_URL, AttemptSummary, ControlHealth, attempt_url

_APPLET = urlparse(RL_PROGRESS_URL)
APPLET_ID = _APPLET.path.split("/")[2]
_RUNS_PATH = _APPLET.path + "api/runs"
logger = logging.getLogger(__name__)


def _app(service_url: str | None) -> tuple[str, str]:
    from marina import client  # noqa: PLC0415 - read Marina dependencies at the launcher boundary

    if service_url is None:
        return f"{_APPLET.scheme}://{_APPLET.netloc}", RL_PROGRESS_URL
    details = client.marina_request(service_url, "GET", f"/api/marina/applets/{APPLET_ID}")
    origin = client.applet_origin(service_url, details["authenticated_url"])
    return origin, origin + _APPLET.path


def list_attempts(service_url: str | None = None) -> list[AttemptSummary]:
    """Read the validated attempt index from the configured Marina service."""
    from marina import client  # noqa: PLC0415 - read Marina dependencies at the launcher boundary

    origin, _ = _app(service_url)
    response = client.marina_request(origin, "GET", _RUNS_PATH)
    skipped = response.get("skipped_records", ())
    if skipped:
        logger.warning("Marina run index omitted %d invalid records", len(skipped))
    return [AttemptSummary.model_validate_json(json.dumps(row)) for row in response["runs"]]


def publish_result(summary: AttemptSummary, service_url: str | None = None) -> str:
    """Upsert a native attempt and return its verified dashboard URL."""
    from marina import client  # noqa: PLC0415 - read Marina dependencies at the launcher boundary

    origin, url = _app(service_url)
    served = client.marina_request(origin, "POST", _RUNS_PATH, json_body=summary.model_dump(mode="json"))
    if not isinstance(served, dict) or (served.get("run_id"), served.get("attempt_id")) != (
        summary.run_id,
        summary.attempt_id,
    ):
        raise RuntimeError(f"Published attempt {summary.run_id}/{summary.attempt_id} has a different returned identity")
    return attempt_url(summary.run_id, summary.attempt_id, applet_url=url)


def publish_control_health(report: ControlHealth) -> None:
    """Store observed schedule and handoff facts from the main control workflow."""
    from marina import client  # noqa: PLC0415 - read Marina dependencies at the launcher boundary

    try:
        origin, _ = _app(None)
        client.marina_request(
            origin, "POST", _APPLET.path + "api/control-health", json_body=report.model_dump(mode="json")
        )
    except (OSError, client.MarinaRequestError) as error:
        logger.warning(
            "Control health publication failed for %s/%s: %s", report.model, report.preset, type(error).__name__
        )
