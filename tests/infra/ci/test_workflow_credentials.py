# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Credential boundary for Actions workflows that execute repository tests."""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
TEST_WORKFLOWS = (
    "unified-unit.yaml",
    "marin-integration.yaml",
    "marin-skyrl-cpu-nightly.yaml",
    "rust-checks.yaml",
    "shared-grader-unit.yaml",
)


@pytest.mark.parametrize("filename", TEST_WORKFLOWS)
def test_hosted_jobs_run_without_provider_credentials(filename):
    workflow = yaml.safe_load((WORKFLOWS / filename).read_text())
    # Only the isolated notification action may receive the Slack webhook.
    if filename == "unified-unit.yaml":
        (notify,) = workflow["jobs"]["notify_slow_tests"]["steps"]
        assert notify["uses"].startswith("marin-community/marin-style/actions/notify-slack@")
        assert notify["with"].pop("webhook-url") == "${{ secrets.SLACK_WEBHOOK_URL }}"

    for job in workflow["jobs"].values():
        assert job["runs-on"] in {"ubuntu-latest", "ubuntu-24.04"}
        permissions = job.get("permissions", workflow["permissions"])
        assert isinstance(permissions, dict)
        assert all(scope in {"contents", "pull-requests"} and level == "read" for scope, level in permissions.items())
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False

    # Scan expressions in every field, including job- and workflow-level env.
    expressions = re.findall(r"\${{(.*?)}}", yaml.safe_dump(workflow), flags=re.DOTALL)
    assert all(not re.search(r"\bsecrets\b", expr, re.IGNORECASE) for expr in expressions)
