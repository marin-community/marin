# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Credential boundaries for the Actions runners that execute repository tests."""

import re
from pathlib import Path

import pytest
import yaml

from infra.ci.select_tests import TEST_WORKFLOWS

ROOT = Path(__file__).resolve().parents[3]
SLACK_ACTION = "marin-community/marin-style/actions/notify-slack@4b2fc2b0ec0bb9ad1304ef76936eb68e97f893cb"


@pytest.mark.parametrize("path", TEST_WORKFLOWS, ids=lambda path: Path(path).stem)
def test_workflow_credentials(path):
    workflow = yaml.safe_load((ROOT / path).read_text())
    # PyYAML's default loader interprets the unquoted YAML key `on` as True.
    triggers = workflow.get("on", workflow.get(True))
    events = {triggers} if isinstance(triggers, str) else set(triggers)
    assert not events.intersection({"pull_request_target", "workflow_run"})
    jobs = workflow["jobs"]
    if Path(path).name == "unified-unit.yaml":
        notify = jobs["notify_slow_tests"]
        assert notify["needs"] == "slow"
        assert notify["if"] == "${{ always() && github.event_name == 'schedule' && needs.slow.result == 'failure' }}"
        assert notify["permissions"] == {}
        (step,) = notify["steps"]
        assert step["uses"] == SLACK_ACTION
        assert step["with"].pop("webhook-url") == "${{ secrets.SLACK_WEBHOOK_URL }}"

    for job in jobs.values():
        assert "environment" not in job and "uses" not in job and "secrets" not in job
        assert job["runs-on"] in {"ubuntu-latest", "ubuntu-24.04"}
        permissions = job.get("permissions", workflow.get("permissions"))
        assert isinstance(permissions, dict)
        assert all(scope in {"contents", "pull-requests"} and level == "read" for scope, level in permissions.items())
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
                assert "token" not in step["with"]

    expressions = re.findall(r"\$\{\{(.*?)}}", yaml.safe_dump(workflow), flags=re.DOTALL)
    for expr in expressions:
        assert not re.search(r"\bsecrets\b|github\s*(?:\.\s*token\b|\[\s*['\"]token)|toJSON\(\s*github\s*\)", expr, re.I)
