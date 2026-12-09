# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Credential boundaries for workflows that execute pull-request code or tests."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github" / "workflows"
# These operational workflows have separate identities. They must not gain a PR build trigger.
OPERATIONAL_WORKFLOWS = {
    "ops-cache-retention.yaml",
    "ops-codehealth-refinement.yaml",
    "ops-docker-images.yaml",
    "ops-external-dependencies.yaml",
    "ops-fork-ferry.yaml",
    "ops-native-package-dependencies.yaml",
    "ops-nightshift-cleanup.yaml",
    "ops-nightshift-doc-drift.yaml",
    "ops-stale.yaml",
}
SLACK_ACTION = "marin-community/marin-style/actions/notify-slack@4b2fc2b0ec0bb9ad1304ef76936eb68e97f893cb"
RELEASE_RUNNER = "${{ matrix.os == 'macos-15' && 'macos-15' || 'ubuntu-latest' }}"


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.y*ml")), ids=lambda path: path.name)
def test_workflow_credentials(path):
    workflow = yaml.safe_load(path.read_text())
    # PyYAML's default loader interprets the unquoted YAML key `on` as True.
    triggers = workflow.get("on", workflow.get(True))
    events = {triggers} if isinstance(triggers, str) else set(triggers)
    if path.name in OPERATIONAL_WORKFLOWS:
        allowed = {"schedule", "workflow_dispatch"}
        if path.name == "ops-native-package-dependencies.yaml":
            assert triggers["workflow_run"]["workflows"] == ["Marin - Release Packages"]
            allowed.add("workflow_run")
        assert events <= allowed
        return

    assert not events.intersection({"pull_request_target", "workflow_run"})
    jobs = workflow["jobs"]
    if path.name == "unified-unit.yaml":
        notify = jobs["notify_slow_tests"]
        assert notify["needs"] == "slow"
        assert notify["if"] == "${{ always() && github.event_name == 'schedule' && needs.slow.result == 'failure' }}"
        assert notify["permissions"] == {}
        (step,) = notify["steps"]
        assert step["uses"] == SLACK_ACTION
        assert step["with"].pop("webhook-url") == "${{ secrets.SLACK_WEBHOOK_URL }}"

    if path.name == "marin-release-libs-wheels.yaml":
        publish = jobs.pop("publish")
        assert publish["needs"] == ["plan", "verify"]
        assert publish["environment"] == "pypi-publish"
        assert publish["permissions"] == {"contents": "read", "id-token": "write"}
        assert publish["runs-on"] == "ubuntu-latest"
        assert [step["uses"].split("@")[0] for step in publish["steps"]] == [
            "actions/download-artifact",
            "pypa/gh-action-pypi-publish",
        ]
        assert jobs["build"]["runs-on"] == RELEASE_RUNNER

    if path.name == "ops-codeql.yaml":
        analyze = jobs["analyze"]
        assert analyze["permissions"] == {"contents": "read", "security-events": "write"}
        assert [step["uses"].split("@")[0] for step in analyze["steps"]] == [
            "actions/checkout",
            "github/codeql-action/init",
            "github/codeql-action/analyze",
        ]
        assert analyze["steps"][1]["with"]["build-mode"] == "${{ matrix.build-mode }}"
        assert all(leg["build-mode"] == "none" for leg in analyze["strategy"]["matrix"]["include"])

    for name, job in jobs.items():
        assert "environment" not in job and "uses" not in job and "secrets" not in job
        if (path.name, name) != ("marin-release-libs-wheels.yaml", "build"):
            assert job["runs-on"] in {"ubuntu-latest", "ubuntu-24.04"}
        if (path.name, name) != ("ops-codeql.yaml", "analyze"):
            permissions = job.get("permissions", workflow.get("permissions"))
            assert isinstance(permissions, dict)
            assert all(
                scope in {"contents", "pull-requests"} and level == "read" for scope, level in permissions.items()
            )
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
                assert "token" not in step["with"]

    expressions = re.findall(r"\$\{\{(.*?)}}", yaml.safe_dump(workflow), flags=re.DOTALL)
    for expr in expressions:
        assert not re.search(r"\bsecrets\b|github\s*(?:\.\s*token\b|\[\s*['\"]token)|toJSON\(\s*github\s*\)", expr, re.I)


@pytest.mark.parametrize("stack", ["loom/Pulumi.marin-loom.yaml", "loom-cw/Pulumi.cw-us-east-02a.yaml"])
def test_loom_grants_only_cover_operational_workflows_on_main(stack):
    config = yaml.safe_load((ROOT / "infra" / stack).read_text())["config"]
    prefix = "marin-" + stack.split("/")[0] + ":"
    assert config[prefix + "pruneDeployment"] == "true"
    assert config[prefix + "githubPullRequestRules"] == []
    assert config[prefix + "settings"]["github.trigger_allowed_user_ids"] == ""
    for grant in config[prefix + "githubFederations"]:
        assert grant["ref"] == "refs/heads/main"
        assert grant["repositoryId"] == 775839592
        path, ref = grant["workflowRef"].split("@")
        assert ref == "refs/heads/main"
        filename = Path(path).name
        assert path == f"marin-community/marin/.github/workflows/{filename}"
        assert filename in OPERATIONAL_WORKFLOWS
        workflow = yaml.safe_load((WORKFLOWS / filename).read_text())
        assert set(workflow.get("on", workflow.get(True))) <= {"schedule", "workflow_dispatch"}


@pytest.mark.parametrize(
    "filename",
    [
        "marin-release-libs-wheels.yaml",
        "ops-codeql.yaml",
        "ops-docker-images.yaml",
        "ops-external-dependencies.yaml",
        "ops-native-package-dependencies.yaml",
    ],
)
def test_publishers_and_privileged_checks_cannot_restore_test_caches(filename):
    workflow = yaml.safe_load((WORKFLOWS / filename).read_text())
    assert workflow["cache-mode"] == "none"
    assert all(job.get("cache-mode", "none") == "none" for job in workflow["jobs"].values())
