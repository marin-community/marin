# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Control admission and frozen physical arms share one explicitly sealed endpoint."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from experiments.post_training.task_curation.release_stages import reverification_jobs as jobs
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification import (
    AccountIsolationRuling,
    ControlAccount,
    DaytonaControlEndpoint,
)
from experiments.post_training.task_curation.release_stages.reverification_controls import PhysicalPass


@pytest.mark.parametrize(
    "endpoint",
    [
        None,
        {},
        {"api_url": "https://app.daytona.io/api"},
        {"api_url": "https://app.daytona.io/api", "target": ""},
        {"api_url": "https://app.daytona.io/api", "target": " "},
    ],
)
def test_incomplete_provider_route_is_rejected_before_any_panel(endpoint, monkeypatch, tmp_path):
    monkeypatch.setenv("DAYTONA_TARGET", "unrelated-ambient-account")
    with pytest.raises(ValidationError):
        PhysicalPass(SimpleNamespace(), tmp_path, tmp_path, {"daytona": endpoint})


@pytest.mark.parametrize("account", list(ControlAccount))
def test_controller_connection_uses_the_sealed_account_and_its_mounted_secret(monkeypatch, tmp_path, account):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    for selected in ControlAccount:
        (secrets / selected.credential_name).write_text(f"dedicated-{selected.value}-key")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets))
    endpoint = DaytonaControlEndpoint(api_url="https://app.daytona.io/api", target="us", account=account, cpu_budget=256)
    worker = PhysicalPass(
        SimpleNamespace(controls_concurrency=1), tmp_path, tmp_path, {"daytona": endpoint.model_dump()}
    )
    assert worker.connection.api_url == endpoint.api_url
    assert worker.connection.target == endpoint.target
    assert worker.connection.api_key == f"dedicated-{account.value}-key"


def test_retry_driver_seals_endpoint_and_uses_unique_content_identity(monkeypatch, tmp_path):
    plan_ref = ArtifactRef(uri="memory://plan", sha256="a" * 64)
    preparation_ref = ArtifactRef(uri="memory://preparation", sha256="b" * 64)
    previous = ArtifactRef(uri="memory://previous", sha256="c" * 64)
    archive = ArtifactRef(uri="memory://code", sha256="d" * 64)
    plan = SimpleNamespace(sources=(), current_revision="a" * 40, controls_job="original", artifact_root=str(tmp_path))
    endpoint = DaytonaControlEndpoint(api_url="https://app.daytona.io/api", target="us", account="eval", cpu_budget=256)
    monkeypatch.setattr(jobs, "require_clean_landed_checkout", lambda: "e" * 40)
    monkeypatch.setattr(jobs.guard, "sha_is_ancestor", lambda *args: True)
    monkeypatch.setattr(jobs, "read_ref", lambda ref: {"plan": plan_ref.model_dump(mode="json")})
    monkeypatch.setattr(jobs, "validate_control_retry", lambda *args: None)
    monkeypatch.setattr(jobs, "git_value", lambda *args: "f" * 40)
    monkeypatch.setattr(jobs, "code_archive", lambda *args, **kwargs: archive)
    monkeypatch.setattr(jobs, "all_sources", lambda: {})
    submitted = []

    def submit(selected, specification):
        submitted.append(specification)
        return "/benfeuer/" + specification.name

    monkeypatch.setattr(jobs, "submit_worker", submit)
    for job_name in ("registered-retry-1", "registered-retry-2"):
        assert jobs.submit_controls(plan, plan_ref, preparation_ref, job_name, previous, endpoint).endswith(job_name)
    refs = [specification.references["control-driver-ref.json"] for specification in submitted]
    assert refs[0].uri != refs[1].uri
    for reference in refs:
        driver = json.loads(Path(reference.uri).read_text())
        assert driver["daytona"] == endpoint.model_dump()
        assert driver["retry_of"] == previous.model_dump(mode="json")
    assert all(specification.secrets == ("DAYTONA_EVAL_API_KEY",) for specification in submitted)


def test_isolated_eval_retry_preserves_the_blocked_rl_ownership(tmp_path):
    plan = SimpleNamespace(current_revision="a" * 40, current_tree_sha="b" * 40, controls_job="original")
    preparation = ArtifactRef(uri="memory://preparation", sha256="c" * 64)
    previous = seal(
        str(tmp_path / "previous.json"),
        {
            "kind": "atlas-definition-physical-controls-v1",
            "preparation": preparation.model_dump(mode="json"),
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "admission_blocked": "owned request held",
            "driver": {
                "execution_job": "atlas-drift-reverify-20261128-controls-v5",
                "daytona": {"api_url": "https://app.daytona.io/api", "target": "us"},
            },
        },
    )
    ruling = AccountIsolationRuling(
        message_id="d" * 32,
        previous_job="atlas-drift-reverify-20261128-controls-v5",
        next_job="atlas-drift-reverify-20261128-controls-v6",
    )
    endpoint = DaytonaControlEndpoint(api_url="https://app.daytona.io/api", target="us", account="eval", cpu_budget=256)
    jobs.validate_control_retry(
        plan, preparation, ruling.next_job, previous, endpoint=endpoint, account_isolation=ruling
    )
    assert json.loads(Path(previous.uri).read_text())["admission_blocked"] == "owned request held"
    for route, job in (
        (endpoint.model_copy(update={"account": ControlAccount.RL}), ruling.next_job),
        (endpoint, "unrelated-job"),
    ):
        with pytest.raises(ValueError, match="exact cross-account continuation"):
            jobs.validate_control_retry(plan, preparation, job, previous, endpoint=route, account_isolation=ruling)
