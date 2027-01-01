# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the canonical Atlas stage-wave launch contract."""

from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from rigging.secrets import SecretBehavior
from shellbox.deployment import DAYTONA_EGRESS

from experiments.post_training.atlas_v2 import cli as cli_module
from experiments.post_training.atlas_v2 import wave_launch
from experiments.post_training.atlas_v2.wave_launch import (
    ATLAS_WAVE_EGRESS_ALLOWLIST,
    ATLAS_WAVE_SECRET_REFS,
    WaveLaunchSpec,
    WaveSubmission,
    build_wave_launch_spec,
    submit_wave_launch,
)

REQUIRED_EGRESS = (
    *DAYTONA_EGRESS,
    "api.daytona.io:443",
    "*.daytona.io:443",
    "app.daytona.io:443",
    "proxy.app.daytona.io:443",
    "*.app.daytona.io:443",
    "s3.us-east-1.amazonaws.com:443",
    "huggingface.co:443",
    "*.huggingface.co:443",
    "hf.co:443",
    "*.hf.co:443",
    "*.xethub.hf.co:443",
    "github.com:443",
    "codeload.github.com:443",
    "pypi.org:443",
    "files.pythonhosted.org:443",
    "auth.docker.io:443",
    "registry-1.docker.io:443",
    "api.together.xyz:443",
)


def _invoke_submit_wave(monkeypatch, args: list[str]) -> tuple[str, WaveLaunchSpec]:
    captured: list[WaveLaunchSpec] = []

    def fake_submit(spec, *, iris_cluster):
        captured.append(spec)
        return WaveSubmission(
            job_id="/benfeuer/atlas-wave",
            dashboard_url="https://iris.oa.dev/#/job/%2Fbenfeuer%2Fatlas-wave",
        )

    monkeypatch.setattr(cli_module, "submit_wave_launch", fake_submit)
    result = CliRunner().invoke(cli_module.cli, ["submit-wave", *args])
    assert result.exit_code == 0, result.output
    assert captured
    return result.output, captured[0]


def test_submit_wave_cli_uses_canonical_launch_contract(monkeypatch) -> None:
    output, spec = _invoke_submit_wave(
        monkeypatch,
        [
            "--job-name",
            "atlas-wave",
            "--",
            "python",
            "_run_m3_batch.py",
            "--batch-name",
            "b1",
        ],
    )

    assert spec.target_cluster == "cw-us-east-02a"
    assert spec.container_profile == "container_profile_userns"
    assert spec.no_wait is True
    assert spec.secret_behavior == "isolate"
    assert spec.secret_refs == ATLAS_WAVE_SECRET_REFS
    assert not any("hf-write" in ref for ref in spec.secret_refs)
    assert spec.egress_allow == ATLAS_WAVE_EGRESS_ALLOWLIST
    for destination in REQUIRED_EGRESS:
        assert destination in spec.egress_allow
    assert spec.command == ("python", "_run_m3_batch.py", "--batch-name", "b1")
    assert "/benfeuer/atlas-wave" in output
    assert "https://iris.oa.dev/#/job/%2Fbenfeuer%2Fatlas-wave" in output


def test_submit_wave_cli_accepts_target_cluster_override(monkeypatch) -> None:
    _, spec = _invoke_submit_wave(
        monkeypatch,
        ["--job-name", "atlas-wave", "--target-cluster", "cw-rno2a", "--", "true"],
    )

    assert spec.target_cluster == "cw-rno2a"


def test_wave_launch_spec_never_grants_hf_write_secret() -> None:
    with pytest.raises(ValueError, match="HF write secret"):
        WaveLaunchSpec(
            job_name="atlas-wave",
            command=("true",),
            secret_refs=(*ATLAS_WAVE_SECRET_REFS, "secret/tasks/users/me/hf-write"),
        )


class _FakeEndpoint:
    url = "http://controller.test"
    credentials = None
    config = SimpleNamespace(dashboard_url="https://iris.oa.dev")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_submit_wave_launch_maps_spec_onto_iris_client(monkeypatch, tmp_path) -> None:
    submitted: dict[str, object] = {}

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, **kwargs):
            submitted.update(kwargs)
            return SimpleNamespace(job_id=JobName.from_string("/benfeuer/atlas-wave"))

    monkeypatch.setattr(wave_launch, "connect_controller", lambda *, cluster_name: _FakeEndpoint())
    monkeypatch.setattr(wave_launch.IrisClient, "remote", classmethod(lambda cls, *args, **kwargs: FakeClient()))
    spec = build_wave_launch_spec(job_name="atlas-wave", command=("python", "_run_m3_batch.py"))

    submission = submit_wave_launch(spec, iris_cluster="marin", workspace=tmp_path)

    assert submitted["container_profile"] == job_pb2.CONTAINER_PROFILE_USERNS
    assert submitted["egress_policy"] == job_pb2.EGRESS_POLICY_ALLOWLIST
    assert submitted["egress_allow"] == spec.egress_allow
    environment = submitted["environment"]
    assert isinstance(environment, wave_launch.EnvironmentSpec)
    assert environment.secret_behavior is SecretBehavior.ISOLATE
    assert tuple(environment.secret_refs) == ATLAS_WAVE_SECRET_REFS
    assert list(environment.extras or ()) == ["daytona"]
    constraints = submitted["constraints"]
    assert any(c.key == "cluster" and c.values[0].value == "cw-us-east-02a" for c in constraints)
    assert submission.job_id == "/benfeuer/atlas-wave"
    assert submission.dashboard_url == "https://iris.oa.dev/#/job/%2Fbenfeuer%2Fatlas-wave"
