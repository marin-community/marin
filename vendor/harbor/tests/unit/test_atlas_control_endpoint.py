# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired controls use the same explicit provider route in the actual Harbor runtime."""

import shutil
import os
from pathlib import Path

import pytest

from experiments.post_training.task_curation.release_stages import reverification_physical
from experiments.post_training.task_curation.release_stages.reverification_physical import control_host_environment


def test_physical_arm_overrides_ambient_provider_route_with_the_sealed_one():
    endpoint = {"api_url": "https://app.daytona.io/api", "target": "us"}
    environment = control_host_environment(
        {"daytona": endpoint},
        {
            "DAYTONA_API_URL": "https://unrelated.example/api",
            "DAYTONA_TARGET": "other",
            "DAYTONA_API_KEY": "other-account",
        },
        "dedicated-rl-key",
    )
    assert environment["DAYTONA_API_URL"] == endpoint["api_url"]
    assert environment["DAYTONA_TARGET"] == endpoint["target"]
    assert environment["DAYTONA_API_KEY"] == "dedicated-rl-key"


def test_physical_arm_never_infers_an_endpoint_from_ambient_credentials():
    with pytest.raises(ValueError, match="sealed Daytona endpoint"):
        control_host_environment({}, {"DAYTONA_TARGET": "us"}, "dedicated-rl-key")


@pytest.mark.asyncio
@pytest.mark.parametrize("account", ["rl", "eval"])
async def test_physical_arm_reaches_trial_with_selected_mounted_account_and_verifier_limits(tmp_path, monkeypatch, account):
    fixture = Path(__file__).parents[1] / "fixtures/shellbox/task"
    packet = tmp_path / "packet"
    shutil.copytree(fixture, packet)
    limits = {
        "cpus": 4,
        "memory_mb": 8192,
        "storage_mb": 10240,
        "agent_timeout_sec": 120.0,
        "verifier_timeout_sec": 300.0,
    }
    seen = []

    async def create(config, *, host_capabilities):
        assert host_capabilities.daytona.api_key == f"fixture-{account}-key"
        seen.append(config)
        raise RuntimeError("stopped before provider creation")

    secrets = tmp_path / "secrets"
    secrets.mkdir()
    for name in ("rl", "eval"):
        (secrets / f"DAYTONA_{name.upper()}_API_KEY").write_text(f"fixture-{name}-key")
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets))
    monkeypatch.setenv("DAYTONA_RL_API_KEY", "ambient-rl-key")
    monkeypatch.setattr(reverification_physical.Trial, "create", create)
    with pytest.raises(RuntimeError, match="stopped before provider creation"):
        await reverification_physical.physical_controls(
            {
                "code_root": str(Path(__file__).resolve().parents[4]),
                "daytona": {"api_url": "https://app.daytona.io/api", "target": "us", "account": account},
                "packet": str(packet),
                "source_packet": str(packet),
                "task_id": "fixture",
                "task_sha256": "a" * 64,
                "runtime_sha256": None,
                "execution_requirements": limits,
                "verifier_execution_requirements": limits,
                "control_root": str(tmp_path / "controls"),
            }
        )
    assert len(seen) == 1
    assert seen[0].task.verifier_execution_requirements == limits
    assert seen[0].agent.name == "oracle"
    assert os.environ["DAYTONA_RL_API_KEY"] == "ambient-rl-key"
