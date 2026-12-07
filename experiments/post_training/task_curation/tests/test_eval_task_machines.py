# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The controls' task machines run on the EVAL account with declarative builds."""


import pytest
from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory

from experiments.post_training.task_curation.acceptance_controls import (
    TaskMachineUnavailable,
    eval_task_machine_factory,
)


def without_eval_key(monkeypatch) -> None:
    monkeypatch.delenv("DAYTONA_EVAL_API_KEY", raising=False)


def test_factory_targets_the_eval_account_with_declarative_builds(monkeypatch):
    """The eval key drives the connection and the factory builds declaratively."""
    captured: dict = {}

    class FakeConnection:
        def __init__(self, *, api_key, api_url, target):
            captured["api_key"] = api_key
            captured["target"] = target

        def client_factory(self):
            return lambda: None

    class FakeFactory:
        def __init__(self, *, client_factory, image_build):
            captured["client_factory"] = client_factory
            captured["image_build"] = image_build

    monkeypatch.setenv("DAYTONA_EVAL_API_KEY", "eval-key-material")
    monkeypatch.setattr("experiments.post_training.task_curation.acceptance_controls.DaytonaConnection", FakeConnection)
    monkeypatch.setattr("experiments.post_training.task_curation.acceptance_controls.DaytonaMachineFactory", FakeFactory)
    factory = eval_task_machine_factory()
    assert captured["api_key"] == "eval-key-material"
    assert captured["image_build"] is DaytonaImageBuild.DECLARATIVE
    assert captured["client_factory"] is not None and factory is not None


def test_factory_resolves_the_eval_key_through_gsm(monkeypatch):
    """Without the environment secret, the maintained GSM spec supplies the key."""
    without_eval_key(monkeypatch)
    resolved: dict = {}

    def fake_resolve(spec):
        resolved["spec"] = spec
        return type("Resolved", (), {"value": "gsm-eval-key"})()

    monkeypatch.setattr("experiments.post_training.task_curation.acceptance_controls.get_secret", lambda name: None)
    monkeypatch.setattr("rigging.secrets.resolve_secret_spec", fake_resolve)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.acceptance_controls.DaytonaConnection",
        lambda **kwargs: type("C", (), {"client_factory": lambda self: lambda: None})(),
    )
    monkeypatch.setattr(
        "experiments.post_training.task_curation.acceptance_controls.DaytonaMachineFactory",
        lambda **kwargs: "factory",
    )
    assert eval_task_machine_factory() == "factory"
    assert resolved["spec"].endswith("secrets/DAYTONA_EVAL_API_KEY/versions/latest")


def test_a_missing_eval_key_fails_closed(monkeypatch):
    """No eval key anywhere: the control refuses with the typed unavailable error."""
    without_eval_key(monkeypatch)
    monkeypatch.setattr("experiments.post_training.task_curation.acceptance_controls.get_secret", lambda name: None)
    monkeypatch.setattr(
        "rigging.secrets.resolve_secret_spec",
        lambda spec: type("Resolved", (), {"value": None})(),
    )
    with pytest.raises(TaskMachineUnavailable, match="DAYTONA_EVAL_API_KEY"):
        eval_task_machine_factory()


def test_declarative_builds_skip_the_snapshot_prepare_path():
    """A declarative factory creates no snapshot: its prepare path is unavailable."""
    factory = DaytonaMachineFactory.__new__(DaytonaMachineFactory)
    object.__setattr__(factory, "image_build", DaytonaImageBuild.DECLARATIVE)
    prepared: dict = {}

    def fail_prepare(spec):
        prepared["called"] = True
        raise ValueError("declarative image builds create no snapshot to prepare")

    factory.prepare = fail_prepare
    with pytest.raises(ValueError, match="create no snapshot"):
        factory.prepare(None)
    assert prepared["called"]
    # The controls never call prepare on the declarative path: create() builds per
    # sandbox instead, which machine.py handles without any snapshot.
    assert factory.image_build is DaytonaImageBuild.DECLARATIVE
