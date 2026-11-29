# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired-pin control launcher's submission contract."""

import pytest

import experiments.post_training.task_curation.launch_repaired_pin_controls as launcher
from experiments.post_training.task_curation.launch_repaired_pin_controls import (
    SECRET_REFERENCE_NAMES,
    build_environment,
)


def test_build_environment_carries_the_secret_names_and_isolates_the_bundle():
    """The job request's secrets dict must carry every name, never a plaintext value.

    iris delivers the request's secrets as the task's read-only bundle; the
    shellbox factory reads its org key through the stage's bridge, so the
    request needs every name with its per-submission resolved value and the
    isolated bundle. The stored job spec redacts the values; this contract
    asserts the names and never contains or compares one.
    """

    def refuse(name: str, *args, **kwargs):
        raise AssertionError(f"build_environment resolved a secret: {name}")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(launcher, "require_secret", refuse)
    monkeypatch.setattr(launcher, "resolve_secret_spec", refuse)
    try:
        environment = build_environment({name: f"per-submission-value-for-{name}" for name in SECRET_REFERENCE_NAMES})
    finally:
        monkeypatch.undo()

    assert set(environment.secrets) == set(SECRET_REFERENCE_NAMES)
    for name in SECRET_REFERENCE_NAMES:
        assert environment.secrets[name] == f"per-submission-value-for-{name}"
    assert environment.secret_behavior is launcher.SecretBehavior.ISOLATE
    assert not environment.env_vars
    assert environment.setup_scripts == [] and environment.sync_packages == []


def test_build_environment_resolves_nothing_itself():
    """The environment builder must not resolve secrets: the values resolve per
    submission in main(), keeping the resolution out of the request-building path."""

    def refuse(name: str, *args, **kwargs):
        raise AssertionError(f"build_environment resolved a secret: {name}")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(launcher, "require_secret", refuse)
    monkeypatch.setattr(launcher, "resolve_secret_spec", refuse)
    try:
        build_environment({})
    finally:
        monkeypatch.undo()
