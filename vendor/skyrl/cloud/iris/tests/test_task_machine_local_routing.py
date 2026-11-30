"""The iris_local factory must serve the LOCAL backend tasks route to."""

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from shellbox.machine import Backend

_HERE = Path(__file__).resolve()
for candidate in _HERE.parents:
    if (candidate / "vendor" / "skyrl").is_dir():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from marinskyrl.task_machine_factories import task_machine_factories  # noqa: E402


def test_iris_local_factory_serves_the_local_backend(monkeypatch):
    """A run configured with only iris_local resolves LOCAL tasks, as the docs describe."""
    settings = {
        "local": None,
        "iris_local": {"local": {"region": "us-east-08a", "image_mirrors": ()}},
        "max_verifier_workers": 1,
    }
    monkeypatch.setattr("marinskyrl.task_machine_factories.shutil.which", lambda name: None)
    # The factory probes host capability at construction; on this host that may build
    # no in-process path, which is fine: admission and routing are what is asserted.
    factories = task_machine_factories(OmegaConf.create(settings))
    factory = factories[Backend.LOCAL]
    assert factory.backend == Backend.LOCAL


def test_iris_local_and_local_are_mutually_exclusive():
    sessions = OmegaConf.create({"local": {}, "iris_local": {"local": {}}})
    with pytest.raises(ValueError, match="exactly one LOCAL factory"):
        task_machine_factories(sessions)
