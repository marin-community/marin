# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve real cgroup-file layouts through the rollout admission consumer."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from shellbox.backends.local import cgroup
from shellbox.machine import UnsupportedMachineSpec
from marinskyrl.task_machine_factories import local_admission_limit


@pytest.mark.parametrize("leaf_limit", [None, "max"])
@pytest.mark.parametrize("ancestor_limit", [None, 16 * 1024**3])
def test_local_admission_resolves_inherited_memory_or_fails_closed(
    tmp_path, monkeypatch, leaf_limit, ancestor_limit
):
    root = tmp_path / "cgroup"
    scope = root / "container.scope"
    leaf = scope / "worker"
    leaf.mkdir(parents=True)
    if leaf_limit is not None:
        (leaf / "memory.max").write_text(leaf_limit)
    if ancestor_limit is not None:
        (scope / "memory.max").write_text(str(ancestor_limit))
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path == Path("/proc/self/cgroup"):
            return "0::/container.scope/worker\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(cgroup, "CGROUP_ROOT", root)
    monkeypatch.setattr(Path, "read_text", read)
    sessions = OmegaConf.create({"task_spec": {"task_machine_by_backend": {"local": {"memory_mb": 4096}}}})
    if ancestor_limit is None:
        with pytest.raises(UnsupportedMachineSpec, match="finite cgroup memory limit"):
            local_admission_limit(sessions)
    else:
        assert local_admission_limit(sessions) == 2
