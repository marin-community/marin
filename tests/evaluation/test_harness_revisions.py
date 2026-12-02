# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path

import pytest
import rolloutengine
from marin.evaluation.task_worker import EPISODE_HARNESS_REVISIONS

ROLLOUTENGINE = Path(rolloutengine.__file__).parent
AGENT_HARNESS = ("harness/core.py", "harness/external.py", "agents/environment.py")
HARNESS_SOURCES = {
    "shell": ("harness/core.py", "harness/shell.py"),
    "terminus-2": (*AGENT_HARNESS, "agents/terminus"),
    "pi": (*AGENT_HARNESS, "agents/model_relay.py", "agents/pi"),
    "mini-swe-agent": (*AGENT_HARNESS, "agents/model_relay.py", "agents/mini_swe"),
}
# The revision each harness's sources were last reviewed at, and their digest. An edit to these sources changes
# what an episode is graded on; bump the harness's revision in EPISODE_HARNESS_REVISIONS and update its pin.
PINNED = {
    "shell": ("2026.11.23.1", "1592f8f482ca434f304dfed73654a4e0c5c18e6e9d86095d0f7da3713eab0013"),
    "terminus-2": ("2026.12.02.1", "c6669613285319f9658938406af36448c46b957fba922d9023517858844de8ba"),
    "pi": ("2026.12.02.1", "174d8f6f360f8af42fc1a4554f8f29531801d99878d01a5edb0929796dc7f242"),
    "mini-swe-agent": ("2026.12.02.1", "0283cec2405736c8e3469e11be5104b4dae45ab3d5a6d79e8c4423caa872d081"),
    "shell": ("2026.12.02.1", "616faee9444208ec2aedf379f39fc75ba88a5d53a8bcc780de14a89a16762fad"),
    "terminus-2": ("2026.12.02.1", "c6669613285319f9658938406af36448c46b957fba922d9023517858844de8ba"),
    "pi": ("2026.12.02.1", "174d8f6f360f8af42fc1a4554f8f29531801d99878d01a5edb0929796dc7f242"),
    "mini-swe-agent": ("2026.12.02.1", "0283cec2405736c8e3469e11be5104b4dae45ab3d5a6d79e8c4423caa872d081"),
}


def sources_digest(paths: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    files = sorted(
        file
        for path in paths
        for file in ((ROLLOUTENGINE / path).rglob("*") if (ROLLOUTENGINE / path).is_dir() else (ROLLOUTENGINE / path,))
        if file.is_file() and "__pycache__" not in file.parts
    )
    for file in files:
        digest.update(file.relative_to(ROLLOUTENGINE).as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    return digest.hexdigest()


@pytest.mark.parametrize("kind", sorted(HARNESS_SOURCES))
def test_a_harness_whose_sources_change_gets_a_new_revision(kind):
    assert HARNESS_SOURCES.keys() == EPISODE_HARNESS_REVISIONS.keys()
    revision, digest = PINNED[kind]
    assert (EPISODE_HARNESS_REVISIONS[kind], sources_digest(HARNESS_SOURCES[kind])) == (
        revision,
        digest,
    ), f"The {kind} harness changed: bump its EPISODE_HARNESS_REVISIONS entry and update PINNED"
