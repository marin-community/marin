# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path

import pytest
import rolloutengine
from marin.evaluation.task_worker import EPISODE_HARNESS_REVISIONS

ROLLOUTENGINE = Path(rolloutengine.__file__).parent
TOOL_HARNESS = ("harness/core.py", "tool_stall.py")
AGENT_HARNESS = (*TOOL_HARNESS, "harness/external.py", "agents/environment.py")
HARNESS_SOURCES = {
    "shell": (*TOOL_HARNESS, "harness/shell.py"),
    "terminus-2": (*AGENT_HARNESS, "agents/terminus"),
    "pi": (*AGENT_HARNESS, "agents/model_relay.py", "agents/pi"),
    "mini-swe-agent": (*AGENT_HARNESS, "agents/model_relay.py", "agents/mini_swe"),
}
# The revision each harness's sources were last reviewed at, and their digest. An edit to these sources changes
# what an episode is graded on; bump the harness's revision in EPISODE_HARNESS_REVISIONS and update its pin.
PINNED = {
    "shell": ("2026.12.09.1", "685e8ee9bb094cda8c54df44b23b68d4f4d8d121c2173b7fd2ad9e34440f0373"),
    "terminus-2": ("2026.12.09.1", "82a408ae8b8793e10f7466e8d3c87d036020079ecfa597e8d0c60e98d4313602"),
    "pi": ("2026.12.09.1", "0a1a46029863fb5282812f8488b65fce5cd2a22c6518e2b655f2f165490a264b"),
    "mini-swe-agent": ("2026.12.09.1", "120e126c8b845f0b2852e8c61257f9cbb0755ed9f9d83206166a226a3c5d412b"),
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
