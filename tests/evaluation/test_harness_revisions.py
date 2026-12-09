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
    "shell": ("2026.12.09.1", "8a780608098c9a87c80050a8eea0d6fbc19df79065fffc20dbd43fd66edb1981"),
    "terminus-2": ("2026.12.09.1", "3757d8adb35e802f83f7d629cd07a8c212cae5d2cf4afa02fdaf6f5705af599d"),
    "pi": ("2026.12.09.1", "8a1ea0ae9745e6d58d22aa4463645a19c52547ced20f072b157502f5917646b7"),
    "mini-swe-agent": ("2026.12.09.1", "8d4dc0c70d33fedbc5d6ed90a30af920aec5f2419ee4b9a1d3e42870145d00d5"),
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
