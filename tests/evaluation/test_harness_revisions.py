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
    "shell": ("2026.12.09.1", "f15f71783c70455ca18e6af47c6757667f49bd7df745e49814bb6cebde82ac64"),
    "terminus-2": ("2026.12.09.1", "967ed5b736eeb9cc80db322e5f6b4e456f9713ca2e26383986165256119b3068"),
    "pi": ("2026.12.09.1", "aa88abb181845f2a2eb2862577b80d9d2518b2f72a5f31de98ab2d48c40d9635"),
    "mini-swe-agent": ("2026.12.09.1", "697fd4fe4616ccc11ad7eb93a1e16cbe3aa4c076dff052211b8628cffdefb58d"),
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
