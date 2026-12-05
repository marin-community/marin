# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path

import pytest
import rolloutengine

ROLLOUTENGINE = Path(rolloutengine.__file__).parent
AGENT_HARNESS = ("harness/core.py", "harness/external.py", "agents/environment.py")
HARNESS_SOURCES = {
    "shell": ("harness/core.py", "harness/shell.py"),
    "terminus-2": (*AGENT_HARNESS, "agents/terminus"),
    "pi": (*AGENT_HARNESS, "agents/model_relay.py", "agents/pi"),
    "mini-swe-agent": (*AGENT_HARNESS, "agents/model_relay.py", "agents/mini_swe"),
}
PINNED_DIGESTS = {
    "shell": "dc4f8884fd83cb139088928fc3b52c512c31489f0b45c058784ab1ba58c152bc",
    "terminus-2": "8102754cc48007cf33708ad32005f4a366477279044374c7c62d777eaeb26978",
    "pi": "b136a50fb4fb95884219f6e1448c1c39104fc743661f2ab1818fef98c7e79e31",
    "mini-swe-agent": "4a69f174fad529eaa2a7cd6bb3f430a0b9ce23d2aad990cf36e05512b4c157d0",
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
def test_harness_sources_match_reviewed_digest(kind):
    assert (
        sources_digest(HARNESS_SOURCES[kind]) == PINNED_DIGESTS[kind]
    ), f"The {kind} harness sources changed. Review its EPISODE_HARNESS_REVISIONS entry and update PINNED_DIGESTS."
