# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The resurvey submission excludes the bundle's built environment."""

import json
from pathlib import Path

from experiments.post_training.task_curation.ingest_stages.environment import WORKER_PACKAGES
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.guard import BUNDLE_EXCLUDE_PATTERN
from experiments.post_training.task_curation.ingest_stages.submission import resurvey_command

CONFIG = Path(__file__).with_name("..").resolve() / "ingest_stages/configs/multiturnchat-repair.json"


def execution() -> IngestExecution:
    return IngestExecution(
        policy=json.loads(CONFIG.read_text()),
        source_revision="a" * 40,
        artifact_version="2026.11.29.1558",
        artifact_root="s3://bucket/root",
        worker_argv=(
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "experiments.post_training.task_curation.ingest_stages.worker",
        ),
        initial_artifacts={},
    )


def test_resurvey_command_excludes_the_built_environment():
    """prepare_landing_environment builds the bundle a REAL .venv, and the source-suffix
    includes would sweep site-packages into the bundle past iris's 25MB cap (the
    multiturnchat run #9 resurvey refusal). The submission excludes it; the worker never
    needs the host environment.
    """
    command = resurvey_command(execution(), Path("/checkout"))
    excludes = [value for index, value in enumerate(command) if command[index - 1] == "--exclude"]
    assert r"(^|/)\.venv(/|$)" in excludes
    for pattern in (
        r"(^|/)vendor(/|$)",
        r"(^|/)experiments/evaluation(/|$)",
        r"(^|/)tests(/|$)",
        r"(^|/)experiments/post_training/task_curation/ingest_stages/landing_proposals(/|$)",
    ):
        assert pattern in excludes, pattern
    assert "uv.lock" not in " ".join(excludes)


def test_resurvey_command_targets_the_bundle_roots():
    """The resurvey bundle carries the targeted include contract, not the repo sweep.

    The repo-wide suffix sweep re-admitted tests and docs (iris --include
    overrides the default exclusions) and its weight grew with every lane's
    landing until it crossed iris's 25MB bundle cap (22.9MB at 15:43 EST to
    25.0MB at 21:15 EST on 2026-11-29). The command now scopes the bundle to the
    machinery's source roots, scopes the container's uv-sync to the worker's
    packages, and carries no suffix sweep.
    """
    command = resurvey_command(execution(), Path("/checkout"))
    excludes = [value for index, value in enumerate(command) if command[index - 1] == "--exclude"]
    assert BUNDLE_EXCLUDE_PATTERN in excludes
    synced = {value for index, value in enumerate(command) if command[index - 1] == "--sync-package"}
    assert set(WORKER_PACKAGES) <= synced
    for suffix in (".py", ".json", ".toml", ".yaml", ".yml", ".sh", ".lock", ".proto"):
        assert f"**/*{suffix}" not in command, f"the repo-wide suffix sweep returned: {suffix}"
