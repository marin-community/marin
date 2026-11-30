# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The resurvey submission excludes the bundle's built environment."""

import json
from pathlib import Path

from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig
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


def test_resurvey_command_keeps_every_source_suffix_include():
    command = resurvey_command(execution(), Path("/checkout"))
    for suffix in (".py", ".json", ".toml", ".yaml", ".yml", ".sh", ".lock", ".proto"):
        assert f"**/*{suffix}" in command


def test_a_config_without_requalification_dumps_without_the_key():
    """The policy digest must not drift when optional machinery is added.

    An absent requalification block is excluded from the dump, so executions sealed
    before the requalify mode existed resume at their original roots (the multiturnchat
    run #9 resume broke on exactly this drift). A set block still enters the digest.
    """
    policy = IngestConfig.model_validate(json.loads(CONFIG.read_text()))
    assert "requalification" not in policy.model_dump(mode="json")
    assert policy.digest() == "75de61e4143981ccb7e869191757626b50e57403b9933d808ed335d1e8983046"
    with_requalification = policy.model_copy(
        update={"requalification": {"defect": "changed-bytes-controls", "record": "s3://bucket/record.json"}}
    )
    assert "requalification" in with_requalification.model_dump(mode="json")
