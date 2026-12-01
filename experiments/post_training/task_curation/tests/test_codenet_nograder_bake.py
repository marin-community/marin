# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A NoGrader (native-package) codenet row bakes its actor arm and skips the grader arm."""

import base64
from unittest.mock import patch

from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.task_curation.ingest_stages.backend import baked_sample


def codenet_task(cases: int) -> TaskSpec:
    """One real-shape codenet row: NoGrader + a docker_build-declared actor with a floating base."""
    dockerfile = "FROM python:3.12-slim\nWORKDIR /app\n"
    files = [
        {
            "path": "Dockerfile",
            "source": {"kind": "inline_file", "content_base64": base64.b64encode(dockerfile.encode()).decode()},
        }
    ]
    verifier = [
        {
            "path": "tests/test.sh",
            "source": {"kind": "inline_file", "content_base64": base64.b64encode(b"true").decode()},
        },
        {"path": "metadata.json", "source": {"kind": "inline_file", "content_base64": base64.b64encode(b"{}").decode()}},
    ]
    return TaskSpec.model_validate(
        {
            "id": "codenet-row",
            "source": {"dataset": "fixture", "revision": "0" * 40, "row": "tasks.parquet:0", "importer_revision": "r"},
            "context": {"events": [TextMessage(role="user", content="solve").model_dump()]},
            "environment_requirements": {
                "command_semantics": "linux_process",
                "docker_build": {"files": files},
                "setup_commands": ["pip install /app/requirements.txt"],
            },
            "answer_type": "text",
            "answer_format": {"kind": "plain_text"},
            "grader": {"kind": "none", "reason": "The native Harbor Trial executes this package's declared verifier"},
            "resources": {"verifier": verifier},
            "output_paths": ["/app/response.txt"],
        }
    )


def test_baked_sample_bakes_the_actor_arm_and_skips_the_nograder_grader_arm():
    task = codenet_task(24)
    with (
        patch("experiments.post_training.task_curation.ingest_stages.backend.get_secret", return_value="cfg"),
        patch(
            "experiments.post_training.task_curation.ingest_stages.environment_build.environment_image",
            return_value=("ghcr.io/marin-community/built@sha256:" + "1" * 64, "identity-1", {}),
        ),
    ):
        tasks, receipt = baked_sample([task], controller_url="http://controller", credential=None)

    assert tasks[0].grader.kind == "none", "the NoGrader contract must survive the bake"
    assert tasks[0].environment_requirements.docker_build is None, "the actor arm bakes: context cleared"
    assert tasks[0].environment_requirements.docker_image.startswith("ghcr.io/marin-community/built@sha256:")
    assert tasks[0].environment_requirements.setup_commands == ()
    roles = [entry["role"] for entry in receipt]
    assert roles == ["actor"], f"only the actor arm bakes for a NoGrader task; got {roles}"
