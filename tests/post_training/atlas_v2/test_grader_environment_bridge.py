# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Atlas v2 bridge resolves every grader placement through the task-curation build API."""

from pathlib import Path

from shellbox.machine import CommandSemantics

from experiments.post_training.atlas_v2.adapters import main_converter
from experiments.post_training.task_curation.environment import Environment, Placement, placement
from experiments.post_training.task_curation.images.build import EnvironmentArtifact


def test_built_image_grader_resolves_the_published_artifact_image(monkeypatch, tmp_path: Path) -> None:
    grader = Environment(apt=("yosys",))
    assert placement(grader) is Placement.BUILT_IMAGE
    image = "ghcr.io/marin-community/rollout-images@sha256:" + "a" * 64
    artifact = EnvironmentArtifact(path=str(tmp_path / "artifact"), identity="identity", image=image)
    monkeypatch.setattr(main_converter, "built_environment", lambda environment: artifact)

    requirements = main_converter._resolve_grader_environment(grader)

    assert requirements is not None
    assert requirements.docker_image == image
    assert requirements.packages_lock is None
    assert requirements.command_semantics is CommandSemantics.LINUX_PROCESS


def test_uv_lock_grader_compiles_from_the_environment(monkeypatch, tmp_path: Path) -> None:
    grader = Environment(requirements=("click==8.1.8",))
    assert placement(grader) is Placement.WORKER
    captured: list[Environment] = []

    def fake_compile_lock(environment: Environment, output: Path) -> None:
        captured.append(environment)
        output.write_bytes(b"compiled")

    monkeypatch.setattr(main_converter, "compile_lock", fake_compile_lock)
    lock_url = str(tmp_path / "images" / "env-abc" / "requirements.lock")

    main_converter._ensure_lock_materialized(grader, lock_url)

    assert captured == [grader]
    assert (tmp_path / "images" / "env-abc" / "requirements.lock").read_bytes() == b"compiled"
