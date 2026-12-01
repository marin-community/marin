# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The in-region toolchain compose: environment resolution, matching, and the record write."""

import pytest

from experiments.post_training.task_curation.compose_toolchain import (
    composed_artifact_path,
    compose,
    flat_build_context,
    resolve_environment,
)
from experiments.post_training.task_curation.datasets.environments import (
    TERMINUS_GRADER_PACKAGES,
    TERMINUS_TOOLCHAIN_GRADER_PACKAGES,
)
from experiments.post_training.task_curation.images.build import identity_digest
from experiments.post_training.task_curation.toolchain_binding import declared_lock, matched_environment


def test_the_terminus_toolchain_variant_is_registered_and_matches_the_plain_lock():
    """matched_environment finds the fragment-bearing variant first, so a composed image for it
    is the one resolved_toolchain_image binds for a lock compiled from the plain declaration."""
    assert identity_digest(TERMINUS_TOOLCHAIN_GRADER_PACKAGES) != identity_digest(TERMINUS_GRADER_PACKAGES)
    lock = declared_lock(TERMINUS_GRADER_PACKAGES)
    assert lock is not None
    matched = matched_environment(lock)
    assert matched is not None and matched.dockerfile is not None
    assert matched.dockerfile == TERMINUS_TOOLCHAIN_GRADER_PACKAGES.dockerfile


def test_resolve_environment_selects_one_registered_environment():
    identity, environment = resolve_environment(identity_digest(TERMINUS_TOOLCHAIN_GRADER_PACKAGES)[:16])
    assert environment == TERMINUS_TOOLCHAIN_GRADER_PACKAGES
    assert composed_artifact_path(identity) == (
        f"s3://marin-us-east-02a/marin/images/env-{identity[:16]}/{composed_artifact_path(identity).rsplit('/', 1)[-1]}"
    )
    with pytest.raises(ValueError, match="matches 0 registered environments"):
        resolve_environment("0" * 16)


def test_compose_runs_in_region_only(monkeypatch):
    """The compose body refuses outside Iris: the standard builder submits child jobs."""
    import experiments.post_training.task_curation.compose_toolchain as module

    monkeypatch.setattr(module, "get_job_info", lambda: None)
    with pytest.raises(ValueError, match="outside Iris"):
        compose(identity_digest(TERMINUS_TOOLCHAIN_GRADER_PACKAGES)[:16])


def test_flat_build_context_materializes_the_runtime_packages(tmp_path):
    """The named runtime-package copies become plain context copies the Iris builder can build."""
    flat_build_context(TERMINUS_TOOLCHAIN_GRADER_PACKAGES, tmp_path)
    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "COPY --from=" not in dockerfile
    materialized = [path.name for path in tmp_path.iterdir() if path.is_dir() and path.name != "files"]
    assert materialized, "no runtime package materialized in the flat context"
    for package in materialized:
        assert f"COPY {package}/" in dockerfile
    assert (tmp_path / "requirements.lock").exists()


def test_the_record_round_trips_through_the_artifact_reader(tmp_path):
    """The compose writes the record built_image reads back: read_record().result carries image."""
    from marin.execution.artifact import read_record, write_artifact

    from experiments.post_training.task_curation.images.build import EnvironmentArtifact

    record = EnvironmentArtifact(path=str(tmp_path), identity="a" * 64, image="ghcr.io/x@sha256:" + "b" * 64)
    write_artifact(record, str(tmp_path))
    loaded = read_record(str(tmp_path))
    assert loaded is not None and (loaded.result or {}).get("image") == "ghcr.io/x@sha256:" + "b" * 64
