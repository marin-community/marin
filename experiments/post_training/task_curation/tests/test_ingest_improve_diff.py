# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The improve conservation machinery: partition, per-row diffs, fail-closed checks."""

import pytest

from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    RowChange,
    assert_allowed_fields,
    changed_paths,
    partition,
    task_digest,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import ImprovementChange


def task(env_image: str | None = None, docker_build: dict | None = None, **overrides) -> dict:
    document = {
        "context": {"messages": ["solve it"]},
        "environment_requirements": {"docker_image": env_image, "docker_build": docker_build},
        "grader": {"kind": "script", "environment": {"docker_image": env_image}},
        "labels": {},
        "resources": {"oracle": []},
    }
    document.update(overrides)
    return document


def locator(name: str) -> str:
    return f"tasks.parquet:{name}"


def test_partition_accounts_for_every_row() -> None:
    served = {
        locator("a"): task(env_image="img@1"),
        locator("b"): task(env_image="img@1"),
        locator("c"): task(env_image="img@1"),
        locator("d"): task(env_image="img@1"),
    }
    candidate = {
        locator("a"): task(env_image="img@1"),
        locator("b"): task(env_image="img@2"),
        locator("c"): task(env_image="img@1"),
    }
    ruled = {locator("d")}
    manifest = partition(served, candidate, ruled)
    assert (manifest.served_count, manifest.candidate_count) == (4, 3)
    assert (manifest.unchanged_count, manifest.improved_count, manifest.dropped_count) == (2, 1, 1)
    improved = [row for row in manifest.rows if row.change is RowChange.IMPROVED]
    assert [row.row_locator for row in improved] == [locator("b")]
    assert improved[0].changed_paths == ("environment_requirements.docker_image", "grader.environment.docker_image")
    dropped = [row for row in manifest.rows if row.change is RowChange.DROPPED_RULED]
    assert [row.row_locator for row in dropped] == [locator("d")]


def test_partition_refuses_a_new_candidate_row() -> None:
    served = {locator("a"): task()}
    candidate = {locator("a"): task(), locator("new"): task()}
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*new"):
        partition(served, candidate, set())


def test_partition_refuses_an_unruled_drop() -> None:
    served = {locator("a"): task(), locator("b"): task()}
    candidate = {locator("a"): task()}
    with pytest.raises(ValueError, match=r"CONSERVATION_VIOLATION.*without a ruled exclusion"):
        partition(served, candidate, set())


def test_changed_paths_are_leaf_level_dotted() -> None:
    served = task(env_image="img@1", labels={"note": "x"})
    candidate = task(env_image="img@2", docker_build={"context": "c"}, labels={"note": "y"})
    paths = changed_paths(served, candidate)
    assert "environment_requirements.docker_build" in paths
    assert "environment_requirements.docker_image" in paths
    assert "labels.note" in paths
    assert "grader.environment.docker_image" in paths


def test_task_digest_is_canonical_over_bytes_not_key_order() -> None:
    left = task(env_image="img@1")
    right = {
        "labels": {},
        "grader": {"kind": "script", "environment": {"docker_image": "img@1"}},
        "resources": {"oracle": []},
        "environment_requirements": {"docker_build": None, "docker_image": "img@1"},
        "context": {"messages": ["solve it"]},
    }
    assert task_digest(left) == task_digest(right)


def test_assert_allowed_fields_per_class() -> None:
    environment = ("environment_requirements.docker_image", "labels")
    assert assert_allowed_fields(ImprovementChange.ENVIRONMENT_REBUILD, environment) is None
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        assert_allowed_fields(ImprovementChange.ENVIRONMENT_REBUILD, ("context.messages",))
    assert assert_allowed_fields(ImprovementChange.GRADER_REPAIR, ("grader.kind",)) is None
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*may not change"):
        assert_allowed_fields(ImprovementChange.GRADER_REPAIR, ("environment_requirements.docker_image",))
    with pytest.raises(ValueError, match=r"CHANGE_CLASS_REFUSED.*changes no TaskSpec fields"):
        assert_allowed_fields(ImprovementChange.RULED_ROW_EXCLUSION, ("labels.note",))
    assert assert_allowed_fields(ImprovementChange.RULED_ROW_EXCLUSION, ()) is None
