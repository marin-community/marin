# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-context staging: every DISTINCT declared context stages exactly once."""

import base64
import hashlib
import json
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.cohort_build_contexts import cohort_contexts, declared_builds
from experiments.post_training.task_curation.rewrite_release_images import context_content_digest

TASK_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("path", pa.string()),
        ("task_spec", pa.string()),
        ("task_sha256", pa.string()),
        ("runtime", pa.string()),
    ]
)


def build_spec(dockerfile: str, mtime_ns: int = 1773706393624318100) -> dict:
    content = base64.b64encode(dockerfile.encode()).decode()
    return {
        "files": [
            {
                "path": "Dockerfile",
                "source": {"kind": "inline_file", "content_base64": content},
                "mtime_ns": mtime_ns,
            }
        ]
    }


def task_spec(task_id: str, actor_build: dict, grader_build: dict | None) -> dict:
    return TaskSpec.model_validate(
        {
            "id": task_id,
            "context": {"events": [{"type": "message", "role": "user", "content": "do the task"}]},
            "environment_requirements": {
                "docker_build": actor_build,
                "command_semantics": "linux_process",
            },
            "answer_type": "text",
            "answer_format": {"kind": "plain_text"},
            "grader": {
                "kind": "script",
                "argv": ["python3", "grade.py"],
                "environment": {
                    "docker_build": actor_build if grader_build is None else grader_build,
                    "command_semantics": "linux_process",
                },
            },
            "source": {
                "dataset": "test-dataset",
                "revision": "r" * 40,
                "row": "0",
                "importer_revision": "i" * 40,
            },
        }
    ).model_dump(mode="json")


def release_path(tmp_path: Path, tasks: list[dict]) -> Path:
    rows = []
    for task in tasks:
        serialized = json.dumps(task, separators=(",", ":"))
        rows.append(
            {
                "id": task["id"],
                "path": task["id"],
                "task_spec": serialized,
                "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
                "runtime": "{}",
            }
        )
    path = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=TASK_SCHEMA), path)
    return path


def staged_release(monkeypatch, tmp_path, tasks: list[dict]) -> Path:
    path = release_path(tmp_path, tasks)
    monkeypatch.setattr(
        "experiments.post_training.task_curation.cohort_build_contexts.hf_hub_download",
        lambda repo, filename, repo_type, revision: str(path),
    )
    return path


def test_declared_builds_collects_every_distinct_context(monkeypatch, tmp_path):
    first = build_spec("FROM python:3.10-slim\n")
    second = build_spec("FROM python:3.11-slim\n")
    tasks = [
        task_spec("task-0", first, None),
        task_spec("task-1", first, None),
        task_spec("task-2", second, None),
    ]
    staged_release(monkeypatch, tmp_path, tasks)
    builds = declared_builds("open-athena/test-release", "b" * 40)
    assert set(builds) == {context_content_digest(first), context_content_digest(second)}


def test_declared_builds_collapses_mtime_noise_and_splits_actor_grader(monkeypatch, tmp_path):
    """Rows sharing bytes collapse; a row's grader declaring its own context stages both."""
    actor = build_spec("FROM python:3.10-slim\n")
    grader_only = build_spec("FROM python:3.12-slim\n")
    tasks = [
        task_spec("task-0", build_spec("FROM python:3.10-slim\n", mtime_ns=1773706393624318101), None),
        task_spec("task-1", actor, grader_only),
    ]
    staged_release(monkeypatch, tmp_path, tasks)
    builds = declared_builds("open-athena/test-release", "b" * 40)
    assert set(builds) == {context_content_digest(actor), context_content_digest(grader_only)}


def test_cohort_contexts_archives_each_distinct_context(monkeypatch, tmp_path):
    first = build_spec("FROM python:3.10-slim\n")
    second = build_spec("FROM python:3.11-slim\n")
    tasks = [task_spec("task-0", first, None), task_spec("task-1", second, None)]
    staged_release(monkeypatch, tmp_path, tasks)
    contexts = cohort_contexts("TaskTrove:test-source", "open-athena/test-release", "b" * 40, tmp_path)
    assert len(contexts) == 2
    digests = {context.context_digest for context in contexts}
    assert digests == {context_content_digest(first), context_content_digest(second)}
    for context in contexts:
        assert context.dockerfile == "Dockerfile"
        assert context.files == ("Dockerfile",)
    for index in range(2):
        archive = tmp_path / f"test-source-{index}.tar.gz"
        assert archive.exists()
        with tarfile.open(archive) as tar:
            assert tar.getnames() == ["Dockerfile"]
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == contexts[index].context_sha256


def test_declared_builds_refuses_a_release_with_no_build_context(monkeypatch, tmp_path):
    task = task_spec("task-0", build_spec("FROM python:3.10-slim\n"), None)
    task["environment_requirements"]["docker_build"] = None
    task["environment_requirements"]["docker_image"] = "ghcr.io/marin-community/test@sha256:" + "f" * 64
    task["grader"]["environment"]["docker_build"] = None
    task["grader"]["environment"]["docker_image"] = "ghcr.io/marin-community/test@sha256:" + "f" * 64
    staged_release(monkeypatch, tmp_path, [task])
    with pytest.raises(ValueError, match="No build context"):
        declared_builds("open-athena/test-release", "b" * 40)
