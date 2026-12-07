# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The judge-substitution detection marker and the served declaration's protocol note."""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.task_curation.ingest_stages.conversion import (
    JUDGE_SUBSTITUTION_MARKERS,
    _staged_task_specs,
    judge_substitution_marker,
)
from experiments.post_training.task_curation.ingest_stages.publication import declaration_notes
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.tests.ingest_fixtures import build_staged_job


def _seal_raw(tmp_path: Path, name: str, payload: bytes) -> ArtifactRef:
    raw = tmp_path / name
    raw.write_bytes(payload)
    return ArtifactRef(uri=str(raw), sha256=hashlib.sha256(payload).hexdigest())


def _jsonl_with_templates(task_spec: dict) -> bytes:
    rows = [{"task_spec": json.dumps({**task_spec, "id": f"task-{index}"})} for index in range(2)]
    return ("".join(json.dumps(row) + "\n" for row in rows)).encode()


class _Override:
    """The staged file override shape the scanner reads."""

    def __init__(self, uri: str):
        self.path = uri


def test_staged_task_specs_reads_jsonl(tmp_path):
    task_spec = {"grader": {"env": {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}}}
    raw = _seal_raw(tmp_path, "train.jsonl", _jsonl_with_templates(task_spec))
    specs = list(_staged_task_specs(_Override(raw.uri)))
    assert len(specs) == 2
    assert "${OPENAI_API_KEY}" in specs[0]


def test_staged_task_specs_reads_parquet(tmp_path):
    task_spec = json.dumps({"grader": {"collect": [{"env": {"JUDGE_MODEL": "${JUDGE_MODEL:-openai/gpt-4o-mini}"}}]}})
    table = pa.table({"task_spec": [task_spec, task_spec]})
    raw = tmp_path / "tasks.parquet"
    pq.write_table(table, raw)
    specs = list(_staged_task_specs(_Override(str(raw))))
    assert len(specs) == 2
    assert "${JUDGE_MODEL:-openai/gpt-4o-mini}" in specs[0]


def test_judge_substitution_marker_seals_the_declared_vars(tmp_path, monkeypatch):
    """The scan seals the marker with the declared env var names when the tasks template them."""
    task_spec = {
        "grader": {
            "collect": [
                {
                    "argv": ["bash", "-c", "run-grader"],
                    "env": {
                        "OPENAI_API_KEY": "${OPENAI_API_KEY}",
                        "REWARDKIT_JUDGE": "${JUDGE_MODEL:-openai/gpt-4o-mini}",
                    },
                }
            ]
        }
    }
    job = build_staged_job(tmp_path, monkeypatch, _jsonl_with_templates(task_spec))
    marker = judge_substitution_marker(job)
    assert set(marker) == {"judge-substitution"}
    record = read_ref(marker["judge-substitution"])
    assert record["source_id"] == job.inputs.source_id
    assert "OPENAI_API_KEY" in record["declared_env_vars"]
    assert "JUDGE_MODEL" in record["declared_env_vars"]


def test_judge_substitution_marker_absent_without_templates(tmp_path, monkeypatch):
    task_spec = {"grader": {"collect": [{"argv": ["bash", "-c", "run-grader"], "env": {}}]}}
    job = build_staged_job(tmp_path, monkeypatch, _jsonl_with_templates(task_spec))
    assert judge_substitution_marker(job) == {}


def test_markers_cover_the_declared_openai_surface():
    assert JUDGE_SUBSTITUTION_MARKERS == (
        "${OPENAI_API_KEY",
        "${OPENAI_BASE_URL",
        "${JUDGE_MODEL",
        "${REWARDKIT_JUDGE",
    )


def test_declaration_notes_appends_the_protocol_difference():
    starting = "prior qualification history"
    record = {"declared_env_vars": ["OPENAI_API_KEY", "JUDGE_MODEL"]}
    notes = declaration_notes(starting, (), record)
    assert starting in notes
    assert "source-judge-substitution ruling 2026-11-23" in notes
    assert "OPENAI_API_KEY, JUDGE_MODEL" in notes
    assert "api.together.xyz/v1" in notes
    assert "zai-org/GLM-5.3-Flash" in notes
    assert "payloads, rubric and contract are untouched" in notes


def test_declaration_notes_without_the_marker_stay_unchanged():
    starting = "prior qualification history"
    assert declaration_notes(starting, (), None) == starting
