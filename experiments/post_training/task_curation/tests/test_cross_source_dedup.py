# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for standalone cross-source deduplication workflow, duplicate map, and selection consumption."""

import base64
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.fingerprints import deduplication_key

from experiments.post_training.task_curation.cross_source_dedup import (
    DuplicateMapIndex,
    DuplicateMatchType,
    SourceInput,
    build_duplicate_map,
    exact_dedup_key,
    fingerprint_document,
    fingerprint_parquet_row,
    fingerprint_task_spec,
    scan_parquet_source,
    write_duplicate_map_artifacts,
)


def _harbor_task(
    task_id: str,
    prompt: str,
    verifier_path: str,
    verifier_body: str,
    *,
    docker_image: str = "ubuntu@sha256:" + "a" * 64,
    env: dict[str, str] | None = None,
) -> TaskCompendiumSpec:
    return TaskCompendiumSpec.model_validate(
        {
            "id": task_id,
            "source": {"dataset": "test", "revision": "0" * 40, "row": task_id, "importer_revision": "1"},
            "context": {"events": [{"type": "message", "role": "user", "content": prompt}]},
            "grader": {
                "kind": "script",
                "argv": ["pytest", verifier_path],
                "env": env or {},
                "placement": {"kind": "agent_machine"},
            },
            "environment_requirements": {"docker_image": docker_image, "command_semantics": "linux_process"},
            "resources": {
                "verifier": [
                    {
                        "path": verifier_path,
                        "source": {
                            "kind": "inline_file",
                            "content_base64": base64.b64encode(verifier_body.encode()).decode(),
                        },
                    }
                ]
            },
            "answer_type": "text",
            "answer_format": {"kind": "plain_text"},
        }
    )


def test_cross_source_dedup_separates_exact_and_subset_matches_and_elects_upstream_canonical(tmp_path: Path) -> None:
    sources = [
        SourceInput("FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k", "Available", 5976, True, False),
        SourceInput("FWeindel:validated-tasks/facet_v2", "Available", 775, False, True),
        SourceInput("Other:exact-mirror", "Pending", 100, True, False),
    ]

    t_orig = _harbor_task("orig-1", "## Objective\nSolve the audit.", "tests/test_audit.py", "def test_ok(): assert 1\n")
    t_exact = _harbor_task(
        "mirror-1", "## Objective\nSolve the audit.", "tests/test_audit.py", "def test_ok(): assert 1\n"
    )
    t_subset = _harbor_task(
        "fw-1",
        "# Objective\nSolve the audit.",
        "verifier/test_audit.py",
        "def test_ok(): assert 1\r\n",
        docker_image="python@sha256:" + "b" * 64,
    )
    t_unique = _harbor_task("orig-2", "## Objective\nOther task.", "tests/test_other.py", "def test_other(): assert 2\n")

    records = [
        fingerprint_task_spec(source_id=sources[0].source_id, task_id="orig-1", tc_spec=t_orig),
        fingerprint_task_spec(source_id=sources[2].source_id, task_id="mirror-1", tc_spec=t_exact),
        fingerprint_task_spec(source_id=sources[1].source_id, task_id="fw-1", tc_spec=t_subset),
        fingerprint_task_spec(source_id=sources[0].source_id, task_id="orig-2", tc_spec=t_unique),
    ]
    result = build_duplicate_map(load_id="load-test-1", sources=sources, records=records)

    assert result.raw_total_tasks == 4
    assert result.unique_total_tasks == 2
    assert result.exact_duplicate_tasks == 1
    assert result.subset_duplicate_tasks == 1
    assert result.total_duplicate_tasks == 2

    canonical_rows = [m for m in result.members if m.is_canonical]
    assert len(canonical_rows) == 1
    assert canonical_rows[0].canonical_source_id == sources[0].source_id
    assert canonical_rows[0].canonical_task_id == "orig-1"

    by_member = {(m.member_source_id, m.member_task_id): m for m in result.members}
    assert by_member[(sources[2].source_id, "mirror-1")].match_type == DuplicateMatchType.EXACT_DEDUP_KEY
    assert by_member[(sources[1].source_id, "fw-1")].match_type == DuplicateMatchType.SUBSET_CONTENT_HASH

    manifest = write_duplicate_map_artifacts(result, tmp_path / "dedup_out")
    assert manifest.unique_total_tasks == 2
    idx = DuplicateMapIndex.from_parquet(manifest.duplicate_map_uri)

    dropped = idx.dropped_members_for_sources(frozenset({sources[0].source_id, sources[1].source_id}))
    assert dropped == frozenset({(sources[1].source_id, "fw-1")})

    dropped_fw_only = idx.dropped_members_for_sources(frozenset({sources[1].source_id}))
    assert dropped_fw_only == frozenset()


def test_scan_parquet_source_reads_both_published_task_payload_shapes(tmp_path: Path) -> None:
    spec = _harbor_task("t1", "## Objective\nSolve the audit.", "tests/test_audit.py", "def test_ok(): assert 1\n")
    expected = fingerprint_task_spec(source_id="ignored", task_id="t1", tc_spec=spec)

    # Atlas v2 final rows carry the spec in `task_json` beside the flat prompt and grader columns.
    final_row = {
        "task_id": "t1",
        "prompt": "## Objective\nSolve the audit.",
        "task_json": json.dumps(spec.model_dump(mode="json")),
        "grader_config_json": "{}",
        "reference_solution": None,
    }
    final_path = tmp_path / "final.parquet"
    pq.write_table(pa.Table.from_pylist([final_row]), final_path)
    final_scan = scan_parquet_source("Example:final", str(final_path))
    assert (final_scan.raw_rows, len(final_scan.records), final_scan.rejections) == (1, 1, {})
    assert final_scan.records[0].exact_dedup_key == expected.exact_dedup_key
    assert final_scan.records[0].subset_content_hash == expected.subset_content_hash

    # Retained cohorts wrap the same spec in a lowered envelope, which must fingerprint identically.
    envelope_row = {"lowered_task_spec": json.dumps({"task": spec.model_dump(mode="json"), "runtime": {}})}
    cohort_path = tmp_path / "cohort.parquet"
    pq.write_table(pa.Table.from_pylist([envelope_row]), cohort_path)
    cohort_scan = scan_parquet_source("Example:cohort", str(cohort_path))
    assert cohort_scan.records[0].exact_dedup_key == expected.exact_dedup_key
    assert cohort_scan.records[0].subset_content_hash == expected.subset_content_hash

    # A row whose published spec is unreadable is reported, not silently dropped from the scan.
    broken_path = tmp_path / "broken.parquet"
    pq.write_table(pa.Table.from_pylist([{"task_id": "t1", "task_json": "{not json"}]), broken_path)
    assert scan_parquet_source("Example:broken", str(broken_path)).rejections == {"read/JSONDecodeError": 1}


def _verifyit_document(mode: str, *, expected: dict[str, object], docker_image: str) -> dict[str, object]:
    return {
        "id": "verifyit-task",
        "source": {"dataset": "test", "revision": "0" * 40, "row": "0", "importer_revision": "1"},
        "context": {"events": [{"type": "message", "role": "user", "content": "Add the numbers."}]},
        "grader": {"kind": "verifyit", "mode": mode, "parameters": {"expected": expected}},
        "environment_requirements": {"docker_image": docker_image, "command_semantics": "linux_process"},
        "answer_type": "text",
        "answer_format": {"kind": "plain_text"},
    }


def test_subset_content_hash_ignores_packaging_and_reads_the_verifier() -> None:
    """A repackager changes the environment; the subset key covers instruction text and verifier only."""
    original = _verifyit_document("math", expected={"a": 1}, docker_image="ubuntu@sha256:" + "a" * 64)
    repackaged = _verifyit_document("math", expected={"a": 1}, docker_image="python@sha256:" + "b" * 64)
    other_expectation = _verifyit_document("math", expected={"a": 2}, docker_image="ubuntu@sha256:" + "a" * 64)
    other_mode = _verifyit_document("mcq", expected={"a": 1}, docker_image="ubuntu@sha256:" + "a" * 64)

    def subset(document: dict[str, object]) -> str:
        return fingerprint_document(source_id="Example:verifyit", task_id="t", document=document).subset_content_hash

    assert subset(original) == subset(repackaged)
    assert subset(original) != subset(other_expectation)
    assert subset(original) != subset(other_mode)


def test_document_exact_key_matches_the_published_deduplication_key() -> None:
    """The scan keys published documents itself, so its key must equal the library's task key."""
    script = _harbor_task("script-task", "## Objective\nSolve it.", "tests/test_it.py", "def test_ok(): assert 1\n")
    verifyit = TaskCompendiumSpec.model_validate(
        {
            "id": "verifyit-task",
            "source": {"dataset": "test", "revision": "0" * 40, "row": "0", "importer_revision": "1"},
            "context": {"events": [{"type": "message", "role": "user", "content": "Add the numbers."}]},
            "grader": {"kind": "verifyit", "mode": "structured_exact", "parameters": {"expected": {"a": 1}}},
            "environment_requirements": {},
            "answer_type": "text",
            "answer_format": {"kind": "plain_text"},
            "labels": {"topic": "math"},
        }
    )
    for spec in (script, verifyit):
        assert exact_dedup_key(spec.model_dump(mode="json")) == deduplication_key(spec)


def test_a_legacy_row_without_a_spec_keeps_its_grading_contract_in_the_exact_key() -> None:
    """Two legacy rows that share a prompt but grade differently are not duplicates of each other."""
    base = {"task_id": "legacy-1", "prompt": "## Objective\nSolve it.", "grader_config_json": "{}"}
    same = {**base, "reference_solution": "the reference"}
    other_reference = {**base, "reference_solution": "a different reference"}
    other_config = {**base, "reference_solution": "the reference", "grader_config_json": '{"kind": "exit_code"}'}

    def fingerprint(row: dict[str, object]) -> tuple[str, str]:
        record = fingerprint_parquet_row("Example:legacy", row)
        assert record is not None
        return record.exact_dedup_key, record.subset_content_hash

    assert fingerprint(base) == fingerprint({**base})
    assert fingerprint(base)[0] != fingerprint(same)[0]
    assert fingerprint(same)[0] != fingerprint(other_reference)[0]
    assert fingerprint(same)[0] != fingerprint(other_config)[0]


def test_subset_content_hash_reads_the_script_settings_beside_the_verifier_files() -> None:
    """Sharing a prompt and verifier files does not make two tasks duplicates when their graders differ."""
    body = "def test_ok(): assert 1\n"
    baseline = _harbor_task("env-base", "## Objective\nSolve it.", "tests/test_it.py", body)
    same_env = _harbor_task("env-same", "## Objective\nSolve it.", "tests/test_it.py", body)
    other_env = _harbor_task("env-other", "## Objective\nSolve it.", "tests/test_it.py", body, env={"MODE": "strict"})

    def subset(spec: TaskCompendiumSpec) -> str:
        return fingerprint_task_spec(source_id="Example:script", task_id="t", tc_spec=spec).subset_content_hash

    assert subset(baseline) == subset(same_env)
    assert subset(baseline) != subset(other_env)


def test_fingerprint_reads_a_published_document_the_current_schema_refuses() -> None:
    """A cohort keeps its publisher's schema; a field this checkout rejects must not drop its rows."""
    document = {
        **_harbor_task("pinned", "## Objective\nSolve it.", "tests/test_it.py", "def test_ok(): assert 1\n").model_dump(
            mode="json"
        ),
        "schema_version": "0.30",
        "execution_requirements": {"cpus": 1, "memory_mb": 4096},
    }
    record = fingerprint_parquet_row("Example:cohort", {"id": "pinned", "task_spec": json.dumps(document)})
    assert record is not None
    assert record.task_id == "pinned"
    assert (
        record.exact_dedup_key
        == fingerprint_document(source_id="Example:cohort", task_id="pinned", document=document).exact_dedup_key
    )
