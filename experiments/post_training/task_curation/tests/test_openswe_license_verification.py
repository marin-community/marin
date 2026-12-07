# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-task base-commit licence verification: the canonical pick rule, the verdict
logic, the fail-closed pinned-evidence checks, and the keep-only staging."""

import hashlib
import json

import pytest

from experiments.post_training.task_curation.datasets.openswe import grader_repair
from experiments.post_training.task_curation.datasets.openswe.license_verification import (
    BYTE_IDENTICAL,
    COVERED,
    LICENSE_CHANGED,
    LICENSE_MISSING,
    PARTITION_PINNED,
    PINNED_UNLOCATED,
    SweepRepo,
    pick_license_file,
    read_sweep_repos,
    stage_keep_only_rows,
    verify_keep_rows,
)
from experiments.post_training.task_curation.datasets.openswe.sources import keep_release_rows


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sweep_repo(repo: str, pinned: str, files: dict[str, str], evidence_order: list[str] | None = None) -> SweepRepo:
    """files: path -> pinned content."""
    return SweepRepo(
        repo=repo,
        pinned_commit=pinned,
        license_files=tuple(files),
        pinned_sha256={path: sha(content) for path, content in files.items()},
    )


def partition_of(rows: list[dict]) -> dict:
    return {"keep": rows, "drop": []}


def keep_row(instance: str, repo: str, base: str, pinned: str, *, source_file: str = "openswe_other.jsonl") -> dict:
    return {
        "base_commit": base,
        "instance_id": instance,
        "license": "mit",
        "license_name": "mit",
        "repo": repo,
        "repo_license_ids": ["MIT"],
        "repo_pinned_commit": pinned,
        "repo_rule": "P1",
        "repo_verdict": "PASS",
        "source_file": source_file,
    }


def results_document(repos: list[SweepRepo]) -> dict:
    """The sweep results shape: per-repo license_files + license_file evidence."""
    out = {"repos": {}}
    for record in repos:
        evidence = [
            {
                "kind": "license_file",
                "license_ids": ["MIT"],
                "sha256": record.pinned_sha256[path],
                "url": f"https://github.com/{record.repo}/blob/{record.pinned_commit}/{path}",
            }
            for path in record.license_files
        ]
        out["repos"][record.repo] = {
            "evidence": evidence,
            "license_files": list(record.license_files),
            "pinned_commit": record.pinned_commit,
            "verdict": "PASS",
        }
    return out


def test_pick_license_file_prefers_the_root_then_the_canonical_name():
    """The pick rule validated 308/308 against the openswe_oss verification artifact:
    root-level beats nested, then license > license.md > license.txt > copying > other,
    path as the tiebreak."""
    assert pick_license_file(["LICENSE.txt", "docs/source/meta/license.rst"]) == "LICENSE.txt"
    assert pick_license_file([".github/license_header.txt", "LICENSE"]) == "LICENSE"
    assert pick_license_file(["CTFd/themes/core-beta/LICENSE", "LICENSE"]) == "LICENSE"
    assert pick_license_file(["COPYING.txt", "LICENSE.txt"]) == "LICENSE.txt"
    assert pick_license_file(["COPYING", "LICENSE"]) == "LICENSE"
    assert pick_license_file(["docs/fides/docs/license.md", "fidesctl/LICENSE"]) == "fidesctl/LICENSE"
    assert pick_license_file(["LICENSE.md", "license.txt", "metcalcpy/LICENSE"]) == "LICENSE.md"
    assert pick_license_file(["LICENSE", "libs/community/LICENSE", "libs/genai/LICENSE"]) == "LICENSE"
    assert pick_license_file(["only/nested/COPYING"]) == "only/nested/COPYING"


def test_verify_covers_partition_pinned_rows_without_a_fetch():
    pinned = "a" * 40
    repo = sweep_repo("01-ai/YiDong", pinned, {"LICENSE": "MIT license\n"})
    partition = partition_of([keep_row("01-ai__YiDong-26", "01-ai/YiDong", pinned, pinned)])
    verification = verify_keep_rows(partition, {"01-ai/YiDong": repo}, "openswe_other.jsonl", fetch=lambda *_: None)
    assert verification["totals"] == {
        "covered": 1,
        "keep_rows": 1,
        "license_changed_at_base_commit": 0,
        "license_missing_at_base_commit": 0,
        "pinned_evidence_unlocated": 0,
    }
    row = verification["rows"][0]
    assert row["verdict"] == COVERED
    assert row["evidence"] == "partition_pinned_evidence"
    assert verification["repos_verified"] == 0
    assert verification["upstream_pin"].startswith("GAIR/OpenSWE@")


def test_verify_comparing_bytes_at_base_commits():
    pinned = "a" * 40
    other_commit = "b" * 40
    third_commit = "c" * 40
    repo = sweep_repo("sdv-dev/SDV", pinned, {"LICENSE": "MIT license\n"})
    partition = partition_of(
        [
            keep_row("sdv-dev__SDV-1", "sdv-dev/SDV", pinned, pinned),
            keep_row("sdv-dev__SDV-2", "sdv-dev/SDV", other_commit, pinned),
            keep_row("sdv-dev__SDV-3", "sdv-dev/SDV", third_commit, pinned),
        ]
    )

    def fetch(repo_name: str, commit: str, path: str) -> bytes | None:
        assert path == "LICENSE"
        if commit == other_commit:
            return b"MIT license\n"  # byte-identical at the base commit
        if commit == third_commit:
            return b"Apache License\n"  # changed
        raise AssertionError(f"unexpected fetch {commit}")

    verification = verify_keep_rows(partition, {"sdv-dev/SDV": repo}, "openswe_other.jsonl", fetch=fetch)
    verdicts = {row["instance_id"]: row for row in verification["rows"]}
    assert verdicts["sdv-dev__SDV-1"]["verdict"] == COVERED
    assert verdicts["sdv-dev__SDV-1"]["evidence"] == "partition_pinned_evidence"
    assert verdicts["sdv-dev__SDV-2"]["verdict"] == COVERED
    assert verdicts["sdv-dev__SDV-2"]["evidence"] == {
        "base_commit_sha256": sha("MIT license\n"),
        "license_path": "LICENSE",
        "pinned_commit": pinned,
        "pinned_sha256": sha("MIT license\n"),
    }
    assert verdicts["sdv-dev__SDV-3"]["verdict"] == LICENSE_CHANGED
    assert verification["totals"]["covered"] == 2
    assert verification["totals"]["license_changed_at_base_commit"] == 1
    assert verification["repos_verified"] == 1


def test_verify_marks_a_missing_licence_file_at_the_base_commit():
    pinned = "a" * 40
    repo = sweep_repo("dbt-labs/dbt-core", pinned, {"LICENSE.md": "Apache\n"})
    partition = partition_of([keep_row("dbt-labs__dbt-core-1", "dbt-labs/dbt-core", "b" * 40, pinned)])
    verification = verify_keep_rows(partition, {"dbt-labs/dbt-core": repo}, "openswe_other.jsonl", fetch=lambda *_: None)
    row = verification["rows"][0]
    assert row["verdict"] == LICENSE_MISSING
    assert row["evidence"]["base_commit_sha256"] is None
    assert verification["totals"]["license_missing_at_base_commit"] == 1


def test_verify_marks_an_unlocated_repo_and_fails_closed_on_a_pin_mismatch():
    partition = partition_of([keep_row("gone__repo-1", "gone/repo", "b" * 40, "a" * 40)])
    verification = verify_keep_rows(partition, {}, "openswe_other.jsonl", fetch=lambda *_: None)
    row = verification["rows"][0]
    assert row["verdict"] == PINNED_UNLOCATED
    assert row["evidence"] == "pinned_evidence_unlocated"
    assert verification["repos_unlocated"] == ["gone/repo"]

    # the partition and the sweep pin the repo at different commits: hard error
    repo = sweep_repo("gone/repo", "f" * 40, {"LICENSE": "MIT\n"})
    with pytest.raises(ValueError, match="pinned"):
        verify_keep_rows(partition, {"gone/repo": repo}, "openswe_other.jsonl", fetch=lambda *_: None)


def test_read_sweep_repos_binds_the_evidence_digests_to_the_pinned_commit():
    pinned = "a" * 40
    record = results_document([sweep_repo("01-ai/YiDong", pinned, {"client/py/LICENSE": "MIT license\n"})])
    repos = read_sweep_repos(record)
    assert repos["01-ai/YiDong"].pinned_sha256 == {"client/py/LICENSE": sha("MIT license\n")}
    # an evidence URL at another commit refuses: the digest is not the pinned file's
    bad = json.loads(json.dumps(record))
    bad["repos"]["01-ai/YiDong"]["evidence"][0][
        "url"
    ] = f"https://github.com/01-ai/YiDong/blob/{'b' * 40}/client/py/LICENSE"
    with pytest.raises(ValueError, match="pinned commit"):
        read_sweep_repos(bad)


def test_stage_keep_only_rows_writes_the_verified_population(tmp_path):
    pinned = "a" * 40
    other_commit = "b" * 40
    repo = sweep_repo("01-ai/YiDong", pinned, {"LICENSE": "MIT license\n"})
    rows = [
        keep_row("01-ai__YiDong-26", "01-ai/YiDong", pinned, pinned),
        keep_row("01-ai__YiDong-27", "01-ai/YiDong", other_commit, pinned),
        keep_row("01-ai__YiDong-28", "01-ai/YiDong", other_commit, pinned),
    ]
    partition = partition_of(rows)

    def fetch(repo_name: str, commit: str, path: str) -> bytes | None:
        return b"MIT license\n" if commit == other_commit else None

    verification = verify_keep_rows(partition, {"01-ai/YiDong": repo}, "openswe_other.jsonl", fetch=fetch)
    upstream = [
        {"instance_id": "01-ai__YiDong-26", "problem_statement": "a"},
        {"instance_id": "01-ai__YiDong-27", "problem_statement": "b"},
        {"instance_id": "01-ai__YiDong-28", "problem_statement": "c"},
    ]
    manifest = stage_keep_only_rows(verification, partition, "openswe_other.jsonl", upstream, tmp_path)
    assert manifest["rows"] == 3
    assert manifest["source_file"] == "openswe_other.jsonl"
    staged = [json.loads(line) for line in (tmp_path / "openswe_other-keep-only.jsonl").read_text().splitlines()]
    assert [row["instance_id"] for row in staged] == ["01-ai__YiDong-26", "01-ai__YiDong-27", "01-ai__YiDong-28"]
    by_id = {row["instance_id"]: row for row in staged}
    assert by_id["01-ai__YiDong-26"]["license_partition"]["verification"] == PARTITION_PINNED
    assert by_id["01-ai__YiDong-26"]["license_partition"]["base_commit_sha256"] is None
    assert by_id["01-ai__YiDong-27"]["license_partition"]["verification"] == BYTE_IDENTICAL
    assert by_id["01-ai__YiDong-27"]["license_partition"]["base_commit_sha256"] == sha("MIT license\n")
    assert by_id["01-ai__YiDong-26"]["problem_statement"] == "a"  # the upstream record verbatim
    assert "license_changed_at_base_commit" in manifest["excluded_by_verification"]


def test_stage_keep_only_rows_fails_closed_on_an_upstream_gap(tmp_path):
    pinned = "a" * 40
    repo = sweep_repo("01-ai/YiDong", pinned, {"LICENSE": "MIT license\n"})
    partition = partition_of([keep_row("01-ai__YiDong-26", "01-ai/YiDong", pinned, pinned)])
    verification = verify_keep_rows(partition, {"01-ai/YiDong": repo}, "openswe_other.jsonl", fetch=lambda *_: None)
    with pytest.raises(ValueError, match="does not carry"):
        stage_keep_only_rows(verification, partition, "openswe_other.jsonl", [], tmp_path)


def test_keep_release_rows_loads_the_sibling_release_from_a_local_checkout(tmp_path):
    """The keep-only population load parameterizes the release pin: the rows file
    derives from the manifest's own source file, and the pinned-population check
    binds the manifest to the licence verification's population."""

    def row(instance: str) -> dict:
        return {
            "instance_id": instance,
            "repo": "01-ai/YiDong",
            "base_commit": "a" * 40,
            "problem_statement": "s",
            "patch": "p",
            "test_patch": "t",
            "eval_script": "e",
            "Dockerfile": "FROM openswe-python-3.12",
            "image_name": "openswe--01-ai__YiDong-26",
            "license_partition": {"repo_license_ids": ["MIT"], "repo_rule": "P1", "repo_verdict": "PASS"},
        }

    manifest = {
        "rows": 2,
        "source_file": "openswe_other.jsonl",
        "admission_boundary": "s3://partition.json",
        "upstream": {"dataset_id": "GAIR/OpenSWE", "revision": "a" * 40},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "openswe_other-keep-only.jsonl").write_text(
        json.dumps(row("01-ai__YiDong-26")) + "\n" + json.dumps(row("01-ai__YiDong-27")) + "\n"
    )
    rows = keep_release_rows(str(tmp_path), pinned_population=2)
    assert [r.instance_id for r in rows] == ["01-ai__YiDong-26", "01-ai__YiDong-27"]
    assert rows[0].dockerfile == "FROM openswe-python-3.12"
    # the pinned-population check fails closed against the manifest's own claim
    with pytest.raises(ValueError, match="pinned population is"):
        keep_release_rows(str(tmp_path))


def test_keep_release_rows_loads_the_sibling_rows_without_patches(tmp_path):
    """The sibling source file's rows carry no gold or test patch: the load keeps
    them empty (the grader classification treats an empty patch as no golden
    apply) instead of crashing on the release's own schema."""

    record = {
        "instance_id": "01-ai__YiDong-26",
        "repo": "01-ai/YiDong",
        "base_commit": "a" * 40,
        "problem_statement": "s",
        "eval_script": "e",
        "Dockerfile": "FROM openswe-python-3.12",
        "image_name": "openswe--01-ai__YiDong-26",
        "license_partition": {"repo_license_ids": ["MIT"], "repo_rule": "P1", "repo_verdict": "PASS"},
        "FAIL_TO_PASS": [],
        "PASS_TO_PASS": [],
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"rows": 1, "source_file": "openswe_other.jsonl"}))
    (tmp_path / "openswe_other-keep-only.jsonl").write_text(json.dumps(record) + "\n")
    rows = keep_release_rows(str(tmp_path), pinned_population=1)
    assert rows[0].patch == "" and rows[0].test_patch == ""
    classification = grader_repair.classify_grader(rows[0])
    assert classification.golden_digest is None  # no golden patch to excise
