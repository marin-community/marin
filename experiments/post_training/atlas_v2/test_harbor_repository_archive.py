# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A Harbor repository is archived by staging one package archive per task, not by listing repository files."""

import json
from uuid import uuid4

import fsspec
import pytest

from experiments.post_training.atlas_v2.adapters.main_converter import _row_hooks, _unwrap_curation_recipe
from experiments.post_training.atlas_v2.adapters.s3_store import open_object_store
from experiments.post_training.atlas_v2.adapters.source_specs import convert_rl_data_source
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import RunVerb, SourceFormat
from experiments.post_training.atlas_v2.stages import archive as archive_module
from experiments.post_training.atlas_v2.stages.archive import run_archive
from experiments.post_training.atlas_v2.stages.convert import _discover_matching_files
from experiments.post_training.atlas_v2.stages.license_check import StaticLicenseFetcher, run_license_check
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource
from experiments.post_training.task_curation.sources import all_sources

HARBOR_REPOSITORY_SOURCE = "Harbor:swebench-science-pi-xhigh"


class _RefusingFetcher:
    """Fails if stage 2 falls back to listing the repository's files."""

    def resolve_and_list(self, upstream, *, files=None):
        raise AssertionError(f"listed repository files for {upstream.repo}")


@pytest.fixture
def source():
    declared = all_sources()[HARBOR_REPOSITORY_SOURCE]
    return convert_rl_data_source(declared, spec_commit_sha="HEAD")


def test_a_harbor_repository_is_archived_one_package_archive_per_task(tmp_path, monkeypatch, source):
    assert source.converter.config["source_root"] == "tasks"
    db = LocalAtlasDb(str(tmp_path / "atlas_v2.db"))
    permit = StaticLicenseFetcher({source.upstream.repo: ("mit",)})
    run_license_check(
        db=db,
        fetcher=permit,
        source=source,
        verb=RunVerb.INGEST,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="HEAD",
    )
    staged: list[tuple[str, str, str]] = []

    def stage(repo: str, revision: str, output, *, root: str = "") -> None:
        staged.append((repo, revision, root))
        for name in ("task_001", "task_002"):
            (output / "tasks" / f"{name}.tar.gz").write_bytes(f"{name} archive".encode(), auto_mkdir=True)

    monkeypatch.setattr(archive_module, "stage_repository_packages", stage)
    monkeypatch.chdir(tmp_path)
    storage_root = "store"
    receipt = run_archive(
        db=db,
        store=open_object_store(""),
        fetcher=_RefusingFetcher(),
        source=source,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="HEAD",
        storage_root=storage_root,
    )

    assert staged == [(source.upstream.repo, source.upstream.revision, "tasks")]
    assert receipt.output_ref["disposition"] == "pass"
    assert receipt.output_ref["file_count"] == 2
    with fsspec.open(receipt.output_ref["manifest_uri"]) as reader:
        manifest = json.load(reader)
    assert [entry["relpath"] for entry in manifest["files"]] == ["tasks/task_001.tar.gz", "tasks/task_002.tar.gz"]
    assert all(entry["sha256"] for entry in manifest["files"])


def test_a_harbor_repository_with_no_staged_packages_fails_closed(tmp_path, monkeypatch, source):
    db = LocalAtlasDb(str(tmp_path / "atlas_v2.db"))
    run_license_check(
        db=db,
        fetcher=StaticLicenseFetcher({source.upstream.repo: ("mit",)}),
        source=source,
        verb=RunVerb.INGEST,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="HEAD",
    )
    monkeypatch.setattr(archive_module, "stage_repository_packages", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    storage_root = "store"

    receipt = run_archive(
        db=db,
        store=open_object_store(""),
        fetcher=_RefusingFetcher(),
        source=source,
        run_id=uuid4(),
        iris_job_id=None,
        stage_commit_sha="HEAD",
        storage_root=storage_root,
    )

    assert "staged no task packages under 'tasks'" in receipt.output_ref["error"]


def test_harbor_conversion_accepts_one_package_archive_per_task():
    manifest = {
        "files": [
            {"relpath": "tasks/task_001.tar.gz"},
            {"relpath": "task.json"},
            {"relpath": "README.md"},
        ]
    }

    discovered = _discover_matching_files(manifest, SourceFormat.HARBOR)

    assert [entry["relpath"] for entry in discovered] == ["tasks/task_001.tar.gz", "task.json"]


def test_a_harbor_package_source_declares_no_row_select_or_decode_hooks():
    """Its rows are packages, so the converter must not reach for the row-per-record hooks it lacks."""
    package_recipe = _unwrap_curation_recipe(all_sources()[HARBOR_REPOSITORY_SOURCE].config)
    assert isinstance(package_recipe, CurationRecipe)
    assert isinstance(package_recipe.dataset, HarborRepoSource)
    assert _row_hooks(package_recipe.dataset) == (None, None)

    row_recipe = _unwrap_curation_recipe(all_sources()["lm-eval:gsm8k_cot"].config)
    assert isinstance(row_recipe, CurationRecipe)
    assert _row_hooks(row_recipe.dataset) == (row_recipe.dataset.select, row_recipe.dataset.decode)
