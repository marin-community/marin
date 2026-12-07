# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A repair landing with fresh dedup rows stages its pointer update cleanly.

The staging once pre-wrote the proposed dedup pointer into the worktree before
calling stage_update, whose pre-staging comparison reads that same file: every
repair carrying a fresh dedup receipt (a changed merge) failed its own race
gate — "registry pointers moved" against a quiet tip, retried to exhaustion
(the RST second-order repair). The pointer's write belongs to stage_update
alone, after the comparison.
"""

import subprocess
from pathlib import Path

import pytest

import experiments.post_training.task_curation.ingest_stages.landing as landing
import experiments.post_training.task_curation.ingest_stages.registry_update as registry_update
import experiments.post_training.task_curation.registry as registry_module
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    DEDUP_POINTER,
    FINGERPRINT_POINTER,
    LOCATOR_POINTER,
    RegistryPointers,
    publish_update,
    stage_update,
)
from experiments.post_training.task_curation.registry import RegistryReference
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from experiments.post_training.task_curation.tests.test_ingest_registry_update import RegistryArchive
from experiments.post_training.task_curation.tests.test_remediation_publish import (  # noqa: F401
    frozen_population,
    retained_receipt,
)


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


@pytest.fixture
def archive(tmp_path, monkeypatch):
    fake = RegistryArchive(tmp_path / "cache")
    monkeypatch.setattr(registry_module, "HfApi", lambda: fake)
    monkeypatch.setattr(registry_module, "hf_hub_download", fake.download)
    monkeypatch.setattr(registry_update, "HfApi", lambda: fake)
    monkeypatch.setattr(landing, "HfApi", lambda: fake)
    return fake


def test_a_changed_dedup_pointer_stages_cleanly_from_a_quiet_worktree(archive, tmp_path, request):
    """publish_update with fresh dedup rows changes the proposed dedup pointer; staging
    that update on a clean worktree (the state the landing rebuilt after its race
    discard) must pass the pre-staging comparison and write the proposed pointers —
    dedup included — only after it. A staging that pre-wrote the dedup pointer handed
    the comparison the PROPOSED pointer and failed every dedup-carrying repair as a
    registry race."""
    source, _retained = request.getfixturevalue("retained_receipt")
    fingerprint = FingerprintReference(uri="s3://fixture/survey.json", sha256="a" * 64, input_sha256="b" * 64)
    fingerprints = archive.store({source.info.id: fingerprint.model_dump(mode="json")}, "old-index.json")
    locators = archive.store(
        PopulationLocations(files={"e" * 64: "s3://fixture/first.parquet"}, prepared={}).model_dump(mode="json"),
        "old-locators.json",
    )
    registered = archive.store({source.info.id: {"receipt": "old"}}, "registered-dedup.json")
    expected = RegistryPointers(fingerprints=fingerprints, locators=locators, dedup=registered)

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "-q", "-b", "main")
    git(checkout, "config", "user.email", "fixture@example.test")
    git(checkout, "config", "user.name", "fixture")
    for path, reference in (
        (FINGERPRINT_POINTER, fingerprints),
        (LOCATOR_POINTER, locators),
        (DEDUP_POINTER, registered),
    ):
        target = checkout / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(reference.model_dump_json(indent=2) + "\n")
    git(checkout, "add", ".")
    git(checkout, "commit", "-q", "-m", "Quiet tip")

    fresh = {source.info.id: {"receipt": "fresh"}}
    update = publish_update(
        expected,
        {source.info.id: fingerprint},
        PopulationLocations(files={"e" * 64: "s3://fixture/first.parquet"}),
        registry_head=archive.head,
        dedup_rows=fresh,
    )
    assert update.proposed.dedup != expected.dedup, "the fresh receipt must change the merged document"

    stage_update(checkout, update, Path("update.json"))

    assert RegistryReference.model_validate_json((checkout / DEDUP_POINTER).read_bytes()) == update.proposed.dedup
    assert (
        RegistryReference.model_validate_json((checkout / FINGERPRINT_POINTER).read_bytes())
        == update.proposed.fingerprints
    )
    assert RegistryReference.model_validate_json((checkout / LOCATOR_POINTER).read_bytes()) == update.proposed.locators
