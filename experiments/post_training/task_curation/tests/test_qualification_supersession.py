# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A landed qualification pointer can be superseded by a valid repair re-qualification."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from taskcompendium.identity import canonical_sha256

import experiments.post_training.task_curation.registry as registry_module
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.ingest_stages import qualification_run
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig
from experiments.post_training.task_curation.registry import RegistryReference
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.tests.test_remediation_publish import (  # noqa: F401
    frozen_population,
    retained_receipt,
)


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


@pytest.fixture()
def checkout(tmp_path: Path) -> Path:
    """A local repository whose origin carries an atlas-env-audit branch."""
    repo = tmp_path / "checkout"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Test Fixture")
    git(repo, "config", "user.email", "fixture@example.test")
    (repo / "seed.txt").write_text("seed\n")
    git(repo, "add", "seed.txt")
    git(repo, "commit", "-m", "base")
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", str(origin))
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "origin", "main:atlas-env-audit")
    return repo


@pytest.fixture()
def landed_admission(checkout, tmp_path, request, monkeypatch):
    """A source whose qualification already landed: the pointer sits on the remote tip."""
    source, retained = request.getfixturevalue("retained_receipt")
    policy = IngestConfig(
        source_id=source.info.id,
        upstream={
            "repository": retained.publication.plan.source_dataset_id,
            "revision": retained.publication.plan.source_revision,
            "path": "tasks.parquet",
        },
        intended_use=("train",),
        converter_module="experiments.post_training.task_curation.ingest_stages.converters.litmus",
        cluster="cw-us-east-02a",
        mode="repair",
    )
    admission = IngestAdmission(source_id=source.info.id, policy=policy, retained=retained)
    directory = REGISTRATION_DIRECTORY.relative_to(Path(qualification_run.__file__).resolve().parents[4])
    pointer_path = checkout / directory / f"{canonical_sha256(admission.source_id)}.json"
    pointer_path.parent.mkdir(parents=True)
    objects = tmp_path / "objects"
    objects.mkdir()

    def fake_download(*, repo_id, repo_type, revision, filename):
        return str(objects / Path(filename).name)

    monkeypatch.setattr(registry_module, "hf_hub_download", fake_download)

    def publish(record, *, commit=True):
        payload = json.dumps({record.source_id: record.model_dump(mode="json")}).encode()
        digest = hashlib.sha256(payload).hexdigest()
        (objects / f"{digest}.json").write_bytes(payload)
        pointer_path.write_text(
            RegistryReference(
                repo="fixture/registry", revision="a" * 40, path=f"{digest}.json", sha256=digest
            ).model_dump_json()
        )
        if commit:
            git(checkout, "add", ".")
            git(checkout, "commit", "-m", "Record qualification")
            git(checkout, "push", "origin", "main:atlas-env-audit")

    publish(admission)
    execution = IngestExecution(
        policy=policy,
        source_revision=git(checkout, "rev-parse", "HEAD"),
        artifact_version="test",
        artifact_root=str(tmp_path / "artifacts"),
        worker_argv=("uv", "run", "--no-sync", "python", "-m", "worker"),
        initial_artifacts={},
    )
    return checkout, execution, admission, publish


def requalified_admission(admission) -> IngestAdmission:
    """A second, fully valid qualification of the same declared pin.

    Every field that binds the publication revision — the publication receipt,
    the retained census input, the dedup evidence — moves together, the way a
    real re-qualification republishes the population under a new output pin.
    """
    raw = admission.model_dump_json()
    old = admission.retained.publication.revision
    if raw.count(old) < 2:
        raise AssertionError("fixture publication revision must bind the retained evidence")
    return IngestAdmission.model_validate_json(raw.replace(old, "7" * 40))


def report_ref(checkout, tmp_path, admission) -> ArtifactRef:
    """A completed-worker report whose admission output is the new qualification.

    The admission artifact holds the record directly (publication.py seals
    ``admission.model_dump``), the way the real complete stage writes it.
    """
    root = tmp_path / "admission.json"
    payload = json.dumps(admission.model_dump(mode="json")).encode()
    root.write_bytes(payload)
    body = json.dumps(
        {"outputs": {"admission": {"uri": str(root), "sha256": hashlib.sha256(payload).hexdigest()}}}
    ).encode()
    path = tmp_path / "complete-report.json"
    path.write_bytes(body)
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(body).hexdigest())


def test_the_same_admission_recovers_the_interrupted_push(landed_admission, tmp_path) -> None:
    """An identical registered admission means the push already landed; the revision returns."""
    checkout, execution, admission, _ = landed_admission
    report = report_ref(checkout, tmp_path, admission)
    revision = qualification_run.already_landed(execution, report, checkout)
    assert revision == git(checkout, "rev-parse", "origin/atlas-env-audit")


def test_a_valid_supersession_returns_none(landed_admission, tmp_path) -> None:
    """A repair re-qualification of the same declared pin supersedes the registered pointer."""
    checkout, execution, admission, _publish = landed_admission
    requalified = requalified_admission(admission)
    report = report_ref(checkout, tmp_path, requalified)
    assert qualification_run.already_landed(execution, report, checkout) is None


def test_a_foreign_source_pointer_still_refuses(landed_admission, tmp_path) -> None:
    """A pointer whose registry object holds another source's admission refuses.

    The pointer file is keyed by this source, but the content-addressed object
    it references could belong to another source (a mis-registered pointer):
    the supersession never crosses source identities.
    """
    checkout, execution, admission, publish = landed_admission
    miskeyed = admission.model_copy(update={"source_id": "Marin:another"})
    publish(miskeyed)
    report = report_ref(checkout, tmp_path, admission)
    with pytest.raises(ValueError, match="A different qualification is already registered"):
        qualification_run.already_landed(execution, report, checkout)


def test_the_recovered_landing_seals_without_a_replacement(landed_admission, tmp_path, monkeypatch) -> None:
    """The driver's crash-recovery path seals its receipt: an interrupted push whose
    registration already equals this admission resolves from the remote and seals
    both code identities beside a null replacement (ruling 2026-12-01's condition 3:
    the equality branch keeps its crash-recovery meaning and replaces nothing)."""
    checkout, execution, admission, _ = landed_admission
    report = report_ref(checkout, tmp_path, admission)
    landing_log = tmp_path / "landing-log.jsonl"

    revision = qualification_run.land_qualification(execution, report, checkout, landing_log)

    assert revision == git(checkout, "rev-parse", "origin/atlas-env-audit")
    receipt = json.loads((tmp_path / "artifacts" / "landing.json").read_text())
    assert receipt["revision"] == revision
    assert receipt["landing_code_revision"] == git(checkout, "rev-parse", "HEAD")
    assert receipt["replaced_registration"] is None


def test_the_superseding_landing_types_the_replaced_pointer_in_its_receipt(
    landed_admission, tmp_path, request, monkeypatch
) -> None:
    """A sanctioned supersession stages, pushes, and seals the replaced pointer beside
    both code identities (ruling 2026-12-01: the replacement is typed in the landing
    receipt). The staged attempt stands in for the real worktree push; the receipt
    must carry the OLD registration's content address."""
    checkout, execution, admission, _publish = landed_admission
    source, retained = request.getfixturevalue("retained_receipt")
    requalified = requalified_admission(admission)
    report = report_ref(checkout, tmp_path, requalified)
    landing_log = tmp_path / "landing-log.jsonl"
    old_pointer = json.loads(
        (
            checkout
            / REGISTRATION_DIRECTORY.relative_to(Path(qualification_run.__file__).resolve().parents[4])
            / f"{canonical_sha256(admission.source_id)}.json"
        ).read_text()
    )
    staged = []

    def staged_attempt(execution, report, target, landing_log):
        staged.append(target)
        (target / "pointer.json").write_text("{}\n")
        git(target, "add", "pointer.json")
        git(target, "commit", "-m", "Register a measured Atlas source qualification")
        return git(target, "rev-parse", "HEAD")

    monkeypatch.setattr(qualification_run, "prepare_landing_environment", lambda target: None)
    monkeypatch.setattr(qualification_run, "commit_qualification", staged_attempt)
    monkeypatch.setattr(
        qualification_run,
        "catalog_snapshot",
        lambda root: {
            "starting": {
                source.info.id: {
                    "id": source.info.id,
                    "status": "Excluded",
                    "dataset_id": retained.publication.plan.source_dataset_id,
                    "dataset_revision": retained.publication.plan.source_revision,
                    "exclusion_claims": [
                        {
                            "reason": "no-supported-backend",
                            "evidence": {
                                "kind": "check-output",
                                "message": "fixture",
                                "uri": "https://example.test/exclusion",
                                "sha256": None,
                            },
                        }
                    ],
                }
            },
            "catalog": {},
        },
    )

    revision = qualification_run.land_qualification(execution, report, checkout, landing_log)

    assert revision and staged, "the sanctioned supersession reached the staging"
    receipt = json.loads((tmp_path / "artifacts" / "landing.json").read_text())
    assert receipt["replaced_registration"] == old_pointer
