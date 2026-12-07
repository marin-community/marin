# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A committed repair can supersede exactly its measured predecessor release."""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.post_training.task_curation import declaration_audit, record_family_supersession, registry
from experiments.post_training.task_curation.declaration_audit import DeclaredPin, ReleasePin, audit_families
from experiments.post_training.task_curation.family_supersession import (
    RETAINED_DIRECTORY,
    FamilySupersession,
    SupersededPin,
    append_supersession,
    committed_supersessions,
    validate_supersession,
)
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.ingest_stages.ingest_config import (
    Improvement,
    ImprovementChange,
    IngestConfig,
    IngestMode,
)
from experiments.post_training.task_curation.record_family_supersession import fold_family_supersession
from experiments.post_training.task_curation.registry import RegistryReference
from experiments.post_training.task_curation.remediation_binding import RetainedReleaseReceipt
from experiments.post_training.task_curation.tests.test_declaration_audit import layer
from experiments.post_training.task_curation.tests.test_remediation_publish import (  # noqa: F401
    frozen_population,
    retained_receipt,
)


@pytest.fixture
def repair_commit(tmp_path, request, monkeypatch):
    source, retained = request.getfixturevalue("retained_receipt")
    plan = retained.publication.plan
    policy = IngestConfig(
        source_id=source.info.id,
        upstream={"repository": plan.source_dataset_id, "revision": plan.source_revision, "path": "tasks.parquet"},
        intended_use=("train",),
        converter_module="experiments.post_training.task_curation.ingest_stages.converters.litmus",
        cluster="cw-us-east-02a",
        mode="repair",
    )
    admission = IngestAdmission(source_id=source.info.id, policy=policy, retained=retained)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.test"], cwd=checkout, check=True)
    subprocess.run(["git", "config", "user.name", "Fixture"], cwd=checkout, check=True)
    directory = REGISTRATION_DIRECTORY.relative_to(Path(declaration_audit.__file__).resolve().parents[3])
    pointer_path = checkout / directory / "repair.json"
    pointer_path.parent.mkdir(parents=True)
    objects = tmp_path / "objects"
    objects.mkdir()
    monkeypatch.setattr(registry, "hf_hub_download", lambda *, filename, **kwargs: str(objects / filename))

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
            subprocess.run(["git", "add", "."], cwd=checkout, check=True)
            subprocess.run(["git", "commit", "-qm", "Record qualification"], cwd=checkout, check=True)

    publish(admission)
    return checkout, admission, publish, pointer_path


def audit_repair(checkout, admission, *, predecessor=None, selected=None):
    publication = admission.retained.publication
    upstream = admission.policy.upstream
    predecessor = predecessor or ReleasePin(upstream.repository, upstream.revision)
    selected = selected or ReleasePin(publication.repo, publication.revision)
    canonical = layer(
        source_ids=frozenset({admission.source_id}),
        selected={admission.source_id: selected},
        repair_admissions=declaration_audit.committed_repair_admissions(checkout),
    )
    return audit_families({}, layer=canonical, releases={admission.source_id: predecessor})


def test_committed_repair_accepts_only_its_predecessor_and_own_output(repair_commit):
    checkout, admission, _, _ = repair_commit
    findings, notes = audit_repair(checkout, admission)
    assert findings == []
    assert any("superseded-by-repair-admission" in note for note in notes)
    old = ReleasePin(admission.policy.upstream.repository, admission.policy.upstream.revision)
    output = ReleasePin(admission.retained.publication.repo, admission.retained.publication.revision)
    for predecessor, selected in (
        (replace(old, repo="another/predecessor"), output),
        (replace(old, revision="9" * 40), output),
        (old, replace(output, repo="another/output")),
        (old, replace(output, revision="9" * 40)),
    ):
        findings, notes = audit_repair(checkout, admission, predecessor=predecessor, selected=selected)
        assert len(findings) == 1
        assert notes == []


def test_uncommitted_repair_output_cannot_supersede_a_release(repair_commit):
    checkout, admission, publish, _ = repair_commit
    changed = admission.model_copy(
        update={
            "retained": admission.retained.model_copy(
                update={"publication": admission.retained.publication.model_copy(update={"revision": "9" * 40})}
            )
        }
    )
    publish(changed, commit=False)
    findings, notes = audit_repair(checkout, changed)
    assert len(findings) == 1
    assert notes == []


@pytest.mark.parametrize(
    "family", ["census receipts", "within-source dedup", "lexical receipts", "grading census receipts"]
)
def test_repair_sealed_families_supersede_only_the_measured_predecessor(repair_commit, family):
    checkout, admission, _, _ = repair_commit
    publication = admission.retained.publication
    upstream = admission.policy.upstream
    previous = DeclaredPin(admission.source_id, upstream.repository, upstream.revision, "old-importer")
    canonical = layer(
        source_ids=frozenset({admission.source_id}),
        selected={admission.source_id: ReleasePin(publication.repo, publication.revision)},
        repair_admissions=declaration_audit.committed_repair_admissions(checkout),
    )
    findings, notes = audit_families({family: {admission.source_id: previous}}, layer=canonical)
    assert findings == []
    assert any("superseded-by-repair-admission" in note for note in notes)
    for mismatched in (replace(previous, dataset_id="another/source"), replace(previous, dataset_revision="9" * 40)):
        findings, notes = audit_families({family: {admission.source_id: mismatched}}, layer=canonical)
        assert len(findings) == 1
        assert notes == []
    canonical = replace(canonical, selected={admission.source_id: ReleasePin(publication.repo, "9" * 40)})
    findings, notes = audit_families({family: {admission.source_id: previous}}, layer=canonical)
    assert len(findings) == 1
    assert notes == []


def test_an_ingest_admission_supersedes_a_previously_bound_release(repair_commit):
    """A first-time ingest admission replacing a previously bound retained release of the
    same source establishes the supersession.

    The committed receipt pointer in the retained-release family is the proof the old
    release was bound, and the gates hold on the exact source identity and the sealed
    common input (the coordinator's supersession ruling for the NuminaMath-LEAN rebuild).
    """
    checkout, admission, publish, _ = repair_commit
    policy = admission.policy.model_copy(update={"mode": IngestMode.INGEST})
    changed = IngestAdmission.model_validate(
        {**admission.model_dump(mode="json"), "policy": policy.model_dump(mode="json")}
    )
    publish(changed)
    findings, notes = audit_repair(checkout, changed)
    assert findings == []
    assert any("superseded-by-repair-admission" in note for note in notes)


def test_an_improve_admission_supersedes_the_served_release(repair_commit):
    """An improve admission is a sanctioned re-qualification of an already-served source:
    like a repair, it selects a new retained publication while the committed
    retained-release receipt still names the served release, so the same
    supersession gates apply (the curriculum-easy improve landing, the first
    improve-mode qualification, failed exactly this audit row).
    """
    checkout, admission, publish, _ = repair_commit
    policy = admission.policy.model_copy(
        update={
            "mode": IngestMode.IMPROVE,
            "improvement": Improvement(
                changes=(ImprovementChange.ENVIRONMENT_REBUILD,),
                evidence="hf://datasets/fixture-improve-evidence/improvement-lineage.json",
                build_context_root="s3://marin-us-east-08a/marin/images/env-cad0c4de9d894756/2026.10.08/",
            ),
        }
    )
    changed = IngestAdmission.model_validate(
        {**admission.model_dump(mode="json"), "policy": policy.model_dump(mode="json")}
    )
    publish(changed)
    findings, notes = audit_repair(checkout, changed)
    assert findings == []
    assert any("superseded-by-repair-admission" in note for note in notes)


def test_the_improve_landing_folds_the_superseded_retained_receipt_into_a_record(repair_commit, monkeypatch):
    """The improve landing's family-supersession fold covers improve admissions: the
    curriculum-easy improve landing (the first improve-mode qualification) failed the
    declaration audit's retained-release row because the fold was repair-only."""
    checkout, admission, publish, pointer_path = repair_commit
    objects = checkout.parent / "objects"
    policy = admission.policy.model_copy(
        update={
            "mode": IngestMode.IMPROVE,
            "improvement": Improvement(
                changes=(ImprovementChange.ENVIRONMENT_REBUILD,),
                evidence="hf://datasets/fixture-improve-evidence/improvement-lineage.json",
                build_context_root="s3://marin-us-east-08a/marin/images/env-cad0c4de9d894756/2026.10.08/",
            ),
        }
    )
    improved = IngestAdmission.model_validate(
        {**admission.model_dump(mode="json"), "policy": policy.model_dump(mode="json")}
    )
    publish(improved)
    # The served release's committed retained-receipt row: a receipt of the same source
    # at an older publication revision (every field that binds the revision moves
    # together, the way a re-qualification republishes under a new output pin).
    served = IngestAdmission.model_validate_json(
        admission.model_dump_json().replace(admission.retained.publication.revision, "7" * 40)
    ).retained
    payload = json.dumps({admission.source_id: served.model_dump(mode="json")}, sort_keys=True).encode()
    digest = hashlib.sha256(payload).hexdigest()
    (objects / f"{digest}.json").write_bytes(payload)
    retained_pointer = checkout / RETAINED_DIRECTORY / "retained.json"
    retained_pointer.parent.mkdir(parents=True, exist_ok=True)
    retained_pointer.write_text(
        RegistryReference(
            repo="fixture/registry", revision="a" * 40, path=f"{digest}.json", sha256=digest
        ).model_dump_json()
    )
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    subprocess.run(["git", "commit", "-qm", "Record the served retained receipt"], cwd=checkout, check=True)
    # The fold's canonical-layer read stays inside the landing checkout: the census
    # family row at the served publication pin is one of the pins the record archives.
    monkeypatch.setattr(
        record_family_supersession,
        "canonical_layer",
        lambda: (
            None,
            {
                "census receipts": {
                    admission.source_id: DeclaredPin(
                        source_id=admission.source_id,
                        dataset_id=served.publication.repo,
                        dataset_revision=served.publication.revision,
                        converter_version=served.actor.input.converter_version,
                    )
                }
            },
            {},
            {},
        ),
    )

    record_path = fold_family_supersession(
        checkout, admission.source_id, RegistryReference.model_validate_json(pointer_path.read_text())
    )

    assert record_path is not None, "the improve landing folds the served release's supersession record"
    record = json.loads(record_path.read_bytes())
    archived = {(pin["family"], pin["dataset_id"], pin["dataset_revision"]) for pin in record["archived_pins"]}
    assert ("retained release receipts", served.publication.repo, served.publication.revision) in archived
    assert ("census receipts", served.publication.repo, served.publication.revision) in archived
    assert (record["old_output_repository"], record["old_output_revision"]) == (
        served.publication.repo,
        served.publication.revision,
    )
    assert record["repair_output_revision"] == improved.retained.publication.revision
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    subprocess.run(["git", "commit", "-qm", "Fold the supersession record"], cwd=checkout, check=True)
    # The audit resolves the served release's retained-receipt row through the folded
    # record: exactly the finding the curriculum-easy improve landing failed on.
    canonical = layer(
        source_ids=frozenset({improved.source_id}),
        selected={
            improved.source_id: ReleasePin(improved.retained.publication.repo, improved.retained.publication.revision)
        },
        repair_admissions=declaration_audit.committed_repair_admissions(checkout),
        family_supersessions=committed_supersessions(checkout),
    )
    findings, notes = audit_families(
        {},
        layer=canonical,
        releases={improved.source_id: ReleasePin(served.publication.repo, served.publication.revision)},
    )
    assert findings == []
    assert any("family-supersession" in note for note in notes)


def test_an_ingest_admission_with_a_foreign_input_cannot_establish_supersession(repair_commit):
    checkout, admission, publish, _ = repair_commit
    policy = admission.policy.model_copy(update={"mode": IngestMode.INGEST})
    changed = IngestAdmission.model_validate(
        {
            **admission.model_dump(mode="json"),
            "policy": (
                policy.model_copy(
                    update={"upstream": admission.policy.upstream.model_copy(update={"revision": "9" * 40})}
                ).model_dump(mode="json")
            ),
        }
    )
    publish(changed)
    with pytest.raises(ValueError, match="predecessor differs"):
        audit_repair(checkout, changed)


@pytest.fixture
def common_input_record(repair_commit):
    checkout, admission, _, pointer = repair_commit
    objects = checkout.parent / "objects"
    publication = admission.retained.publication
    # A second fully validated publication of the same input, with its own output pin.
    raw = admission.retained.model_dump_json().replace(publication.revision, "8" * 40)
    old = RetainedReleaseReceipt.model_validate_json(raw)
    payload = json.dumps({admission.source_id: old.model_dump(mode="json")}).encode()
    digest = hashlib.sha256(payload).hexdigest()
    (objects / (digest + ".json")).write_bytes(payload)
    old_ref = RegistryReference(repo="fixture/registry", revision="b" * 40, path=digest + ".json", sha256=digest)
    families = (
        "retained release receipts",
        "census receipts",
        "within-source dedup",
        "lexical receipts",
        "grading census receipts",
    )
    record = FamilySupersession(
        source_id=admission.source_id,
        ruling_message_id="1" * 32,
        repair_admission=RegistryReference.model_validate_json(pointer.read_bytes()),
        retained_receipt=old_ref,
        predecessor_repository=admission.policy.upstream.repository,
        predecessor_revision=admission.policy.upstream.revision,
        old_output_repository=old.publication.repo,
        old_output_revision=old.publication.revision,
        repair_output_repository=publication.repo,
        repair_output_revision=publication.revision,
        archived_pins=tuple(
            SupersededPin(
                family=family,
                dataset_id=old.publication.repo,
                dataset_revision=old.publication.revision,
                converter_version=None if family == "retained release receipts" else "archived-importer",
            )
            for family in families
        ),
    )
    return checkout, admission, old, record, objects


def test_repin_repair_supersedes_a_release_from_the_original_cohort(repair_commit):
    """A taskspec requalification is a REPIN: the superseded release's plan points
    at the original cohort by design, and the validation must not tie the old
    release's plan provenance to the repinned upstream (the junit-v6 repin
    measured the 20261112 cohort against the 20261124g taskspec pin and died on
    exactly this comparison).
    """
    checkout, admission, _, pointer = repair_commit
    objects = checkout.parent / "objects"
    publication = admission.retained.publication
    raw = admission.retained.model_dump_json().replace(publication.revision, "8" * 40)
    raw = raw.replace(publication.plan.source_dataset_id, "open-athena/task-trove-origin-cohort-20261112")
    raw = raw.replace(publication.plan.source_revision, "5" * 40)
    old = RetainedReleaseReceipt.model_validate_json(raw)
    payload = json.dumps({admission.source_id: old.model_dump(mode="json")}).encode()
    digest = hashlib.sha256(payload).hexdigest()
    (objects / (digest + ".json")).write_bytes(payload)
    old_ref = RegistryReference(repo="fixture/registry", revision="b" * 40, path=digest + ".json", sha256=digest)
    record = FamilySupersession(
        source_id=admission.source_id,
        ruling_message_id="1" * 32,
        repair_admission=RegistryReference.model_validate_json(pointer.read_bytes()),
        retained_receipt=old_ref,
        predecessor_repository=admission.policy.upstream.repository,
        predecessor_revision=admission.policy.upstream.revision,
        old_output_repository=old.publication.repo,
        old_output_revision=old.publication.revision,
        repair_output_repository=publication.repo,
        repair_output_revision=publication.revision,
        archived_pins=(
            SupersededPin(
                family="retained release receipts",
                dataset_id=old.publication.repo,
                dataset_revision=old.publication.revision,
                converter_version=None,
            ),
        ),
    )
    validate_supersession(record)


def test_common_input_archives_only_committed_exact_family_pins(common_input_record):
    checkout, admission, old, record, objects = common_input_record
    old_bytes = (objects / record.retained_receipt.path).read_bytes()
    path = append_supersession(checkout, record)
    assert committed_supersessions(checkout) == ()
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    subprocess.run(["git", "commit", "-qm", "Record exact family supersession"], cwd=checkout, check=True)
    canonical = layer(
        source_ids=frozenset({admission.source_id}),
        selected={admission.source_id: ReleasePin(record.repair_output_repository, record.repair_output_revision)},
        repair_admissions=declaration_audit.committed_repair_admissions(checkout),
        family_supersessions=committed_supersessions(checkout),
    )
    families = {
        pin.family: {
            admission.source_id: DeclaredPin(
                admission.source_id, pin.dataset_id, pin.dataset_revision, pin.converter_version
            )
        }
        for pin in record.archived_pins
        if pin.family != "retained release receipts"
    }
    releases = {admission.source_id: ReleasePin(old.publication.repo, old.publication.revision)}
    findings, notes = audit_families(families, layer=canonical, releases=releases)
    assert findings == [] and len(notes) == 5
    assert all(record.digest in note for note in notes)
    assert (objects / record.retained_receipt.path).read_bytes() == old_bytes
    assert append_supersession(checkout, record) == path
    assert path.read_bytes() == record.encoded()
    changed = {
        "grading census receipts": {
            admission.source_id: DeclaredPin(admission.source_id, old.publication.repo, "9" * 40, "archived-importer")
        }
    }
    assert len(audit_families(changed, layer=canonical)[0]) == 1
    foreign = replace(canonical, selected={admission.source_id: ReleasePin(record.repair_output_repository, "9" * 40)})
    assert len(audit_families(families, layer=foreign, releases=releases)[0]) == 5
    path.write_bytes(record.encoded() + b" ")
    # Edited bytes cannot alter the committed decision; a committed rewrite is rejected.
    assert committed_supersessions(checkout) == (record,)
    subprocess.run(["git", "add", "."], cwd=checkout, check=True)
    subprocess.run(["git", "commit", "-qm", "Attempt changed record bytes"], cwd=checkout, check=True)
    with pytest.raises(ValueError, match="immutable content address"):
        committed_supersessions(checkout)


@pytest.mark.parametrize("change", ["source", "input", "output"])
def test_common_input_rejects_foreign_full_receipt_lineage(common_input_record, change):
    _, admission, old, record, objects = common_input_record
    raw = old.model_dump_json()
    if change == "source":
        changed = admission.model_copy(
            update={"policy": admission.policy.model_copy(update={"source_id": "test:foreign"})}
        )
        payload = json.dumps({admission.source_id: changed.model_dump(mode="json")}).encode()
    elif change == "input":
        raw = raw.replace(admission.policy.upstream.revision, "9" * 40)
    else:
        raw = raw.replace(old.publication.revision, "9" * 40)
    if change != "source":
        changed = RetainedReleaseReceipt.model_validate_json(raw)
        payload = json.dumps({admission.source_id: changed.model_dump(mode="json")}).encode()
    digest = hashlib.sha256(payload).hexdigest()
    (objects / (digest + ".json")).write_bytes(payload)
    changed_ref = RegistryReference(repo="fixture/registry", revision="b" * 40, path=digest + ".json", sha256=digest)
    with pytest.raises(ValueError, match="full source, input or output"):
        validate_supersession(
            record.model_copy(update={"repair_admission" if change == "source" else "retained_receipt": changed_ref})
        )
