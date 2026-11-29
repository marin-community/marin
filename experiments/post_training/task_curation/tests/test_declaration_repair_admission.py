# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A committed repair can supersede exactly its measured predecessor release."""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.post_training.task_curation import declaration_audit, registry
from experiments.post_training.task_curation.declaration_audit import DeclaredPin, ReleasePin, audit_families
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.registry import RegistryReference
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


@pytest.mark.parametrize("change", ["mode", "input"])
def test_ingest_or_inconsistent_repair_cannot_establish_supersession(repair_commit, change):
    checkout, admission, publish, _ = repair_commit
    if change == "mode":
        policy = admission.policy.model_copy(update={"mode": IngestMode.INGEST})
        # Validate the enum at the same boundary used by the real registry reader.
        changed = IngestAdmission.model_validate(
            {**admission.model_dump(mode="json"), "policy": policy.model_dump(mode="json")}
        )
        publish(changed)
        findings, notes = audit_repair(checkout, changed)
        assert len(findings) == 1
        assert notes == []
    else:
        changed = admission.model_copy(
            update={
                "policy": admission.policy.model_copy(
                    update={"upstream": admission.policy.upstream.model_copy(update={"revision": "9" * 40})}
                )
            }
        )
        publish(changed)
        with pytest.raises(ValueError, match="predecessor differs"):
            audit_repair(checkout, changed)
