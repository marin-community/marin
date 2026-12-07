# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unbound requests remain reserved until the ledger owner's exact checks pass."""

import asyncio
import hashlib
import io
import json
import tarfile
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import zstandard
from daytona import DaytonaNotFoundError
from daytona_api_client_async import SandboxState
from iris.client.workload import TaskOutputArchiveState
from iris.resources.state import TaskState

from experiments.post_training.task_curation.release_stages import reverification_ownership as ownership
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification_ownership import (
    ControlOwnershipReconciliation,
    OwnershipRuling,
    ReconciliationProducer,
    UnboundControlAttempt,
    archived_requests,
    reconcile_unbound_requests,
    terminal_attempt,
    validate_ownership_reconciliation,
)

PRODUCER = ReconciliationProducer(revision="c" * 40, tree_sha="d" * 40)
RULING = OwnershipRuling(
    message_id="1" * 32,
    execution_job="atlas-drift-reverify-20261128-controls-v4",
    policy="not-created-after-one-hour-exact-name-and-label-search",
)


class Provider:
    def __init__(self, inventory=(), *, read_failure=None):
        self.inventory = inventory
        self.read_failure = read_failure
        self.reads = []

    async def list(self, **kwargs):
        for row in self.inventory:
            yield row

    async def get(self, name):
        self.reads.append(name)
        if self.read_failure:
            raise self.read_failure
        for row in self.inventory:
            if row.name == name or row.id == name:
                return row
        raise DaytonaNotFoundError("absent")

    async def delete(self, *args, **kwargs):
        raise AssertionError("Read-only reconciliation must never purge a sandbox")


def failed_attempt(execution_job="atlas-drift-reverify-20261128-controls-v4"):
    ref = ArtifactRef(uri="memory://sealed", sha256="a" * 64)
    return UnboundControlAttempt(
        execution_job=execution_job,
        attempt_uid="attempt",
        controls=ref,
        iris_terminal_evidence=ref,
        lifecycle_archive=ref,
        lifecycle_sha256={"control-ownership/owned.jsonl": "b" * 64},
        unbound_requests=("shellbox-owned",),
        finished_at=datetime(2026, 11, 29, 5, 48, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    "job", ["atlas-drift-reverify-20261128-controls-v4", "atlas-drift-reverify-20261128-controls-v5"]
)
def test_exact_absence_after_grace_resolves_only_the_owned_requests(job):
    attempt = failed_attempt(job)
    ruling = RULING.model_copy(update={"execution_job": job})
    foreign = SimpleNamespace(id="foreign", name="other", organization_id="rl", labels={"campaign": "other"})
    client = Provider((foreign,))
    report = asyncio.run(
        reconcile_unbound_requests(client, attempt, PRODUCER, ruling, now=attempt.finished_at + timedelta(hours=2))
    )
    assert report.resolved and report.requests[0].resolution == "NOT-CREATED"
    assert report.requests[0].matching_ids == () and client.reads == ["shellbox-owned"]
    assert report.inventory[0].id == "foreign"
    assert ControlOwnershipReconciliation.model_validate_json(report.model_dump_json()) == report


def test_v4_ruling_cannot_release_a_v5_request():
    attempt = failed_attempt("atlas-drift-reverify-20261128-controls-v5")
    client = Provider()
    with pytest.raises(ValueError, match="another execution"):
        asyncio.run(
            reconcile_unbound_requests(client, attempt, PRODUCER, RULING, now=attempt.finished_at + timedelta(hours=2))
        )
    assert client.reads == []


@pytest.mark.parametrize("match", ["name", "label", "failure", "early"])
def test_matching_identity_lookup_failure_or_insufficient_age_never_releases(match):
    attempt = failed_attempt()
    row = SimpleNamespace(
        id="owned",
        organization_id="rl",
        name="shellbox-owned" if match == "name" else "other",
        labels={"request": "shellbox-owned"} if match == "label" else {},
    )
    client = Provider((row,), read_failure=ValueError("authorization unavailable") if match == "failure" else None)
    now = attempt.finished_at + timedelta(minutes=59 if match == "early" else 61)
    if match == "early":
        with pytest.raises(ValueError, match="more than one hour"):
            asyncio.run(reconcile_unbound_requests(client, attempt, PRODUCER, RULING, now=now))
        assert client.reads == []
    else:
        report = asyncio.run(reconcile_unbound_requests(client, attempt, PRODUCER, RULING, now=now))
        assert not report.resolved and report.requests[0].resolution == "UNRESOLVED"
        if match in {"name", "label"}:
            assert report.requests[0].matching_ids == ("owned",)
        else:
            assert report.requests[0].lookup_error is not None
        forged = report.model_dump(mode="json")
        forged["requests"][0]["resolution"] = "NOT-CREATED"
        with pytest.raises(ValueError):
            ControlOwnershipReconciliation.model_validate(forged)


@pytest.mark.parametrize(
    "job,kind",
    [
        ("atlas-drift-reverify-20261128-controls-v4", "atlas-controls-v4-unbound-reconciliation-v1"),
        ("atlas-drift-reverify-20261128-controls-v4", "atlas-controls-unbound-reconciliation-v2"),
        ("atlas-drift-reverify-20261128-controls-v5", "atlas-controls-unbound-reconciliation-v2"),
    ],
)
def test_archive_binding_preserves_unbound_requests_and_rejects_changed_bytes(tmp_path, job, kind):
    events = [
        {
            "kind": "daytona_sandbox_lifecycle",
            "schema_version": 1,
            "event": event,
            "requested_name": "shellbox-owned",
            "sandbox_id": None,
        }
        for event in ("create_requested", "absent")
    ]
    contents = "".join(json.dumps(event) + "\n" for event in events).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as bundle:
        member = tarfile.TarInfo("control-ownership/owned.jsonl")
        member.size = len(contents)
        bundle.addfile(member, io.BytesIO(contents))
    raw = zstandard.ZstdCompressor().compress(buffer.getvalue())
    archive = tmp_path / "outputs.tar.zst"
    archive.write_bytes(raw)
    reference = ArtifactRef(uri=str(archive), sha256=hashlib.sha256(raw).hexdigest())
    hashes, requests = archived_requests(reference)
    assert requests == ("shellbox-owned",)
    assert hashes == {"control-ownership/owned.jsonl": hashlib.sha256(contents).hexdigest()}
    controls = seal(
        str(tmp_path / "controls.json"),
        {"admission_blocked": "unbound", "driver": {"execution_job": job}},
    )
    attempt = failed_attempt(job)
    terminal = seal(
        str(tmp_path / "terminal.json"),
        {
            "execution_job": attempt.execution_job,
            "producer": PRODUCER.model_dump(mode="json"),
            "attempt_uid": attempt.attempt_uid,
            "finished_at": attempt.finished_at.isoformat(),
            "lifecycle_archive": reference.model_dump(mode="json"),
            **(
                {"original_iris_archive": reference.model_dump(mode="json")}
                if kind == "atlas-controls-unbound-reconciliation-v2"
                else {}
            ),
        },
    )
    attempt = attempt.model_copy(
        update={
            "controls": controls,
            "iris_terminal_evidence": terminal,
            "lifecycle_archive": reference,
            "lifecycle_sha256": hashes,
        }
    )
    report = asyncio.run(
        reconcile_unbound_requests(
            Provider(),
            attempt,
            PRODUCER,
            RULING.model_copy(update={"execution_job": job}),
            now=attempt.finished_at + timedelta(hours=2),
        )
    )
    report = report.model_copy(update={"kind": kind})
    settlement = seal(str(tmp_path / "settlement.json"), report.model_dump(mode="json"))
    validate_ownership_reconciliation(controls, settlement)
    foreign = seal(
        str(tmp_path / "foreign-controls.json"),
        {"admission_blocked": "other attempt", "driver": {"execution_job": job}},
    )
    with pytest.raises(ValueError, match="another attempt"):
        validate_ownership_reconciliation(foreign, settlement)
    archive.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="differs from its digest"):
        archived_requests(reference)


def test_terminal_receipt_keeps_usable_lifecycle_evidence_after_iris_archive_expires(tmp_path, monkeypatch):
    events = [
        {
            "kind": "daytona_sandbox_lifecycle",
            "schema_version": 1,
            "event": event,
            "requested_name": "shellbox-owned",
            "sandbox_id": None,
        }
        for event in ("create_requested", "absent")
    ]
    contents = "".join(json.dumps(event) + "\n" for event in events).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as bundle:
        member = tarfile.TarInfo("control-ownership/owned.jsonl")
        member.size = len(contents)
        bundle.addfile(member, io.BytesIO(contents))
    original = tmp_path / "temporary-iris-output.tar.zst"
    original.write_bytes(zstandard.ZstdCompressor().compress(buffer.getvalue()))
    reference = ArtifactRef(uri=str(original), sha256=hashlib.sha256(original.read_bytes()).hexdigest())
    ruling = RULING.model_copy(update={"execution_job": "atlas-drift-reverify-20261128-controls-v5"})
    controls = seal(
        str(tmp_path / "controls.json"),
        {
            "admission_blocked": "unresolved request",
            "driver": {"execution_job": ruling.execution_job, "daytona": {"account": "rl"}},
        },
    )
    finished_at = datetime.now(UTC) - timedelta(hours=2)
    attempt = SimpleNamespace(
        state=TaskState.FAILED,
        finished_at=SimpleNamespace(epoch_seconds=lambda: finished_at.timestamp()),
        output_archive=SimpleNamespace(
            state=TaskOutputArchiveState.UPLOADED, uri=reference.uri, sha256=reference.sha256
        ),
        attempt_uid="failed-attempt",
    )
    client = SimpleNamespace(
        task=lambda name: SimpleNamespace(describe=lambda: SimpleNamespace(status=SimpleNamespace(attempts=[attempt])))
    )
    monkeypatch.setattr(
        ownership, "connect_controller", lambda **kwargs: nullcontext(SimpleNamespace(url="fixture", credentials=None))
    )
    monkeypatch.setattr(ownership.IrisClient, "remote", lambda *args, **kwargs: nullcontext(client))
    recorded = terminal_attempt(controls, str(tmp_path / "durable"), PRODUCER, ruling)
    original.unlink()
    assert recorded.execution_job == ruling.execution_job
    assert archived_requests(recorded.lifecycle_archive)[1] == ("shellbox-owned",)
    terminal = json.loads(Path(recorded.iris_terminal_evidence.uri).read_text())
    assert terminal["original_iris_archive"] == reference.model_dump(mode="json")


def eval_ruling(known=None):
    return OwnershipRuling(
        message_id="2" * 32,
        execution_job="atlas-drift-reverify-20261128-controls-v7",
        account="eval",
        known_created=known or {},
        policy="reconcile-stopped-eval-controls",
    )


def test_eval_discovery_binds_late_creation_without_settling_or_deleting():
    attempt = failed_attempt("atlas-drift-reverify-20261128-controls-v7").model_copy(
        update={"account": ownership.ControlAccount.EVAL}
    )
    ruling = eval_ruling({"shellbox-owned": "late-owned"})
    row = SimpleNamespace(
        id="late-owned",
        name="shellbox-owned",
        organization_id="eval-org",
        labels={"code-toolbox-language": "python"},
        state=SandboxState.BUILDING_SNAPSHOT,
        created_at=None,
        updated_at=None,
        last_activity_at=None,
        snapshot=None,
        build_info=None,
    )
    client = Provider((row,))
    report = asyncio.run(ownership.discover_owned_creations(client, attempt, PRODUCER, ruling))
    assert not report.resolved and report.provider_mutations == 0
    assert report.owned[0].sandbox.id == "late-owned"
    assert report.owned[0].observed_state == "building_snapshot"
    assert client.reads == ["shellbox-owned"]
    assert ownership.ControlCreationDiscovery.model_validate_json(report.model_dump_json()) == report
    # Even a later absent name cannot relabel the known creation as NOT-CREATED.
    absent = Provider()
    with pytest.raises(ValueError, match=r"Known created.*exact-ID"):
        asyncio.run(
            reconcile_unbound_requests(absent, attempt, PRODUCER, ruling, now=attempt.finished_at + timedelta(hours=2))
        )
    assert absent.reads == []


@pytest.mark.parametrize("mismatch", ["account", "name", "id"])
def test_eval_discovery_refuses_foreign_execution_or_identity(mismatch):
    attempt = failed_attempt("atlas-drift-reverify-20261128-controls-v7").model_copy(
        update={"account": ownership.ControlAccount.EVAL}
    )
    ruling = eval_ruling({"shellbox-owned": "late-owned"})
    row = SimpleNamespace(
        id="foreign" if mismatch == "id" else "late-owned",
        name="foreign" if mismatch == "name" else "shellbox-owned",
        organization_id="eval-org",
        labels={},
        state=SandboxState.BUILDING_SNAPSHOT,
        created_at=None,
        updated_at=None,
        last_activity_at=None,
        snapshot=None,
        build_info=None,
    )
    if mismatch == "account":
        attempt = attempt.model_copy(update={"account": ownership.ControlAccount.RL})
    with pytest.raises(ValueError):
        asyncio.run(ownership.discover_owned_creations(Provider((row,)), attempt, PRODUCER, ruling))


def test_eval_absent_request_requires_explicit_account_scope_and_full_grace():
    attempt = failed_attempt("atlas-drift-reverify-20261128-controls-v8").model_copy(
        update={"account": ownership.ControlAccount.EVAL}
    )
    ruling = eval_ruling().model_copy(update={"execution_job": attempt.execution_job})
    client = Provider()
    with pytest.raises(ValueError, match="more than one hour"):
        asyncio.run(
            reconcile_unbound_requests(
                client, attempt, PRODUCER, ruling, now=attempt.finished_at + timedelta(minutes=59)
            )
        )
    report = asyncio.run(
        reconcile_unbound_requests(client, attempt, PRODUCER, ruling, now=attempt.finished_at + timedelta(minutes=61))
    )
    assert report.resolved and report.kind == "atlas-controls-unbound-reconciliation-v3"
    assert report.attempt.account is ownership.ControlAccount.EVAL
    with pytest.raises(ValueError):
        OwnershipRuling(
            message_id="2" * 32,
            execution_job=attempt.execution_job,
            account="rl",
            policy="reconcile-stopped-eval-controls",
        )
    with pytest.raises(ValueError, match="explicitly declare"):
        OwnershipRuling(
            message_id="2" * 32,
            execution_job=attempt.execution_job,
            account="eval",
            policy="reconcile-stopped-eval-controls",
        )


@pytest.fixture
def sealed_owned_discovery(tmp_path):
    contents = (
        json.dumps(
            {
                "kind": "daytona_sandbox_lifecycle",
                "schema_version": 1,
                "event": "create_requested",
                "requested_name": "shellbox-owned",
                "sandbox_id": None,
            }
        )
        + "\n"
    ).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as bundle:
        member = tarfile.TarInfo("control-ownership/owned.jsonl")
        member.size = len(contents)
        bundle.addfile(member, io.BytesIO(contents))
    raw = zstandard.ZstdCompressor().compress(buffer.getvalue())
    path = tmp_path / "lifecycle.tar.zst"
    path.write_bytes(raw)
    archive = ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())
    hashes, requests = archived_requests(archive)
    ruling = eval_ruling({"shellbox-owned": "late-owned"})
    controls = seal(
        str(tmp_path / "controls.json"),
        {
            "admission_blocked": "unbound",
            "driver": {"execution_job": ruling.execution_job, "daytona": {"account": "eval"}},
        },
    )
    attempt = failed_attempt(ruling.execution_job).model_copy(
        update={
            "account": ownership.ControlAccount.EVAL,
            "controls": controls,
            "lifecycle_archive": archive,
            "lifecycle_sha256": hashes,
            "unbound_requests": requests,
        }
    )
    terminal = seal(
        str(tmp_path / "terminal.json"),
        {
            "account": "eval",
            "execution_job": ruling.execution_job,
            "attempt_uid": attempt.attempt_uid,
            "producer": PRODUCER.model_dump(mode="json"),
            "finished_at": attempt.finished_at.isoformat(),
            "lifecycle_archive": archive.model_dump(mode="json"),
            "original_iris_archive": archive.model_dump(mode="json"),
        },
    )
    attempt = attempt.model_copy(update={"iris_terminal_evidence": terminal})
    creation = ownership.OwnedCreation(
        requested_name="shellbox-owned",
        sandbox=ownership.SandboxIdentity(id="late-owned", name="shellbox-owned", organization_id="eval-org", labels={}),
        observed_state="building_snapshot",
    )
    report = ownership.ControlCreationDiscovery(
        ruling=ruling,
        attempt=attempt,
        producer=PRODUCER,
        checked_at=attempt.finished_at + timedelta(minutes=1),
        owned=(creation,),
        unmatched=(),
    )
    ref = seal(str(tmp_path / "discovery.json"), report.model_dump(mode="json"))
    return controls, ref, report, path, raw


def test_owned_discovery_keeps_actual_request_archive_and_rejects_foreign_controls(tmp_path, sealed_owned_discovery):
    controls, ref, report, path, raw = sealed_owned_discovery
    assert ownership.validate_creation_discovery(controls, ref) == report
    with pytest.raises(ValueError):
        validate_ownership_reconciliation(controls, ref)
    foreign = seal(
        str(tmp_path / "foreign.json"),
        {
            "admission_blocked": "other",
            "driver": {"execution_job": report.ruling.execution_job, "daytona": {"account": "eval"}},
        },
    )
    with pytest.raises(ValueError, match="differs from its stopped EVAL"):
        ownership.validate_creation_discovery(foreign, ref)
    path.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="differs from its digest"):
        ownership.validate_creation_discovery(controls, ref)


@pytest.mark.parametrize("identity", ["name", "renamed-id", "label", "lookup-error"])
def test_owned_absence_retains_present_or_unreadable_creations(tmp_path, sealed_owned_discovery, identity):
    controls, discovery, _, _, _ = sealed_owned_discovery
    row = SimpleNamespace(
        id="late-owned" if identity != "label" else "replacement",
        name="shellbox-owned" if identity == "name" else "other",
        organization_id="eval-org",
        labels={"request": "shellbox-owned"} if identity == "label" else {},
    )
    client = Provider(
        (row,), read_failure=ValueError("authorization unavailable") if identity == "lookup-error" else None
    )
    report = asyncio.run(ownership.reconcile_owned_absence(client, controls, discovery, PRODUCER))
    ref = seal(str(tmp_path / "absence.json"), report.model_dump(mode="json"))
    assert not report.resolved and report.provider_mutations == 0
    assert report.requests[0].resolution == "UNRESOLVED"
    with pytest.raises(ValueError, match="owned sandbox remains unresolved"):
        validate_ownership_reconciliation(controls, ref)


def test_owned_absence_releases_exact_creation_with_discovery_lineage(tmp_path, sealed_owned_discovery):
    controls, discovery, original, archive, raw = sealed_owned_discovery
    foreign = SimpleNamespace(id="foreign", name="other", organization_id="eval-org", labels={})
    client = Provider((foreign,))
    report = asyncio.run(ownership.reconcile_owned_absence(client, controls, discovery, PRODUCER))
    assert report.resolved and report.provider_mutations == 0
    assert report.requests[0].resolution == "CREATED-THEN-ABSENT"
    assert client.reads == ["late-owned", "shellbox-owned"]
    ref = seal(str(tmp_path / "absence.json"), report.model_dump(mode="json"))
    validate_ownership_reconciliation(controls, ref)
    assert ownership.validate_creation_discovery(controls, discovery) == original
    foreign_controls = seal(
        str(tmp_path / "foreign-controls.json"),
        {
            "admission_blocked": "other",
            "driver": {"execution_job": original.attempt.execution_job, "daytona": {"account": "eval"}},
        },
    )
    with pytest.raises(ValueError, match="differs from its stopped EVAL"):
        validate_ownership_reconciliation(foreign_controls, ref)
    archive.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="differs from its digest"):
        validate_ownership_reconciliation(controls, ref)


def test_owned_absence_rejects_inventory_from_another_account(sealed_owned_discovery):
    controls, discovery, _, _, _ = sealed_owned_discovery
    foreign = SimpleNamespace(id="foreign", name="other", organization_id="rl-org", labels={})
    with pytest.raises(ValueError, match="another organization"):
        asyncio.run(ownership.reconcile_owned_absence(Provider((foreign,)), controls, discovery, PRODUCER))
