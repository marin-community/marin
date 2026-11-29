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
            if row.name == name:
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
