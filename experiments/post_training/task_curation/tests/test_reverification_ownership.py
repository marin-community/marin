# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unbound requests remain reserved until the ledger owner's exact checks pass."""

import asyncio
import hashlib
import io
import json
import tarfile
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import zstandard
from daytona import DaytonaNotFoundError

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.reverification_ownership import (
    ControlOwnershipReconciliation,
    OwnershipRuling,
    ReconciliationProducer,
    UnboundControlAttempt,
    archived_requests,
    reconcile_unbound_requests,
    validate_v4_reconciliation,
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


def failed_attempt():
    ref = ArtifactRef(uri="memory://sealed", sha256="a" * 64)
    return UnboundControlAttempt(
        execution_job="atlas-drift-reverify-20261128-controls-v4",
        attempt_uid="attempt",
        controls=ref,
        iris_terminal_evidence=ref,
        lifecycle_archive=ref,
        lifecycle_sha256={"control-ownership/owned.jsonl": "b" * 64},
        unbound_requests=("shellbox-owned",),
        finished_at=datetime(2026, 11, 29, 5, 48, tzinfo=UTC),
    )


def test_exact_absence_after_grace_resolves_only_the_owned_requests():
    attempt = failed_attempt()
    foreign = SimpleNamespace(id="foreign", name="other", organization_id="rl", labels={"campaign": "other"})
    client = Provider((foreign,))
    report = asyncio.run(
        reconcile_unbound_requests(client, attempt, PRODUCER, RULING, now=attempt.finished_at + timedelta(hours=2))
    )
    assert report.resolved and report.requests[0].resolution == "NOT-CREATED"
    assert report.requests[0].matching_ids == () and client.reads == ["shellbox-owned"]
    assert report.inventory[0].id == "foreign"
    assert ControlOwnershipReconciliation.model_validate_json(report.model_dump_json()) == report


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


def test_archive_binding_preserves_unbound_requests_and_rejects_changed_bytes(tmp_path):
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
        {"admission_blocked": "unbound", "driver": {"execution_job": "atlas-drift-reverify-20261128-controls-v4"}},
    )
    attempt = failed_attempt()
    terminal = seal(
        str(tmp_path / "terminal.json"),
        {
            "execution_job": attempt.execution_job,
            "producer": PRODUCER.model_dump(mode="json"),
            "attempt_uid": attempt.attempt_uid,
            "finished_at": attempt.finished_at.isoformat(),
            "lifecycle_archive": reference.model_dump(mode="json"),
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
        reconcile_unbound_requests(Provider(), attempt, PRODUCER, RULING, now=attempt.finished_at + timedelta(hours=2))
    )
    settlement = seal(str(tmp_path / "settlement.json"), report.model_dump(mode="json"))
    validate_v4_reconciliation(controls, settlement)
    foreign = seal(
        str(tmp_path / "foreign-controls.json"),
        {"admission_blocked": "other attempt", "driver": {"execution_job": "atlas-drift-reverify-20261128-controls-v4"}},
    )
    with pytest.raises(ValueError, match="another attempt"):
        validate_v4_reconciliation(foreign, settlement)
    archive.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="differs from its digest"):
        archived_requests(reference)
