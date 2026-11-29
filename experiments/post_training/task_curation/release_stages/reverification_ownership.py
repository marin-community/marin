# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only reconciliation of the ledger owner's exact ruled RL attempts."""

import argparse
import asyncio
import hashlib
import json
import tarfile
import tempfile
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Literal, get_args
from uuid import uuid4

import zstandard
from daytona import AsyncDaytona, DaytonaNotFoundError
from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.client.workload import TaskOutputArchiveState
from iris.cluster.types import JobName
from iris.resources.state import TERMINAL_TASK_STATES
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.ownership import lifecycle_ownership
from shellbox.backends.daytona.provider import read_provider_call
from shellbox.backends.daytona.usage import inventory_sandboxes

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import ControlAccount
from experiments.post_training.task_curation.release_stages.reverification_jobs import (
    REPO_ROOT,
    require_clean_landed_checkout,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import git_value

RuledExecution = Literal["atlas-drift-reverify-20261128-controls-v4", "atlas-drift-reverify-20261128-controls-v5"]
GRACE = timedelta(hours=1)


class OwnershipRuling(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    execution_job: str = Field(pattern=r"^atlas-drift-reverify-[0-9]{8}-controls-v[0-9]+$")
    account: ControlAccount = ControlAccount.RL
    known_created: dict[str, str] = Field(default_factory=dict)
    policy: Literal["not-created-after-one-hour-exact-name-and-label-search", "reconcile-stopped-eval-controls"]

    @model_validator(mode="after")
    def scoped_account_authority(self):
        if self.account is ControlAccount.RL and (
            self.execution_job not in get_args(RuledExecution)
            or self.policy != "not-created-after-one-hour-exact-name-and-label-search"
            or self.known_created
        ):
            raise ValueError("RL ownership authority covers only the exact ruled v4/v5 attempts")
        if self.account is ControlAccount.EVAL and "known_created" not in self.model_fields_set:
            raise ValueError("An EVAL ruling must explicitly declare known created identities, even when empty")
        return self


class ReconciliationProducer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")


class UnboundControlAttempt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_job: str = Field(pattern=r"^atlas-drift-reverify-[0-9]{8}-controls-v[0-9]+$")
    account: ControlAccount = ControlAccount.RL
    attempt_uid: str
    controls: ArtifactRef
    iris_terminal_evidence: ArtifactRef
    lifecycle_archive: ArtifactRef
    lifecycle_sha256: dict[str, str]
    unbound_requests: tuple[str, ...] = Field(min_length=1)
    finished_at: AwareDatetime

    @model_validator(mode="after")
    def unique_requests(self):
        if len(set(self.unbound_requests)) != len(self.unbound_requests) or not self.lifecycle_sha256:
            raise ValueError("Reconciliation needs distinct owned requests and their lifecycle hashes")
        return self


class SandboxIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    organization_id: str
    name: str
    labels: dict[str, str]


class OwnedCreation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_name: str
    ownership: Literal["OWNED"] = "OWNED"
    provenance: Literal["asynchronous-create-discovered-after-producer-terminal"] = (
        "asynchronous-create-discovered-after-producer-terminal"
    )
    sandbox: SandboxIdentity
    observed_state: str
    created_at: AwareDatetime | None = None
    updated_at: AwareDatetime | None = None
    last_activity_at: AwareDatetime | None = None
    snapshot: str | None = None
    build_snapshot_ref: str | None = None
    build_created_at: AwareDatetime | None = None
    build_updated_at: AwareDatetime | None = None
    build_dockerfile_sha256: str | None = None

    @model_validator(mode="after")
    def exact_name_binding(self):
        if self.requested_name != self.sandbox.name or not self.sandbox.id or not self.sandbox.organization_id:
            raise ValueError("Asynchronous ownership discovery requires the exact requested sandbox name")
        return self


class ControlCreationDiscovery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-controls-owned-create-discovery-v1"] = "atlas-controls-owned-create-discovery-v1"
    ruling: OwnershipRuling
    attempt: UnboundControlAttempt
    producer: ReconciliationProducer
    checked_at: AwareDatetime
    owned: tuple[OwnedCreation, ...]
    unmatched: tuple[str, ...]
    provider_mutations: Literal[0] = 0
    resolved: Literal[False] = False

    @model_validator(mode="after")
    def conserved_requests(self):
        if (
            self.ruling.account is not ControlAccount.EVAL
            or self.attempt.account is not self.ruling.account
            or self.ruling.execution_job != self.attempt.execution_job
            or self.checked_at < self.attempt.finished_at
        ):
            raise ValueError("Discovery must bind the exact stopped EVAL execution")
        names = [row.requested_name for row in self.owned] + list(self.unmatched)
        ids = [row.sandbox.id for row in self.owned]
        if (
            len(set(names)) != len(names)
            or set(names) != set(self.attempt.unbound_requests)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Discovery must preserve every requested name and distinct owned sandbox")
        bound = {row.requested_name: row.sandbox.id for row in self.owned}
        if any(bound.get(name) != identifier for name, identifier in self.ruling.known_created.items()):
            raise ValueError("Discovery differs from the ledger owner's known exact created identities")
        return self


async def discover_owned_creations(
    client: AsyncDaytona,
    attempt: UnboundControlAttempt,
    producer: ReconciliationProducer,
    ruling: OwnershipRuling,
) -> ControlCreationDiscovery:
    """Bind late create responses by exact name; discovery never releases or deletes resources."""
    if (
        ruling.account is not ControlAccount.EVAL
        or attempt.account is not ruling.account
        or ruling.execution_job != attempt.execution_job
    ):
        raise ValueError("Discovery must bind the exact stopped EVAL execution")
    owned, unmatched = [], []
    for name in attempt.unbound_requests:
        try:
            row = await read_provider_call("sandbox.get", partial(client.get, name))
        except DaytonaNotFoundError:
            unmatched.append(name)
            continue
        owned.append(
            OwnedCreation(
                requested_name=name,
                sandbox=SandboxIdentity(
                    id=row.id, organization_id=row.organization_id, name=row.name, labels=row.labels
                ),
                observed_state=row.state.value,
                created_at=row.created_at,
                updated_at=row.updated_at,
                last_activity_at=row.last_activity_at,
                snapshot=row.snapshot,
                build_snapshot_ref=row.build_info.snapshot_ref if row.build_info else None,
                build_created_at=row.build_info.created_at if row.build_info else None,
                build_updated_at=row.build_info.updated_at if row.build_info else None,
                build_dockerfile_sha256=(
                    hashlib.sha256(row.build_info.dockerfile_content.encode()).hexdigest()
                    if row.build_info and row.build_info.dockerfile_content is not None
                    else None
                ),
            )
        )
    return ControlCreationDiscovery(
        ruling=ruling,
        attempt=attempt,
        producer=producer,
        checked_at=datetime.now(UTC),
        owned=tuple(owned),
        unmatched=tuple(unmatched),
    )


class RequestReconciliation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_name: str
    absent_by_name: bool
    lookup_error: str | None = None
    matching_ids: tuple[str, ...]
    resolution: Literal["NOT-CREATED", "UNRESOLVED"]

    @model_validator(mode="after")
    def require_exact_absence(self):
        absent = self.absent_by_name and self.lookup_error is None and not self.matching_ids
        if (self.resolution == "NOT-CREATED") != absent:
            raise ValueError("NOT-CREATED requires exact name absence and no inventory identity match")
        return self


class OwnedAbsence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_name: str
    sandbox_id: str
    absent_by_id: bool
    absent_by_name: bool
    lookup_errors: tuple[str, ...]
    matching_ids: tuple[str, ...]
    resolution: Literal["CREATED-THEN-ABSENT", "UNRESOLVED"]

    @model_validator(mode="after")
    def require_exact_absence(self):
        absent = self.absent_by_id and self.absent_by_name and not self.lookup_errors and not self.matching_ids
        if (self.resolution == "CREATED-THEN-ABSENT") != absent:
            raise ValueError("Created ownership clears only with exact ID, name and inventory absence")
        return self


class ControlOwnedAbsence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-controls-owned-absence-v1"] = "atlas-controls-owned-absence-v1"
    discovery: ArtifactRef
    producer: ReconciliationProducer
    checked_at: AwareDatetime
    inventory: tuple[SandboxIdentity, ...]
    requests: tuple[OwnedAbsence, ...] = Field(min_length=1)
    provider_mutations: Literal[0] = 0

    @model_validator(mode="after")
    def conserved_inventory(self):
        ids = [row.id for row in self.inventory]
        names = [row.requested_name for row in self.requests]
        owned_ids = [row.sandbox_id for row in self.requests]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names) or len(set(owned_ids)) != len(owned_ids):
            raise ValueError("Owned absence requires distinct inventory and request identities")
        for row in self.requests:
            expected = tuple(
                sorted(
                    item.id
                    for item in self.inventory
                    if item.id == row.sandbox_id or request_matches(row.requested_name, item)
                )
            )
            if row.matching_ids != expected:
                raise ValueError("Owned absence differs from its full ID/name/label search")
        return self

    @property
    def resolved(self) -> bool:
        return all(row.resolution == "CREATED-THEN-ABSENT" for row in self.requests)


def require_owned_absence_lineage(report: ControlOwnedAbsence, discovery: ControlCreationDiscovery) -> None:
    """Keep every created identity reserved until the complete discovery is covered."""
    bindings = {row.requested_name: row.sandbox.id for row in discovery.owned}
    if (
        discovery.unmatched
        or bindings != discovery.ruling.known_created
        or {row.requested_name: row.sandbox_id for row in report.requests} != bindings
        or report.checked_at <= discovery.checked_at
        or report.checked_at - discovery.attempt.finished_at <= GRACE
    ):
        raise ValueError("Owned absence must cover the exact ruled discovery after the terminal grace")
    organizations = {row.sandbox.organization_id for row in discovery.owned}
    if len(organizations) != 1 or any(row.organization_id not in organizations for row in report.inventory):
        raise ValueError("Owned absence inventory belongs to another organization")


async def reconcile_owned_absence(
    client: AsyncDaytona,
    controls: ArtifactRef,
    discovery_ref: ArtifactRef,
    producer: ReconciliationProducer,
) -> ControlOwnedAbsence:
    """Observe eventual absence of known creations; never delete or claim NOT-CREATED."""
    discovery = validate_creation_discovery(controls, discovery_ref)
    if datetime.now(UTC) - discovery.attempt.finished_at <= GRACE:
        raise ValueError("Owned absence requires more than one hour after the producer stopped")
    inventory = tuple(
        SandboxIdentity(id=row.id, organization_id=row.organization_id, name=row.name, labels=row.labels)
        for row in await inventory_sandboxes(client)
    )
    decisions = []
    for owned in discovery.owned:
        identifier, name = owned.sandbox.id, owned.requested_name
        matches = {row.id for row in inventory if row.id == identifier or request_matches(name, row)}
        absent, errors = [], []
        for identity in (identifier, name):
            try:
                sandbox = await read_provider_call("sandbox.get", partial(client.get, identity))
                matches.add(sandbox.id)
                absent.append(False)
            except DaytonaNotFoundError:
                absent.append(True)
            except Exception as failure:
                absent.append(False)
                errors.append(f"{identity}: {type(failure).__name__}: {failure}")
        if matches - {row.id for row in inventory}:
            raise ValueError("Inventory changed during owned absence checks; repeat the read-only observation")
        decisions.append(
            OwnedAbsence(
                requested_name=name,
                sandbox_id=identifier,
                absent_by_id=absent[0],
                absent_by_name=absent[1],
                lookup_errors=tuple(errors),
                matching_ids=tuple(sorted(matches)),
                resolution="CREATED-THEN-ABSENT" if all(absent) and not errors and not matches else "UNRESOLVED",
            )
        )
    report = ControlOwnedAbsence(
        discovery=discovery_ref,
        producer=producer,
        checked_at=datetime.now(UTC),
        inventory=inventory,
        requests=tuple(decisions),
    )
    require_owned_absence_lineage(report, discovery)
    return report


class ControlOwnershipReconciliation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[
        "atlas-controls-v4-unbound-reconciliation-v1",
        "atlas-controls-unbound-reconciliation-v2",
        "atlas-controls-unbound-reconciliation-v3",
    ] = "atlas-controls-unbound-reconciliation-v2"
    ruling: OwnershipRuling
    attempt: UnboundControlAttempt
    producer: ReconciliationProducer
    declared_request_labels: Literal["none-declared"] = "none-declared"
    checked_at: AwareDatetime
    inventory: tuple[SandboxIdentity, ...]
    # The frozen factory did not declare request labels. Search exact request
    # names in sandbox names and label keys/values; generic SDK labels confer no ownership.
    label_search: Literal["exact-request-name-in-label-keys-or-values"] = "exact-request-name-in-label-keys-or-values"
    requests: tuple[RequestReconciliation, ...]

    @model_validator(mode="after")
    def conserved_requests(self):
        if self.ruling.execution_job != self.attempt.execution_job or self.ruling.account is not self.attempt.account:
            raise ValueError("Ownership ruling belongs to another execution")
        if self.ruling.known_created:
            raise ValueError("Known created sandboxes require exact-ID settlement; NOT-CREATED cannot apply")
        if self.kind != "atlas-controls-unbound-reconciliation-v3" and self.attempt.account is not ControlAccount.RL:
            raise ValueError("Historical RL receipt schemas cannot settle an EVAL execution")
        if self.kind == "atlas-controls-v4-unbound-reconciliation-v1" and self.attempt.execution_job != (
            "atlas-drift-reverify-20261128-controls-v4"
        ):
            raise ValueError("The sealed v4 receipt schema cannot settle another execution")
        if self.checked_at - self.attempt.finished_at <= GRACE:
            raise ValueError("Ledger ruling requires more than one hour after all creation has stopped")
        names = [row.requested_name for row in self.requests]
        if len(names) != len(set(names)) or set(names) != set(self.attempt.unbound_requests):
            raise ValueError("Reconciliation must cover every exact owned request once")
        ids = [row.id for row in self.inventory]
        organizations = {row.organization_id for row in self.inventory}
        if len(ids) != len(set(ids)) or len(organizations) > 1 or "" in organizations:
            raise ValueError("Reconciliation requires one complete inventory of the selected organization")
        for row in self.requests:
            expected = tuple(sorted(item.id for item in self.inventory if request_matches(row.requested_name, item)))
            if row.matching_ids != expected:
                raise ValueError("Request decision differs from its complete name/label search")
        return self

    @property
    def resolved(self) -> bool:
        return all(row.resolution == "NOT-CREATED" for row in self.requests)


def request_matches(name: str, sandbox: SandboxIdentity) -> bool:
    return sandbox.name == name or name in sandbox.labels or name in sandbox.labels.values()


async def reconcile_unbound_requests(
    client: AsyncDaytona,
    attempt: UnboundControlAttempt,
    producer: ReconciliationProducer,
    ruling: OwnershipRuling,
    *,
    now: datetime | None = None,
) -> ControlOwnershipReconciliation:
    """Read the complete org and exact names; retain matches for ledger-owner review."""
    checked_at = now or datetime.now(UTC)
    if ruling.execution_job != attempt.execution_job or ruling.account is not attempt.account:
        raise ValueError("Ownership ruling belongs to another execution")
    if ruling.known_created:
        raise ValueError("Known created sandboxes require exact-ID settlement; NOT-CREATED cannot apply")
    if checked_at - attempt.finished_at <= GRACE:
        raise ValueError("Ledger ruling requires more than one hour after all creation has stopped")
    inventory = tuple(
        SandboxIdentity(id=row.id, organization_id=row.organization_id, name=row.name, labels=row.labels)
        for row in await inventory_sandboxes(client)
    )
    decisions = []
    for name in attempt.unbound_requests:
        matches = {row.id for row in inventory if request_matches(name, row)}
        absent, error = False, None
        try:
            sandbox = await read_provider_call("sandbox.get", partial(client.get, name))
            matches.add(sandbox.id)
        except DaytonaNotFoundError:
            absent = True
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        # A name lookup can discover an object absent from an earlier inventory.
        # Keep the whole observation unresolved rather than assert a complete search.
        if matches - {row.id for row in inventory}:
            raise ValueError("Inventory changed during exact-name reconciliation; repeat the read-only observation")
        decisions.append(
            RequestReconciliation(
                requested_name=name,
                absent_by_name=absent,
                lookup_error=error,
                matching_ids=tuple(sorted(matches)),
                resolution="NOT-CREATED" if absent and error is None and not matches else "UNRESOLVED",
            )
        )
    return ControlOwnershipReconciliation(
        kind=(
            "atlas-controls-unbound-reconciliation-v3"
            if ruling.account is ControlAccount.EVAL
            else "atlas-controls-unbound-reconciliation-v2"
        ),
        attempt=attempt,
        producer=producer,
        ruling=ruling,
        checked_at=checked_at,
        inventory=inventory,
        requests=decisions,
    )


def lifecycle_archive_bytes(archive: ArtifactRef) -> bytes:
    """Read only bounded, digest-verified lifecycle metadata."""
    with StoragePath(archive.uri).open("rb") as incoming:
        raw = incoming.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != archive.sha256:
        raise ValueError("Iris lifecycle archive exceeds its bound or differs from its digest")
    return raw


def archived_requests(archive: ArtifactRef) -> tuple[dict[str, str], tuple[str, ...]]:
    """Verify the bounded Iris archive and derive ownership from its actual logs."""
    raw = lifecycle_archive_bytes(archive)
    hashes, paths, total = {}, [], 0
    with tempfile.TemporaryDirectory(prefix="atlas-owned-lifecycle-") as temporary:
        with (
            zstandard.ZstdDecompressor().stream_reader(raw) as stream,
            tarfile.open(fileobj=stream, mode="r|") as bundle,
        ):
            for member in bundle:
                total += member.size
                if total > 8 * 1024 * 1024:
                    raise ValueError("Iris lifecycle archive expands beyond the metadata limit")
                if not member.isfile() or not member.name.startswith("control-ownership/"):
                    continue
                if Path(member.name).suffix != ".jsonl" or member.name in hashes:
                    raise ValueError("Iris ownership archive has unexpected or duplicate entries")
                contents = bundle.extractfile(member).read()
                hashes[member.name] = hashlib.sha256(contents).hexdigest()
                path = Path(temporary) / Path(member.name).name
                path.write_bytes(contents)
                paths.append(path)
        evidence = lifecycle_ownership(paths)
    if evidence.sandbox_ids:
        raise ValueError("This ruling reconciler handles unbound requests only; exact IDs require their own recovery")
    return hashes, evidence.unbound_requests


def terminal_attempt(
    controls: ArtifactRef,
    root: str,
    producer: ReconciliationProducer,
    ruling: OwnershipRuling,
    *,
    require_grace: bool = True,
) -> UnboundControlAttempt:
    """Bind the failed controls to the actual terminal Iris attempt and its archive."""
    document = read_ref(controls)
    if (
        document["driver"]["execution_job"] != ruling.execution_job
        or (document["driver"].get("daytona") or {}).get("account", "rl") != ruling.account.value
        or not document["admission_blocked"]
    ):
        raise ValueError("Ledger ruling does not bind this blocked control execution/account")
    task_id = JobName.from_wire(f"/benfeuer/{ruling.execution_job}/0")
    with connect_controller(cluster_name="cw-us-east-02a") as endpoint:
        with IrisClient.remote(endpoint.url, credentials=endpoint.credentials) as client:
            status = client.task(task_id).describe().status
    if len(status.attempts) != 1:
        raise ValueError("Controls reconciliation requires the exact single execution attempt")
    attempt = status.attempts[0]
    archive = attempt.output_archive
    if attempt.state not in TERMINAL_TASK_STATES or attempt.finished_at is None:
        raise ValueError("Creation has not conclusively stopped")
    finished_at = datetime.fromtimestamp(attempt.finished_at.epoch_seconds(), UTC)
    if require_grace and datetime.now(UTC) - finished_at <= GRACE:
        raise ValueError("Ledger ruling requires more than one hour after all creation has stopped")
    if archive is None or archive.state is not TaskOutputArchiveState.UPLOADED:
        raise ValueError("Iris ownership archive is unavailable")
    original = ArtifactRef(uri=archive.uri, sha256=archive.sha256)
    hashes, requests = archived_requests(original)
    archive_ref = ArtifactRef(uri=root + "/lifecycle.tar.zst", sha256=original.sha256)
    target = StoragePath(archive_ref.uri)
    if not target.exists():
        target.write_bytes(lifecycle_archive_bytes(original), auto_mkdir=True)
    if archived_requests(archive_ref) != (hashes, requests):
        raise ValueError("Durable lifecycle archive differs from the actual Iris output")
    terminal = seal(
        root + "/iris-terminal.json",
        {
            "execution_job": ruling.execution_job,
            "account": ruling.account.value,
            "producer": producer.model_dump(mode="json"),
            "task_id": str(task_id),
            "attempt_uid": attempt.attempt_uid,
            "state": attempt.state.value,
            "finished_at": finished_at.isoformat(),
            "lifecycle_archive": archive_ref.model_dump(mode="json"),
            "original_iris_archive": original.model_dump(mode="json"),
        },
    )
    return UnboundControlAttempt(
        execution_job=ruling.execution_job,
        account=ruling.account,
        attempt_uid=attempt.attempt_uid,
        controls=controls,
        iris_terminal_evidence=terminal,
        lifecycle_archive=archive_ref,
        lifecycle_sha256=hashes,
        unbound_requests=requests,
        finished_at=finished_at,
    )


def validate_ownership_reconciliation(controls: ArtifactRef, reference: ArtifactRef) -> None:
    """Require a complete, hash-bound ledger reconciliation before retry admission."""
    document = read_ref(reference)
    if document.get("kind") == "atlas-controls-owned-absence-v1":
        report = ControlOwnedAbsence.model_validate(document)
        discovery = validate_creation_discovery(controls, report.discovery)
        require_owned_absence_lineage(report, discovery)
        if not report.resolved:
            raise ValueError("Prior owned sandbox remains unresolved")
        return
    previous = read_ref(controls)
    report = ControlOwnershipReconciliation.model_validate(document)
    attempt = report.attempt
    if (
        previous["driver"]["execution_job"] != attempt.execution_job
        or (previous["driver"].get("daytona") or {}).get("account", "rl") != attempt.account.value
        or not previous["admission_blocked"]
        or attempt.controls != controls
        or not report.resolved
    ):
        raise ValueError("Prior control ownership remains unresolved or belongs to another attempt")
    terminal = read_ref(attempt.iris_terminal_evidence)
    if report.kind == "atlas-controls-unbound-reconciliation-v3" and terminal.get("account") != attempt.account.value:
        raise ValueError("Ownership settlement differs from its terminal account evidence")
    if (
        terminal["execution_job"] != attempt.execution_job
        or terminal["producer"] != report.producer.model_dump(mode="json")
        or terminal["attempt_uid"] != attempt.attempt_uid
        or terminal["finished_at"] != attempt.finished_at.isoformat()
        or terminal["lifecycle_archive"] != attempt.lifecycle_archive.model_dump(mode="json")
    ):
        raise ValueError("Ownership settlement differs from its terminal Iris evidence")
    if report.kind != "atlas-controls-v4-unbound-reconciliation-v1":
        original = ArtifactRef.model_validate(terminal["original_iris_archive"])
        if original.sha256 != attempt.lifecycle_archive.sha256:
            raise ValueError("Durable lifecycle archive differs from its original Iris digest")
    hashes, requests = archived_requests(attempt.lifecycle_archive)
    if hashes != attempt.lifecycle_sha256 or requests != attempt.unbound_requests:
        raise ValueError("Ownership settlement differs from the actual lifecycle archive")


def validate_creation_discovery(controls: ArtifactRef, reference: ArtifactRef) -> ControlCreationDiscovery:
    """Verify owned-ID lineage without treating discovery as cleanup or released capacity."""
    previous = read_ref(controls)
    report = ControlCreationDiscovery.model_validate(read_ref(reference))
    attempt = report.attempt
    terminal = read_ref(attempt.iris_terminal_evidence)
    if (
        attempt.controls != controls
        or previous["driver"]["execution_job"] != attempt.execution_job
        or (previous["driver"].get("daytona") or {}).get("account") != ControlAccount.EVAL.value
        or not previous["admission_blocked"]
        or terminal["account"] != ControlAccount.EVAL.value
        or terminal["execution_job"] != attempt.execution_job
        or terminal["attempt_uid"] != attempt.attempt_uid
        or terminal["producer"] != report.producer.model_dump(mode="json")
        or terminal["finished_at"] != attempt.finished_at.isoformat()
        or terminal["lifecycle_archive"] != attempt.lifecycle_archive.model_dump(mode="json")
    ):
        raise ValueError("Owned creation discovery differs from its stopped EVAL execution")
    original = ArtifactRef.model_validate(terminal["original_iris_archive"])
    hashes, requests = archived_requests(attempt.lifecycle_archive)
    if (
        original.sha256 != attempt.lifecycle_archive.sha256
        or hashes != attempt.lifecycle_sha256
        or requests != attempt.unbound_requests
    ):
        raise ValueError("Owned creation discovery differs from the actual creation request archive")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-ref", type=Path, required=True)
    parser.add_argument("--ruling", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("reconcile", "discover", "owned-absence"), default="reconcile")
    parser.add_argument("--discovery-ref", type=Path)
    args = parser.parse_args()
    producer = ReconciliationProducer(
        revision=require_clean_landed_checkout(), tree_sha=git_value(REPO_ROOT, "rev-parse", "HEAD^{tree}")
    )
    configure_coreweave_s3()
    controls = ArtifactRef.model_validate_json(args.controls_ref.read_text())
    ruling = OwnershipRuling.model_validate_json(args.ruling.read_text())
    root = str(StoragePath(controls.uri).parent / "ownership-reconciliations" / uuid4().hex)
    discovery_ref = None
    if args.mode == "owned-absence":
        if args.discovery_ref is None:
            parser.error("--mode owned-absence requires --discovery-ref")
        discovery_ref = ArtifactRef.model_validate_json(args.discovery_ref.read_text())
        discovery = validate_creation_discovery(controls, discovery_ref)
        if discovery.ruling != ruling:
            raise ValueError("Owned absence ruling differs from the sealed discovery")
        attempt = discovery.attempt
    else:
        attempt = terminal_attempt(controls, root, producer, ruling, require_grace=args.mode != "discover")
    connection = DaytonaConnection(
        api_key=require_secret(ruling.account.credential_name), api_url="https://app.daytona.io/api", target="us"
    )

    async def observe():
        async with connection.client_factory()() as client:
            if discovery_ref is not None:
                return await reconcile_owned_absence(client, controls, discovery_ref, producer)
            if args.mode == "discover":
                return await discover_owned_creations(client, attempt, producer, ruling)
            return await reconcile_unbound_requests(client, attempt, producer, ruling)

    report = asyncio.run(observe())
    filename = {"discover": "discovery.json", "reconcile": "reconciliation.json", "owned-absence": "owned-absence.json"}
    reference = seal(root + "/" + filename[args.mode], report.model_dump(mode="json"))
    if args.mode == "discover":
        validate_creation_discovery(controls, reference)
    args.output.write_text(reference.model_dump_json() + "\n")
    print(
        json.dumps(
            {
                "receipt": reference.model_dump(mode="json"),
                "resolved": report.resolved,
                "requests": len(attempt.unbound_requests),
                "provider_mutations": 0,
            }
        )
    )
    return 0 if args.mode == "discover" else int(not report.resolved)


if __name__ == "__main__":
    raise SystemExit(main())
