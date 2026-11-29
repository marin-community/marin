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
from typing import Literal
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
    execution_job: RuledExecution
    policy: Literal["not-created-after-one-hour-exact-name-and-label-search"]


class ReconciliationProducer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")


class UnboundControlAttempt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_job: RuledExecution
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


class ControlOwnershipReconciliation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-controls-v4-unbound-reconciliation-v1", "atlas-controls-unbound-reconciliation-v2"] = (
        "atlas-controls-unbound-reconciliation-v2"
    )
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
        if self.ruling.execution_job != self.attempt.execution_job:
            raise ValueError("Ownership ruling belongs to another execution")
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
    if ruling.execution_job != attempt.execution_job:
        raise ValueError("Ownership ruling belongs to another execution")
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
        attempt=attempt, producer=producer, ruling=ruling, checked_at=checked_at, inventory=inventory, requests=decisions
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
    controls: ArtifactRef, root: str, producer: ReconciliationProducer, ruling: OwnershipRuling
) -> UnboundControlAttempt:
    """Bind the failed controls to the actual terminal Iris attempt and its archive."""
    document = read_ref(controls)
    if (
        document["driver"]["execution_job"] != ruling.execution_job
        or (document["driver"].get("daytona") or {}).get("account", "rl") != "rl"
        or not document["admission_blocked"]
    ):
        raise ValueError("Ledger ruling does not bind this blocked RL execution")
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
    if datetime.now(UTC) - finished_at <= GRACE:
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
    previous = read_ref(controls)
    report = ControlOwnershipReconciliation.model_validate(read_ref(reference))
    attempt = report.attempt
    if (
        previous["driver"]["execution_job"] != attempt.execution_job
        or (previous["driver"].get("daytona") or {}).get("account", "rl") != "rl"
        or not previous["admission_blocked"]
        or attempt.controls != controls
        or not report.resolved
    ):
        raise ValueError("Prior control ownership remains unresolved or belongs to another attempt")
    terminal = read_ref(attempt.iris_terminal_evidence)
    if (
        terminal["execution_job"] != attempt.execution_job
        or terminal["producer"] != report.producer.model_dump(mode="json")
        or terminal["attempt_uid"] != attempt.attempt_uid
        or terminal["finished_at"] != attempt.finished_at.isoformat()
        or terminal["lifecycle_archive"] != attempt.lifecycle_archive.model_dump(mode="json")
    ):
        raise ValueError("Ownership settlement differs from its terminal Iris evidence")
    if report.kind == "atlas-controls-unbound-reconciliation-v2":
        original = ArtifactRef.model_validate(terminal["original_iris_archive"])
        if original.sha256 != attempt.lifecycle_archive.sha256:
            raise ValueError("Durable lifecycle archive differs from its original Iris digest")
    hashes, requests = archived_requests(attempt.lifecycle_archive)
    if hashes != attempt.lifecycle_sha256 or requests != attempt.unbound_requests:
        raise ValueError("Ownership settlement differs from the actual lifecycle archive")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-ref", type=Path, required=True)
    parser.add_argument("--ruling", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    producer = ReconciliationProducer(
        revision=require_clean_landed_checkout(), tree_sha=git_value(REPO_ROOT, "rev-parse", "HEAD^{tree}")
    )
    configure_coreweave_s3()
    controls = ArtifactRef.model_validate_json(args.controls_ref.read_text())
    ruling = OwnershipRuling.model_validate_json(args.ruling.read_text())
    root = str(StoragePath(controls.uri).parent / "ownership-reconciliations" / uuid4().hex)
    attempt = terminal_attempt(controls, root, producer, ruling)
    connection = DaytonaConnection(
        api_key=require_secret("DAYTONA_RL_API_KEY"), api_url="https://app.daytona.io/api", target="us"
    )

    async def observe():
        async with connection.client_factory()() as client:
            return await reconcile_unbound_requests(client, attempt, producer, ruling)

    report = asyncio.run(observe())
    reference = seal(root + "/reconciliation.json", report.model_dump(mode="json"))
    args.output.write_text(reference.model_dump_json() + "\n")
    print(
        json.dumps(
            {
                "receipt": reference.model_dump(mode="json"),
                "resolved": report.resolved,
                "requests": len(report.requests),
                "provider_mutations": 0,
            }
        )
    )
    return int(not report.resolved)


if __name__ == "__main__":
    raise SystemExit(main())
