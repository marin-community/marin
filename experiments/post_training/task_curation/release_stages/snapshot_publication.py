# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snapshot publication: seal derived contracts and publish the assembly snapshot.

One maintained module replaces the per-release ``publish-<release>-snapshot`` and
``seal-<release>-contracts`` scripts (see INVENTORY.md). All release-identifying
values arrive as typed :class:`SnapshotPublicationInputs`; the dry run
(``check_only``) verifies every precondition with zero writes (DESIGN.md §8b — this
stage writes object storage, not SQL, but the same pre-write discipline applies).
"""

import argparse
import hashlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from finestore.rl.curation import CurationCatalog
from finestore.rl.curation import SourceDeclaration as CatalogSourceDeclaration
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

import experiments.post_training.task_curation.release_stages.alerts as alerts
from experiments.post_training.task_curation.catalog_identity import verify_population_coverage
from experiments.post_training.task_curation.catalog_snapshot import (
    PublicationSource,
    publish_assembly_snapshot,
)
from experiments.post_training.task_curation.release_stages.atlas_drift import DriftDecision, apply_demotions
from experiments.post_training.task_curation.release_stages.declarations import payload_declarations
from experiments.post_training.task_curation.release_stages.manifest import (
    ArtifactRef,
    sealed_contract_rows,
)
from experiments.post_training.task_curation.release_stages.refresh_inclusions import (
    SourceRefreshRule,
    require_refresh_inclusions,
)
from experiments.post_training.task_curation.source import SourceInfo
from experiments.post_training.task_curation.source_duplicate_ci import fingerprint_input
from experiments.post_training.task_curation.sources import all_sources
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id


@dataclass(frozen=True)
class SnapshotPublicationInputs:
    """Typed inputs for one snapshot-publication run; every value is a graph output."""

    release_id: str
    snapshot_id: str
    prior_snapshot_id: str
    source_revision: str
    catalog_root: str
    release_root: str
    targets: tuple[str, ...]
    removed_sources: tuple[str, ...]
    expected_source_count: int
    expected_contract_count: int
    expected_contract_tasks: int
    census_receipt: ArtifactRef
    identity_receipt: ArtifactRef
    backend_receipt: ArtifactRef
    contracts: ArtifactRef
    deliberate_exclusions: tuple[str, ...] = ()
    drift_demotions: dict[str, DriftDecision] = field(default_factory=dict)
    refresh_rules: tuple[SourceRefreshRule, ...] = ()
    catalog_source_ids: tuple[str, ...] = ()
    policy_recut: ArtifactRef | None = None

    def validate(self) -> None:
        """Refuse malformed inputs before any read runs."""
        if not self.release_id or not self.snapshot_id or not self.prior_snapshot_id:
            raise ValueError("release_id, snapshot_id and prior_snapshot_id are required")
        if not self.source_revision:
            raise ValueError("source_revision (the expected landed repo sha) is required")
        if self.expected_source_count <= 0 or not self.targets:
            raise ValueError("expected_source_count and targets must be non-empty")


def _read_ref(ref: ArtifactRef) -> dict:
    payload = StoragePath(ref.uri).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref.sha256:
        raise ValueError(f"sealed reference digest mismatch: {ref.uri}")
    return json.loads(payload)


def _seal(release_root: str, name: str, value: dict) -> ArtifactRef:
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path = StoragePath(f"{release_root}/{name}")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(
                f"snapshot artifact already exists at {path}; bump the release prefix instead of overwriting"
            )
    else:
        path.write_bytes(raw, auto_mkdir=True)
    if path.read_bytes() != raw:
        raise ValueError(f"seal readback mismatch at {path}")
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(raw).hexdigest())


def verify_repo_state(repo_root: Path, inputs: SnapshotPublicationInputs) -> str:
    """The publishing checkout must be clean and contain the plan's pinned revision.

    In the in-region bundle mode the submitter attests the workspace (the guard's
    landing-log check carries the landed attestation) and the git checks cannot run.
    """
    from experiments.post_training.task_curation.release_stages.guard import (  # noqa: PLC0415 — avoids the guard/snapshot cycle at module load
        attested_revision,
    )

    attested = attested_revision()
    if attested is not None:
        return attested
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    if dirty:
        raise ValueError(f"publishing checkout is dirty:\n{dirty[:400]}")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    pinned = subprocess.run(
        ["git", "merge-base", "--is-ancestor", inputs.source_revision, revision],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if pinned.returncode != 0:
        raise ValueError(
            f"checkout HEAD {revision} does not contain the plan's pinned revision {inputs.source_revision}; "
            "cut from a checkout that contains it"
        )
    return revision


class _CarriedDeclarationSource:
    """A source view whose declaration is the served row (a deliberate exclusion):
    the assembly publication projects the served declaration verbatim."""

    def __init__(self, source: PublicationSource, served_declaration: CatalogSourceDeclaration) -> None:
        self._source = source
        self._served_declaration = served_declaration

    @property
    def info(self) -> SourceInfo:
        return self._source.info

    @property
    def declaration(self) -> CatalogSourceDeclaration:
        return self._served_declaration


def verify_current_declarations(inputs: SnapshotPublicationInputs) -> dict[str, dict]:
    """Current declarations must cover exactly the release population with no drift."""
    if inputs.policy_recut is not None:
        from experiments.post_training.task_curation.release_stages.policy_recut import payload  # noqa: PLC0415

        current = payload(inputs.policy_recut)
        if len(current) != inputs.expected_source_count:
            raise ValueError("Policy snapshot source count differs from its frozen payload")
        return current
    sources = apply_demotions(all_sources(), inputs.drift_demotions)
    current = payload_declarations(lambda: sources)
    if len(current) != inputs.expected_source_count:
        raise ValueError(f"{len(current)} current declarations, expected {inputs.expected_source_count}")
    return current


def frozen_publication_sources(inputs: SnapshotPublicationInputs, live_sources: dict) -> list:
    """Resolve source identity only; declarations come from the sealed cut."""
    if inputs.policy_recut is None:
        raise ValueError("Frozen publication requires its policy decision")
    sources = []
    from finestore.rl.curation import QualifiedSourceDeclaration  # noqa: PLC0415

    from experiments.post_training.task_curation.release_stages.policy_recut import (  # noqa: PLC0415
        catalog_projection,
        verified,
    )

    parent = verified(inputs.policy_recut).parent
    if parent["source_revision"] != inputs.source_revision:
        raise ValueError("Policy snapshot source execution changed")
    frozen = catalog_projection(inputs.policy_recut)
    by_id = {canonical_source_id(source.info.id): source for source in live_sources.values()}
    missing = set(frozen) - by_id.keys()
    if missing:
        raise ValueError(f"Frozen snapshot sources cannot resolve their identity: {sorted(missing)}")
    for source_id, row in sorted(frozen.items()):
        qualified = row["status"] == "Available" or any(
            key in row for key in ("actor_census_input", "current_release", "within_source_dedup")
        )
        model = QualifiedSourceDeclaration if qualified else CatalogSourceDeclaration
        sources.append(_CarriedDeclarationSource(by_id[source_id], model.model_validate(row)))
    return sources


def carry_deliberate_exclusions(
    inputs: SnapshotPublicationInputs, current: dict[str, dict], prior_declarations_uri: str
) -> dict[str, dict]:
    """A deliberately excluded source carries the prior release's declaration verbatim.

    The frozen layer's re-pin is not adopted (the reason lives in the policy config's
    DELIBERATE_EXCLUSIONS), so the served row substitutes — the same substitution the
    declarations stage seals into the release's declarations document.
    """
    if not inputs.deliberate_exclusions:
        return current
    prior = json.loads(StoragePath(prior_declarations_uri).read_text())
    missing = sorted(set(inputs.deliberate_exclusions) - set(prior))
    if missing:
        raise ValueError(f"deliberate exclusions the prior release never declared: {missing[:5]}")
    return {
        **current,
        **{source_id: prior[source_id] for source_id in inputs.deliberate_exclusions},
    }


def verify_no_prior_drift(
    inputs: SnapshotPublicationInputs, current: dict[str, dict], prior_declarations_uri: str
) -> None:
    """Non-target declarations must be byte-identical to the prior snapshot's.

    A planned removal must be absent from the current declarations; it is the only
    prior source allowed to disappear.
    """
    prior = json.loads(StoragePath(prior_declarations_uri).read_text())
    still_declared = sorted(set(inputs.removed_sources) & set(current))
    require_refresh_inclusions(set(current) | set(inputs.catalog_source_ids), prior, inputs.refresh_rules)
    if still_declared:
        raise ValueError(f"planned removals are still declared: {still_declared[:4]}")
    drift = []
    for source_id, row in prior.items():
        if source_id in inputs.targets or source_id in inputs.removed_sources:
            continue
        if source_id not in current or fingerprint_input(current[source_id]) != fingerprint_input(row):
            drift.append(source_id)
    if drift:
        raise ValueError(f"non-target declaration drift: {drift[:4]}")


def verify_survey_alignment(inputs: SnapshotPublicationInputs, current: dict[str, dict]) -> tuple[dict, dict]:
    """Bind both surveys; only Excluded sources without a population may lack identity evidence."""
    identity = _read_ref(inputs.identity_receipt)
    backend = _read_ref(inputs.backend_receipt)
    verify_population_coverage(current, set(identity["fingerprints"]), {row["source_id"] for row in backend["sources"]})
    expected = (inputs.catalog_root, inputs.snapshot_id)
    for name, document in (("identity", identity), ("backend", backend)):
        binding = (document.get("catalog_root"), document.get("snapshot_id"))
        if binding != expected:
            raise ValueError(f"{name} survey publication binding {binding!r} differs from {expected!r}")
    return identity, backend


def seal_contracts(inputs: SnapshotPublicationInputs) -> ArtifactRef:
    """Seal every target's derived-contract receipt against its census binding.

    The census covers the whole declared population; each target must appear in it
    and hold a registered receipt, or the stage refuses.
    """
    census = _read_ref(inputs.census_receipt)
    declarations = {result["declaration"]["id"]: result["declaration"] for result in census["results"]}
    uncensused = sorted(set(inputs.targets) - set(declarations))
    if uncensused:
        raise ValueError(f"targets missing from the census: {uncensused}")
    receipts = {row["source_id"]: row for row in sealed_contract_rows(_read_ref(inputs.contracts))}
    unregistered = sorted(set(inputs.targets) - set(receipts))
    if unregistered:
        raise ValueError(f"targets without a derived-contract receipt: {unregistered}")
    rows = []
    for source_id in inputs.targets:
        receipt = receipts[source_id]
        if receipt["input"] != declarations[source_id]["actor_census_input"]:
            raise ValueError(
                f"derived-contract receipt actor binding does not match the frozen declaration: {source_id}"
            )
        rows.append(receipt)
    if len(rows) != inputs.expected_contract_count:
        raise ValueError(f"{len(rows)} sealed contracts, expected {inputs.expected_contract_count}")
    if sum(row["input"]["measured_tasks"] for row in rows) != inputs.expected_contract_tasks:
        raise ValueError("sealed contract measured tasks disagree with the release plan")
    return _seal(inputs.release_root, "fresh-contracts.json", {"contracts": rows})


def run_snapshot_publication(
    inputs: SnapshotPublicationInputs,
    *,
    check_only: bool,
    repo_root: Path,
    prior_declarations_uri: str,
    feeds: tuple[Path, ...] | None = None,
    publish: Callable | None = None,
) -> dict:
    """Run one snapshot-publication pass; ``check_only`` verifies with zero writes."""
    inputs.validate()
    alert_feeds = feeds if feeds is not None else (alerts.WATCHDOG_FEED,)
    mode = "check-only" if check_only else "write"
    alerts.stage_started(inputs.release_id, "snapshot_publication", {"mode": mode}, alert_feeds)
    try:
        revision = verify_repo_state(repo_root, inputs)
        current = carry_deliberate_exclusions(inputs, verify_current_declarations(inputs), prior_declarations_uri)
        verify_no_prior_drift(inputs, current, prior_declarations_uri)
        _identity, _backend = verify_survey_alignment(inputs, current)
        frozen_sources = frozen_publication_sources(inputs, all_sources()) if inputs.policy_recut is not None else None
        proof: dict[str, object] = {
            "kind": "snapshot-publication",
            "release_id": inputs.release_id,
            "snapshot_id": inputs.snapshot_id,
            "prior_snapshot": inputs.prior_snapshot_id,
            "source_revision": revision,
            "source_count": len(current),
            "contract_count": inputs.expected_contract_count,
            "contract_tasks": inputs.expected_contract_tasks,
            "new_admissions": sorted(inputs.targets),
            "identity": {"uri": inputs.identity_receipt.uri, "sha256": inputs.identity_receipt.sha256},
            "backend": {"uri": inputs.backend_receipt.uri, "sha256": inputs.backend_receipt.sha256},
            "declarations_sha256": (
                hashlib.sha256((json.dumps(current, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
            ),
            "recorded_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        }
        if check_only:
            proof["sql_writes"] = 0
            alerts.stage_finished(
                inputs.release_id,
                "snapshot_publication",
                {"mode": "check-only", "snapshot_id": inputs.snapshot_id},
                alert_feeds,
            )
            return proof
        configure_coreweave_s3()
        contracts_ref = seal_contracts(inputs)
        binding_digest = hashlib.sha256((json.dumps(proof, sort_keys=True, indent=2) + "\n").encode()).hexdigest()
        binding = _seal(inputs.release_root, f"snapshot-bindings/{binding_digest}.json", proof)
        catalog = CurationCatalog(inputs.catalog_root)
        if catalog.current().snapshot_id != inputs.prior_snapshot_id:
            raise ValueError(
                f"catalog pointer is {catalog.current().snapshot_id!r}, expected the prior snapshot"
                f" {inputs.prior_snapshot_id!r}"
            )
        publish = publish if publish is not None else publish_assembly_snapshot
        # The publication writes the carried declarations: an excluded source's served
        # row publishes verbatim, not the frozen layer's re-pin.
        sources = frozen_sources if frozen_sources is not None else []
        live_sources = {} if frozen_sources is not None else all_sources()
        for source in (() if inputs.policy_recut else live_sources.values()):
            source_id = canonical_source_id(source.info.id)
            if source_id in inputs.deliberate_exclusions and source_id in current:
                sources.append(
                    _CarriedDeclarationSource(source, type(source.declaration).model_validate(current[source_id]))
                )
            else:
                sources.append(source)
        result = publish(inputs.catalog_root, inputs.snapshot_id, sources, assembly_commit=revision)
        if CurationCatalog(inputs.catalog_root).current().snapshot_id != inputs.snapshot_id:
            raise ValueError(f"catalog pointer did not move to {inputs.snapshot_id!r}")
        final = {
            **proof,
            "contracts": {"uri": contracts_ref.uri, "sha256": contracts_ref.sha256},
            "binding_receipt": {"uri": binding.uri, "sha256": binding.sha256},
            "publication": result.model_dump(mode="json"),
        }
        publication_ref = _seal(inputs.release_root, "snapshot-publication.json", final)
        alerts.stage_finished(
            inputs.release_id,
            "snapshot_publication",
            {
                "mode": "write",
                "snapshot_id": inputs.snapshot_id,
                "uri": publication_ref.uri,
                "sha256": publication_ref.sha256,
            },
            alert_feeds,
        )
        return {**final, "receipt": {"uri": publication_ref.uri, "sha256": publication_ref.sha256}}
    except Exception as error:
        alerts.stage_failed(inputs.release_id, "snapshot_publication", {"error": str(error)[:500]}, alert_feeds)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Path to a JSON SnapshotPublicationInputs document")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--prior-declarations", required=True, help="URI of the prior snapshot's declarations document")
    parser.add_argument("--mode", choices=("check-only", "write"), default="check-only")
    args = parser.parse_args()
    document = json.loads(args.inputs.read_text(encoding="utf-8"))
    for name in ("census_receipt", "identity_receipt", "backend_receipt", "contracts"):
        document[name] = ArtifactRef(**document[name])
    inputs = SnapshotPublicationInputs(**document)
    configure_coreweave_s3()
    proof = run_snapshot_publication(
        inputs,
        check_only=args.mode == "check-only",
        repo_root=args.repo_root,
        prior_declarations_uri=args.prior_declarations,
    )
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
