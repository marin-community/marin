# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conserve a full publication census while reusing exact-input retained facts."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from marin.execution.artifact import Artifact, ArtifactRecord, read_record, result_type_name, write_record
from rigging.filesystem.storage_path import StoragePath

import experiments.post_training.task_curation.release_stages.alerts as alerts
from experiments.post_training.task_curation.release_stages.census import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source_duplicate_ci import fingerprint_input


class PriorCensus(Artifact):
    """A staged, immutable census associated with the frozen prior curriculum load."""

    curriculum_load_id: str
    census: ArtifactRef


def stage_prior_census(source: Path, expected_sha256: str, root: str, curriculum_load_id: str) -> PriorCensus:
    """Stage small census metadata byte-for-byte; refuse replacement of a prior binding."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("prior census digest does not match the supplied immutable pin")
    document = json.loads(raw)
    if len(document["results"]) != document["sources"]:
        raise ValueError("prior census source count disagrees with its result rows")
    target = StoragePath(root) / f"census-{expected_sha256}.json"
    if target.exists() and target.read_bytes() != raw:
        raise ValueError("staged prior census exists with different bytes")
    artifact = PriorCensus(
        path=root,
        curriculum_load_id=curriculum_load_id,
        census=ArtifactRef(uri=str(target), sha256=expected_sha256),
    )
    existing = read_record(root)
    if existing is not None and (
        existing.result_type != result_type_name(PriorCensus) or existing.result != artifact.result_payload()
    ):
        raise ValueError("prior census artifact already binds different evidence")
    if not target.exists():
        target.write_bytes(raw, auto_mkdir=True)
    read_ref(artifact.census)
    if existing is None:
        write_record(
            ArtifactRecord(output_path=root, result_type=result_type_name(PriorCensus), result=artifact.result_payload())
        )
    return artifact


@dataclass(frozen=True)
class PublicationCensusInputs:
    release_id: str
    source_revision: str
    declarations: ArtifactRef
    fresh_census: ArtifactRef
    prior_census: ArtifactRef
    expected_source_count: int
    output_root: str

    def validate(self) -> None:
        if not self.release_id or not self.source_revision or not self.output_root or self.expected_source_count <= 0:
            raise ValueError("publication census requires release identity, output root and source count")


def compose_census(declarations: dict, fresh: dict, prior: dict, expected_sources: int) -> dict:
    """Replace fresh populations and carry retained facts only at identical actor inputs."""

    def index(document: dict) -> dict:
        rows = {row["source_id"]: row for row in document["results"]}
        if len(rows) != len(document["results"]) or len(rows) != document["sources"]:
            raise ValueError("census repeats or miscounts source IDs")
        return rows

    old, new = index(prior), index(fresh)
    if set(new) - set(declarations):
        raise ValueError("fresh census contains undeclared sources")
    missing = set(declarations) - set(new) - set(old)
    if missing:
        raise ValueError(f"publication census lacks retained evidence: {sorted(missing)}")
    results = []
    for source_id, declaration in sorted(declarations.items()):
        row = new.get(source_id, old.get(source_id))
        assert row is not None
        previous = row["declaration"]
        if previous.get("actor_census_input") != declaration.get("actor_census_input") or fingerprint_input(
            previous
        ) != fingerprint_input(declaration):
            raise ValueError(f"publication census evidence has a stale population: {source_id}")
        inventory = row.get("inventory")
        count = (inventory or {}).get("retained_tasks", 0)
        if count != declaration["task_count"]:
            raise ValueError(f"publication census count disagrees with the frozen declaration: {source_id}")
        if inventory is not None:
            binding = declaration["actor_census_input"]
            if (
                inventory["task_specs_sha256"] != binding["task_specs_sha256"]
                or row["oracle_tasks"] != inventory["oracle_tasks"]
            ):
                raise ValueError(f"publication census inventory does not bind its frozen input: {source_id}")
        results.append({**row, "declaration": declaration})
    if len(results) != expected_sources:
        raise ValueError(f"publication census inventories {len(results)} sources, expected {expected_sources}")
    return {
        "sources": len(results),
        "tasks": sum((row.get("inventory") or {}).get("retained_tasks", 0) for row in results),
        "results": results,
        "fresh_sources": sorted(new),
        "retained_sources": sorted(set(declarations) - set(new)),
        "retained_actor_inputs_verified": True,
        "source_commands": 0,
        "model_requests": 0,
    }


def run_publication_census(inputs: PublicationCensusInputs, *, dry_run: bool, feeds: tuple | None = None) -> dict:
    """Digest-verify inputs, conserve every population, and seal the full publication view."""
    alert_feeds = feeds if feeds is not None else (alerts.WATCHDOG_FEED,)
    alerts.stage_started(inputs.release_id, "publication_census", {"dry_run": dry_run}, alert_feeds)
    try:
        inputs.validate()
        proof = compose_census(
            read_ref(inputs.declarations),
            read_ref(inputs.fresh_census),
            read_ref(inputs.prior_census),
            inputs.expected_source_count,
        )
        proof.update(
            kind="atlas-publication-census",
            release_id=inputs.release_id,
            source_revision=inputs.source_revision,
            declarations=inputs.declarations.model_dump(mode="json"),
            fresh_census=inputs.fresh_census.model_dump(mode="json"),
            prior_census=inputs.prior_census.model_dump(mode="json"),
            dry_run=dry_run,
        )
        if not dry_run:
            receipt = seal(f"{inputs.output_root}/receipt.json", proof)
            proof["receipt"] = receipt.model_dump(mode="json")
        alerts.stage_finished(
            inputs.release_id, "publication_census", {"tasks": proof["tasks"], "sources": proof["sources"]}, alert_feeds
        )
        return proof
    except Exception as error:
        alerts.stage_failed(inputs.release_id, "publication_census", {"error": str(error)[:500]}, alert_feeds)
        raise
