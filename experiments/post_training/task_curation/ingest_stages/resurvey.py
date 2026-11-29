# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-run the overlap survey at refreshed registry pointers from the sealed fingerprint.

Ruling 2026-11-28 (the landing race): when a qualification landing's rebase
conflicts because another qualification moved the shared registry pointers, the
landing discards its commit and re-runs the overlap survey against the refreshed
registry head. The resurvey uses the source's sealed fingerprint and sealed
prepared-population locators — the population is never re-measured — and fails
closed exactly as the stage does when the fresh survey finds a new unacknowledged
overlap. A stale survey is never carried forward.
"""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.identity import canonical_sha256
from taskcompendium.source_fingerprints import SourceFingerprint

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.catalog_identity import canonical_identity_survey
from experiments.post_training.task_curation.ingest_stages.graph import IngestExecution
from experiments.post_training.task_curation.ingest_stages.overlap import (
    PopulationFingerprint,
    baseline_survey_at,
    review_population,
)
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.ingest_stages.registry_update import (
    RegistryPointers,
    read_fingerprints,
)
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source_duplicate_ci import FingerprintReference
from experiments.post_training.task_curation.source_population_cache import PopulationLocations

REQUEST_FILENAME = "atlas-resurvey-request.json"
REPORT_FILENAME = "atlas-resurvey-report.json"


class ResurveyRequest(BaseModel):
    """The sealed inputs one landing-race resurvey needs; no population re-measurement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution: IngestExecution
    fingerprint_reference: ArtifactRef
    locators: ArtifactRef
    pointers: RegistryPointers
    catalog: dict[str, dict]


def resurvey_population(request: ResurveyRequest, output_root: str) -> dict[str, ArtifactRef]:
    """Survey the sealed fingerprint against the refreshed baseline, fail-closed."""
    regional_worker(request.execution.policy.cluster, request.execution.artifact_root, output_root)
    reference = FingerprintReference.model_validate(read_ref(request.fingerprint_reference))
    survey = canonical_identity_survey(read_ref(ArtifactRef(uri=reference.uri, sha256=reference.sha256)))
    fingerprint = survey.fingerprints[request.execution.policy.source_id]
    if fingerprint is None:
        raise ValueError("the sealed survey carries no fingerprint for the source")
    declarations = {
        source_id: request.catalog[source_id]
        for source_id in (*read_fingerprints(request.pointers.fingerprints), request.execution.policy.source_id)
        if source_id in request.catalog
    }
    measured = PopulationFingerprint(
        population=_population_identity(request, fingerprint),
        fingerprint=fingerprint,
        locations=PopulationLocations.model_validate(read_ref(request.locators)),
    )
    baseline, baseline_locations = baseline_survey_at(
        request.pointers,
        declarations,
        request.execution.artifact_root,
        f"resurvey-{request.execution.policy.digest()[:16]}",
    )
    return review_population(
        request.execution, measured, baseline, baseline_locations, prefix_join(output_root, "survey")
    )


def _population_identity(request: ResurveyRequest, fingerprint: SourceFingerprint) -> SourceTextPopulation:
    """The population identity the survey keys on; its bytes are never read here.

    The identity fields derive from the sealed fingerprint and the execution, so the
    stage sources carry no measured literals.
    """
    digest = canonical_sha256(
        {"source": request.execution.policy.source_id, "fingerprint": fingerprint.model_dump(mode="json")}
    )
    return SourceTextPopulation(
        path=request.execution.artifact_root,
        source_id=request.execution.policy.source_id,
        dataset_id=request.execution.policy.upstream.repository,
        dataset_revision=request.execution.policy.upstream.revision,
        source_version=request.execution.source_revision,
        converter_revision=request.execution.source_revision,
        text_renderer_version="resurvey",
        task_count=fingerprint.task_count,
        text_sha256=digest,
        task_specs_sha256=digest,
        main_output_dir=request.execution.artifact_root,
        specs_output_dir=request.execution.artifact_root,
        converter_rejections={},
        admission_rejections={},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    request = ResurveyRequest.model_validate_json(args.request.read_bytes())
    outputs = resurvey_population(request, str(StoragePath(request.execution.artifact_root) / "resurvey"))
    result = {"outputs": {name: ref.model_dump(mode="json") for name, ref in outputs.items()}}
    seal_manifest(result, prefix_join(request.execution.artifact_root, "resurvey-report.json"))
    Path(REPORT_FILENAME).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
