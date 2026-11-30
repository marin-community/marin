# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure an explicitly frozen set of source pairs without changing their populations."""

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.source_fingerprints import (
    CURRENT_OVERLAP_VERSION,
    DuplicateLabel,
    DuplicateReview,
    SourceFingerprint,
)

from experiments.post_training.task_curation.duplicate_review import review_pairs
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json
from experiments.post_training.task_curation.source_fingerprints import pair_similarity
from experiments.post_training.task_curation.source_population_cache import (
    PopulationLocations,
    cache_population,
    read_hash_population,
)
from experiments.post_training.task_curation.task_neighbors import SAMPLE_SIZE, SEED, SHINGLE_CACHE_BYTES

logger = logging.getLogger(__name__)
RECEIPT_REFERENCE = "receipt.ref.json"


class IdentityOverlapScope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: ArtifactRef
    release_id: str
    snapshot_id: str
    output_root: str
    source_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    pairs: tuple[tuple[str, str], ...]
    fingerprints: dict[str, SourceFingerprint]

    @model_validator(mode="after")
    def exact_pair_populations(self) -> Self:
        if len(set(self.pairs)) != len(self.pairs) or any(left >= right for left, right in self.pairs):
            raise ValueError("Refresh pairs must be unique and canonically ordered")
        needed = {source for pair in self.pairs for source in pair}
        if needed != self.fingerprints.keys():
            raise ValueError("Refresh fingerprints must cover exactly the requested pair endpoints")
        if any(fp.task_count <= 0 or not fp.inputs for fp in self.fingerprints.values()):
            raise ValueError("Refresh requires complete nonempty population fingerprints")
        return self


class IdentityOverlapInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-identity-overlap-inputs-v1"] = "atlas-identity-overlap-inputs-v1"
    scope: IdentityOverlapScope
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    cluster: str
    artifact_root: str
    expected_pairs: int = Field(gt=0)

    @model_validator(mode="after")
    def registered_scope(self) -> Self:
        if self.artifact_root != refresh_root(self.scope.output_root):
            raise ValueError("Refresh output root differs from its frozen identity stage")
        if len(self.scope.pairs) != self.expected_pairs:
            raise ValueError("Refresh pair count differs from its registered scope")
        return self


class IdentityOverlapReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-identity-overlap-receipt-v1"] = "atlas-identity-overlap-receipt-v1"
    inputs: ArtifactRef
    scope_sha256: str
    producer_revision: str
    producer_tree_sha: str
    survey: ArtifactRef
    completed_pairs: int
    flagged_pairs: tuple[tuple[str, str], ...]
    sample_size: int
    cache_seconds: dict[str, float]
    pair_seconds: dict[str, float]
    completed_at: str


def refresh_root(output_root: str) -> str:
    return str(StoragePath(output_root) / "overlap-refresh")


def _verify_reviews(scope: IdentityOverlapScope, reviews: list[DuplicateReview]) -> None:
    measured = {}
    for review in reviews:
        pair = review.similarity
        key = (pair.left, pair.right)
        if key not in scope.pairs or key in measured:
            raise ValueError("Refresh includes a foreign or repeated pair")
        measurement = review.measurement
        if measurement is None:
            raise ValueError("Refresh pair has no measured evidence")
        if measurement.left_inputs_sha256 != canonical_sha256(
            scope.fingerprints[pair.left].inputs
        ) or measurement.right_inputs_sha256 != canonical_sha256(scope.fingerprints[pair.right].inputs):
            raise ValueError("Refresh measurement belongs to another population")
        if (
            measurement.version != CURRENT_OVERLAP_VERSION
            or measurement.seed != SEED
            or measurement.sample_size != SAMPLE_SIZE
            or measurement.left_to_right.population != scope.fingerprints[pair.left].task_count
            or measurement.right_to_left.population != scope.fingerprints[pair.right].task_count
        ):
            raise ValueError("Refresh measurement policy or population count differs")
        measured[key] = review
    if set(measured) != set(scope.pairs):
        raise ValueError("Refresh measurements do not cover the complete requested pair set")


def measure_requested_pairs(
    scope: IdentityOverlapScope, paths: dict[str, Path], receipt_root: str
) -> tuple[list[DuplicateReview], dict[str, float]]:
    """Measure only named pairs, using complete verified populations on both sides."""
    if paths.keys() != scope.fingerprints.keys():
        raise ValueError("Prepared populations differ from the requested endpoints")
    reviews = []
    timings = {}
    populations = {}
    for left, right in scope.pairs:
        started = time.monotonic()
        for source in tuple(populations):
            if source not in (left, right):
                del populations[source]
        for source in (left, right):
            if source not in populations:
                populations[source] = read_hash_population(
                    paths[source], scope.fingerprints[source].inputs, shingle_cache_bytes=SHINGLE_CACHE_BYTES
                )
        pair = pair_similarity(left, scope.fingerprints[left], right, scope.fingerprints[right])
        reviews.extend(review_pairs([pair], populations, {}, StoragePath(receipt_root), SAMPLE_SIZE))
        timings[f"{left}/{right}"] = time.monotonic() - started
        logger.info(
            "PAIR_PROGRESS completed=%d total=%d seconds=%.2f",
            len(reviews),
            len(scope.pairs),
            timings[f"{left}/{right}"],
        )
    _verify_reviews(scope, reviews)
    return reviews, timings


def run_refresh(reference: ArtifactRef, *, repo_root: Path) -> ArtifactRef:
    """Run the registered regional CPU measurement and commit only a complete receipt."""
    inputs = IdentityOverlapInputs.model_validate(read_ref(reference))
    if guard.attested_revision() != inputs.producer_revision:
        raise ValueError("Refresh worker is not executing its sealed producer revision")
    guard.assert_submission_allowed(repo_root)
    regional_worker(inputs.cluster, inputs.artifact_root, inputs.artifact_root)
    plan = read_ref(inputs.scope.plan)
    if (plan["release_id"], plan["snapshot_id"], plan["source_revision"]) != (
        inputs.scope.release_id,
        inputs.scope.snapshot_id,
        inputs.scope.source_revision,
    ):
        raise ValueError("Refresh scope does not bind its frozen release plan")
    if inputs.scope.output_root != str(StoragePath(plan["release_root"]) / "identity-backend"):
        raise ValueError("Refresh output does not belong to its release plan")
    attempt = str(StoragePath(inputs.artifact_root) / "attempts" / uuid4().hex)
    paths = {}
    timings = {}
    with TemporaryDirectory(prefix="atlas-pair-populations-") as temporary:
        scratch = Path(temporary)
        for source, fingerprint in inputs.scope.fingerprints.items():
            started = time.monotonic()
            paths[source] = cache_population(
                source,
                fingerprint,
                scratch,
                PopulationLocations(),
                {},
                source_bucket=StoragePath(inputs.artifact_root).bucket,
            )
            timings[source] = time.monotonic() - started
            logger.info(
                "CACHE_PROGRESS source=%s tasks=%d seconds=%.2f", source, fingerprint.task_count, timings[source]
            )
        reviews, pair_timings = measure_requested_pairs(inputs.scope, paths, str(StoragePath(attempt) / "neighbors"))
    survey = seal_json(
        str(StoragePath(attempt) / "reviews.json"),
        {
            "fingerprints": {key: fp.model_dump(mode="json") for key, fp in inputs.scope.fingerprints.items()},
            "reviews": [review.model_dump(mode="json") for review in reviews],
        },
    )
    flagged = tuple(
        (row.similarity.left, row.similarity.right)
        for row in reviews
        if row.verdict.label is not DuplicateLabel.DISTINCT
    )
    receipt = IdentityOverlapReceipt(
        inputs=reference,
        scope_sha256=canonical_sha256(inputs.scope.model_dump(mode="json")),
        producer_revision=inputs.producer_revision,
        producer_tree_sha=inputs.producer_tree_sha,
        survey=survey,
        completed_pairs=len(reviews),
        flagged_pairs=flagged,
        sample_size=SAMPLE_SIZE,
        cache_seconds=timings,
        pair_seconds=pair_timings,
        completed_at=datetime.now(UTC).isoformat(),
    )
    result = seal_json(str(StoragePath(attempt) / "receipt.json"), receipt.model_dump(mode="json"))
    seal_json(str(StoragePath(inputs.artifact_root) / RECEIPT_REFERENCE), result.model_dump(mode="json"))
    return result


def verified_refresh(scope: IdentityOverlapScope, root: str) -> tuple[ArtifactRef, list[DuplicateReview]]:
    """Reject partial or foreign refreshes before they can satisfy composition."""
    pointer = StoragePath(root) / RECEIPT_REFERENCE
    reference = ArtifactRef.model_validate_json(pointer.read_text())
    receipt = IdentityOverlapReceipt.model_validate(read_ref(reference))
    inputs = IdentityOverlapInputs.model_validate(read_ref(receipt.inputs))
    if inputs.scope != scope or receipt.scope_sha256 != canonical_sha256(scope.model_dump(mode="json")):
        raise ValueError("Refresh receipt belongs to another frozen pair scope")
    if (receipt.producer_revision, receipt.producer_tree_sha) != (inputs.producer_revision, inputs.producer_tree_sha):
        raise ValueError("Refresh receipt's executed producer does not match its inputs")
    if receipt.completed_pairs != len(scope.pairs) or receipt.sample_size != SAMPLE_SIZE:
        raise ValueError("Refresh receipt is partial or has unresolved overlap")
    document = read_ref(receipt.survey)
    fingerprints = {key: SourceFingerprint.model_validate(value) for key, value in document["fingerprints"].items()}
    if fingerprints != scope.fingerprints:
        raise ValueError("Refresh survey fingerprints differ from the frozen populations")
    reviews = [DuplicateReview.model_validate(value) for value in document["reviews"]]
    _verify_reviews(scope, reviews)
    flagged = tuple(
        (row.similarity.left, row.similarity.right)
        for row in reviews
        if row.verdict.label is not DuplicateLabel.DISTINCT
    )
    if receipt.flagged_pairs != flagged:
        raise ValueError("Refresh overlap summary differs from its measurements")
    return receipt.survey, reviews
