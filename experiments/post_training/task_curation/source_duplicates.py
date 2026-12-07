# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fingerprint converted sources and run a bounded, advisory duplicate scan."""

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.source_fingerprints import DuplicateLabel, PairSimilarity, SourceFingerprint, SourceIdentitySurvey

from experiments.post_training.task_curation.backend_capabilities import converted_specs
from experiments.post_training.task_curation.catalog_identity import canonical_identity_survey
from experiments.post_training.task_curation.duplicate_review import review_pairs
from experiments.post_training.task_curation.reference_data import (
    DataReferenceIndex,
    commit_reference_documents,
    load_referenced_json,
)
from experiments.post_training.task_curation.source_fingerprints import (
    SourceStanding,
    candidate_pairs,
    duplicate_groups,
    fingerprint_source,
    pair_similarity,
)
from experiments.post_training.task_curation.source_population_cache import (
    PopulationLocations,
    cache_population,
    population_preflight,
    read_hash_population,
    read_locator_manifest,
)
from experiments.post_training.task_curation.task_neighbors import (
    SAMPLE_SIZE,
    SHINGLE_CACHE_BYTES,
    acknowledgement_key,
)
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id, canonical_source_map

logger = logging.getLogger(__name__)


def load_acknowledgements(path: Path) -> dict[str, str]:
    """Acknowledgements from a plain document or a committed reference pointer.

    The registry lives in a private Hugging Face dataset; the committed file pins its
    revision and every referenced file's SHA-256, and a plain document still works for
    local runs.
    """
    document = json.loads(path.read_text())
    try:
        DataReferenceIndex.model_validate(document)
    except ValidationError:
        return document
    resolved = load_referenced_json(path)
    merged: dict[str, str] = {}
    for entry in resolved.values():
        for key, value in entry.items():
            if key in merged:
                raise ValueError(f"Duplicate acknowledgement pair across referenced documents: {key}")
            merged[key] = value
    return merged


def publish_acknowledgements(
    pointer_path: Path,
    document: dict[str, str],
    *,
    message: str,
    revocations: set[str] | None = None,
) -> str:
    """Rewrite the referenced acknowledgements document and bump the committed pointer.

    A publish that would drop existing acknowledgement keys refuses: the registry is a
    waiver set whose entries outlive any one publish, and a wholesale replacement
    silently erases every other pair's recorded ruling (the 2026-11-30 structured_outputs
    incident). Removing keys requires naming them in ``revocations`` — an explicit
    revocation the caller owns and the message records — and the removed keys must exist
    in the current document, so a revocation never restyles as an accident.
    """
    try:
        current = load_acknowledgements(pointer_path)
    except ValidationError:
        # A freshly seeded pointer's referenced document is empty: nothing to drop yet.
        current = {}
    dropped = set(current) - set(document)
    unexpected = dropped - set(revocations or ())
    if unexpected:
        preview = ", ".join(sorted(unexpected)[:4])
        raise ValueError(
            "Acknowledgement publish would drop existing keys without revoking them "
            f"({len(dropped)} dropped, e.g. {preview}); pass the keys in `revocations` "
            "to remove them explicitly"
        )
    missing = set(revocations or ()) - set(current)
    if missing:
        raise ValueError(f"Revocation names keys the registry does not carry: {sorted(missing)[:4]}")
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    return commit_reference_documents(pointer_path, {"acknowledgements.json": payload.encode()}, message=message)


def fingerprint_manifest(manifest: dict) -> SourceIdentitySurvey:
    fingerprints: dict[str, SourceFingerprint | None] = canonical_source_map(dict.fromkeys(manifest["source_ids"]))
    for entry in manifest["inputs"]:
        source_id = canonical_source_id(entry["source_id"])
        if source_id not in fingerprints or fingerprints[source_id] is not None:
            raise ValueError(f"Unknown or duplicate fingerprint input: {source_id}")
        paths = [Path(path) for path in entry["paths"]]
        inputs = {}
        for path, uri in zip(paths, entry["input_uris"], strict=True):
            if not uri.startswith("s3://"):
                raise ValueError(f"Fingerprint input needs a durable storage URI: {uri}")
            with path.open("rb") as stream:
                inputs[uri] = hashlib.file_digest(stream, "sha256").hexdigest()
        fingerprint = fingerprint_source(converted_specs(paths, entry["column"]), inputs)
        if fingerprint.task_count != entry["expected_tasks"]:
            raise ValueError(f"Fingerprint does not cover the converted population: {source_id}")
        fingerprints[source_id] = fingerprint
        logger.info("Fingerprinted %s: %d tasks", source_id, fingerprint.task_count)
    return SourceIdentitySurvey(
        catalog_root=manifest["catalog_root"],
        snapshot_id=manifest["snapshot_id"],
        generated_at=datetime.now(UTC).isoformat(),
        fingerprints=fingerprints,
        reviews=[],
        groups=[],
        judge=None,
    )


def scan_pairs(survey: SourceIdentitySurvey, changed: set[str], top_k: int, labels: list[dict]) -> list[PairSimilarity]:
    fingerprints = {key: value for key, value in survey.fingerprints.items() if value is not None}
    pairs = candidate_pairs(fingerprints, changed, top_k)
    labelled = [
        pair_similarity(row["left"], fingerprints[row["left"]], row["right"], fingerprints[row["right"]])
        for row in labels
    ]
    return list({(pair.left, pair.right): pair for pair in [*labelled, *pairs]}.values())


def scan(
    survey: SourceIdentitySurvey,
    changed: set[str],
    top_k: int,
    population_paths: dict[str, Path],
    acknowledgements: dict[str, str],
    labels: list[dict],
    receipts: Path,
    sample_size: int = SAMPLE_SIZE,
    *,
    shingle_cache_bytes: int = SHINGLE_CACHE_BYTES,
    response_receipts: StoragePath | None = None,
) -> SourceIdentitySurvey:
    """Measure shortlisted pairs with a separate shingle cache budget per population."""
    fingerprints = {key: value for key, value in survey.fingerprints.items() if value is not None}
    ordered = scan_pairs(survey, changed, top_k, labels)
    expected = {(row["left"], row["right"]): DuplicateLabel(row["expected"]) for row in labels}
    keys = {
        (pair.left, pair.right): acknowledgement_key(
            pair.left, fingerprints[pair.left], pair.right, fingerprints[pair.right]
        )
        for pair in ordered
    }
    reviews = []
    responses = response_receipts or StoragePath(str(receipts.with_suffix(".neighbors")))
    populations = {}
    with receipts.open("w") as output:
        for pair in ordered:
            for source_id in tuple(populations):
                if source_id not in (pair.left, pair.right):
                    del populations[source_id]
            for source_id in (pair.left, pair.right):
                if source_id not in populations:
                    populations[source_id] = read_hash_population(
                        population_paths[source_id],
                        fingerprints[source_id].inputs,
                        shingle_cache_bytes=shingle_cache_bytes,
                    )
            for review in review_pairs(
                [pair], populations, acknowledgements, responses, sample_size, acknowledgement_keys=keys
            ):
                reviews.append(review)
                output.write(review.model_dump_json() + "\n")
                output.flush()
                logger.info("Pair %s / %s: %s", pair.left, pair.right, review.verdict.label)
                label = expected.get((pair.left, pair.right))
                if label is not None and label != review.verdict.label:
                    raise ValueError(f"Labelled duplicate control disagrees: {pair.left} / {pair.right}")

    return survey.model_copy(
        update={
            "generated_at": datetime.now(UTC).isoformat(),
            "reviews": reviews,
            "groups": duplicate_groups(
                reviews,
                {
                    key: SourceStanding(value.task_count)
                    for key, value in survey.fingerprints.items()
                    if value is not None
                },
            ),
            "judge": None,
        }
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fingerprint = commands.add_parser("fingerprint")
    fingerprint.add_argument("--manifest", type=Path, required=True)
    fingerprint.add_argument("--output", type=Path, required=True)
    review = commands.add_parser("scan")
    review.add_argument("--fingerprints", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--changed-source", action="append", default=[])
    review.add_argument("--changed-sources", type=Path)
    review.add_argument("--top-k", type=int, required=True)
    review.add_argument(
        "--manifest", type=Path, help="Local complete-population inputs; otherwise use pinned S3 fingerprint inputs"
    )
    review.add_argument("--cache-dir", type=Path, default=Path("/tmp/source-overlap-populations"))
    review.add_argument(
        "--population-locators",
        type=Path,
        default=Path("experiments/post_training/task_curation/source_population_locators.json"),
    )
    review.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    review.add_argument("--shingle-cache-bytes", type=int, default=SHINGLE_CACHE_BYTES)
    review.add_argument("--labels", type=Path)
    review.add_argument("--acknowledgements", type=Path)
    review.add_argument("--require-acknowledged", action="store_true")
    args = parser.parse_args()
    if args.command == "fingerprint":
        result = fingerprint_manifest(json.loads(args.manifest.read_text()))
    else:
        if args.top_k <= 0:
            raise ValueError("Candidate count must be positive")
        if args.shingle_cache_bytes < 0:
            raise ValueError("Shingle cache size must be nonnegative")
        source = canonical_identity_survey(json.loads(args.fingerprints.read_text()))
        acknowledgements = load_acknowledgements(args.acknowledgements) if args.acknowledgements else {}
        labels = json.loads(args.labels.read_text()) if args.labels else []
        changed = set(args.changed_source)
        if args.changed_sources:
            changed.update(json.loads(args.changed_sources.read_text()))
        needed = {key for pair in scan_pairs(source, changed, args.top_k, labels) for key in (pair.left, pair.right)}
        local_paths = {}
        if args.manifest:
            manifest = json.loads(args.manifest.read_text())
            for entry in manifest["inputs"]:
                local_paths.update(dict(zip(entry["input_uris"], entry["paths"], strict=True)))
        locations = (
            read_locator_manifest(args.population_locators) if args.population_locators else PopulationLocations()
        )
        # Reject missing or out-of-region population locators before any caching starts:
        # a late failure would surface only after minutes of population downloads.
        population_preflight(source, locations, source_bucket="marin-us-east-02a")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        population_paths = {}
        for source_id in needed:
            fingerprint = source.fingerprints[source_id]
            if fingerprint is None:
                raise ValueError(f"Population has no fingerprint: {source_id}")
            population_paths[source_id] = cache_population(
                source_id, fingerprint, args.cache_dir, locations, local_paths, source_bucket="marin-us-east-02a"
            )
        result = scan(
            source,
            changed,
            args.top_k,
            population_paths,
            acknowledgements,
            labels,
            args.output.with_suffix(".receipts.jsonl"),
            args.sample_size,
            shingle_cache_bytes=args.shingle_cache_bytes,
        )
    args.output.write_text(result.model_dump_json(indent=2) + "\n")
    if args.command == "scan" and args.require_acknowledged:
        unresolved = [
            row for row in result.reviews if row.verdict.label != DuplicateLabel.DISTINCT and not row.acknowledgement
        ]
        if unresolved:
            raise ValueError(f"Resolve or acknowledge {len(unresolved)} source-overlap flags before admission")


if __name__ == "__main__":
    main()
