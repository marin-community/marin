# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Refresh one source's fingerprint index entry after a declaration-only drift.

The published fingerprint binds its population content (minhash, instruction,
reference and test hashes, counts) to the declaration's task-input projection.
A declaration whose served projection drifts — an actor-census binding that
unbound, a converter version that moved — leaves the index entry stale, and the
source-overlap CI refuses every landing that touches the source. This tool
restages the compare-and-swap that rebinds one source's entry to its CURRENT
declaration projection while carrying the SAME published survey artifact
forward: the population content is untouched, so no re-fingerprinting runs. A
concurrent qualification landing either rebases cleanly or refuses the stale
selection, exactly as for qualification landings.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.ingest_stages.registry_update import (
    FINGERPRINT_POINTER,
    LOCATOR_POINTER,
    RegistryPointers,
    optional_dedup_pointer_file,
    publish_update,
    read_fingerprints,
    stage_update,
)
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.source_duplicate_ci import (
    FingerprintReference,
    fingerprint_input,
    source_declarations,
)
from experiments.post_training.task_curation.source_population_cache import PopulationLocations
from infra.marina.apps.rl_data_catalog.server.source_identity import original_source_id

PROPOSAL_DIRECTORY = Path("experiments/post_training/task_curation/ingest_stages/landing_proposals")


class RefreshPlan(BaseModel):
    """The staged compare-and-swap for one source's refreshed fingerprint entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    previous_input_sha256: str
    refreshed_input_sha256: str
    survey_uri: str
    survey_sha256: str


class RefreshPlanBundle(BaseModel):
    """One compare-and-swap covering every refreshed source's entries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plans: tuple[RefreshPlan, ...]


def _survey_path(reference: FingerprintReference) -> str:
    """The survey object's path inside the registry archive, from its artifact URI."""
    path = Path(reference.uri).as_posix().lstrip("/")
    marker = "registry-objects/"
    if marker not in path:
        raise ValueError(f"fingerprint artifact is not a registry object: {reference.uri}")
    return path[path.index(marker) :]


def on_disk_pointers(checkout: Path) -> RegistryPointers:
    """The working tree's selected pointers: HEAD's, or an earlier staged refresh's.

    Chained refreshes build on the working tree's already-staged selection; the
    compare-and-swap validates them together at landing time.
    """
    return RegistryPointers(
        fingerprints=RegistryReference.model_validate_json((checkout / FINGERPRINT_POINTER).read_bytes()),
        locators=RegistryReference.model_validate_json((checkout / LOCATOR_POINTER).read_bytes()),
        dedup=optional_dedup_pointer_file(checkout),
    )


def refresh_plan(source_id: str, checkout: Path) -> RefreshPlan:
    """Bind the current declaration projection to the published survey artifact."""
    pointers = on_disk_pointers(checkout)
    reference = read_fingerprints(pointers.fingerprints)[source_id]
    declaration = source_declarations(checkout)[source_id]
    projection = canonical_sha256(fingerprint_input(declaration).model_dump(mode="json"))
    if reference.input_sha256 == projection:
        raise ValueError(f"fingerprint input is current: {source_id}")
    # The survey artifact carries forward byte-identically: the fingerprint
    # content describes the population, which did not change.
    survey = read_ref(ArtifactRef(uri=reference.uri, sha256=reference.sha256))
    fingerprints = survey.get("fingerprints", {})
    # Surveys publish fingerprints under historical IDs ("Task Trove:…") while the
    # index keys canonically ("TaskTrove:…"); accept either spelling.
    if source_id not in fingerprints and original_source_id(source_id) not in fingerprints:
        raise ValueError(f"published survey carries no fingerprint for {source_id}")
    return RefreshPlan(
        source_id=source_id,
        previous_input_sha256=reference.input_sha256,
        refreshed_input_sha256=projection,
        survey_uri=reference.uri,
        survey_sha256=reference.sha256,
    )


def refresh_fingerprints(source_ids: tuple[str, ...], checkout: Path, proposal: Path) -> dict:
    """Stage the compare-and-swap that rebinds the sources' fingerprint entries.

    One update carries every refreshed entry: chained single-source updates could
    never land, because each compare-and-swap validates against the tip's
    selection.
    """
    plans = tuple(refresh_plan(source_id, checkout) for source_id in source_ids)
    pointers = on_disk_pointers(checkout)
    index = read_fingerprints(pointers.fingerprints)
    fingerprints = {}
    for plan in plans:
        reference = index[plan.source_id]
        fingerprints[plan.source_id] = FingerprintReference(
            uri=reference.uri, sha256=reference.sha256, input_sha256=plan.refreshed_input_sha256
        )
    locations = PopulationLocations.model_validate(read_registry_document(pointers.locators))
    update = publish_update(
        pointers,
        fingerprints,
        locations,
        registry_head=_registry_head(pointers),
    )
    key = canonical_sha256(sorted(source_ids))[:16]
    registry_proposal = PROPOSAL_DIRECTORY / f"fingerprint-refresh-{key}.json"
    stage_update(checkout, update, registry_proposal)
    proposal.parent.mkdir(parents=True, exist_ok=True)
    proposal.write_text(RefreshPlanBundle(plans=plans).model_dump_json(indent=2) + "\n")
    return {
        "plans": [plan.model_dump(mode="json") for plan in plans],
        "registry_proposal": registry_proposal.as_posix(),
        "proposal": proposal.as_posix(),
    }


def _registry_head(pointers: RegistryPointers) -> str:
    return HfApi().repo_info(pointers.fingerprints.repo, repo_type="dataset").sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", action="append", required=True)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--proposal", type=Path, required=True)
    args = parser.parse_args()
    # The refresh reads the published survey artifact; standalone runs need the
    # CoreWeave credentials configured before any StoragePath opens (the landing
    # flow configures elsewhere — the CLI did not, and read_ref 403'd).
    configure_coreweave_s3()
    result = refresh_fingerprints(tuple(args.source_id), args.checkout, args.proposal)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
