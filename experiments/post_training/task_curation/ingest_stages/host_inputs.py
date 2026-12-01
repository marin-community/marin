# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture small authoritative metadata before claiming or staging a source."""

import hashlib
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlunsplit

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.secrets import resolve_secret_spec
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.backend_census_manifest import seal_manifest
from experiments.post_training.task_curation.ingest_stages.candidate_platform import (
    CandidatePlatformRefused,
    verify_candidate_platform,
)
from experiments.post_training.task_curation.ingest_stages.converter_binding import TASK_SPEC_COLUMN
from experiments.post_training.task_curation.ingest_stages.eligibility import require_starting_state
from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    ROW_LOCATOR_COLUMN,
    SERVED_ROWS_DOCUMENT,
    TASK_COLUMN,
)
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestConfig, IngestMode
from experiments.post_training.task_curation.ingest_stages.licensing import capture_license_context
from experiments.post_training.task_curation.ingest_stages.queue import (
    QueueClaim,
    QueueSelection,
    claimed_row,
    select_queue,
)
from experiments.post_training.task_curation.ingest_stages.registry_update import pointers_at_revision
from experiments.post_training.task_curation.license_binding import LICENSE_RECEIPT_INDEX
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef

GHCR_PULL_DOCKER_CONFIG_SPEC = (
    "gcp-secret://projects/hai-gcp-models/secrets/GHCR_READ_PULL_DOCKER_CONFIG/versions/latest"
)
"""The pull-side dockercfg the candidate platform gate probes authenticate with."""


EXPORT_STATE = """import json
from experiments.post_training.task_curation.sources import all_sources, pending_measurement_sources
from experiments.post_training.task_curation.exclusion_registry import manual_exclusion_claims
from experiments.post_training.task_curation.metadata_exclusions import METADATA_EXCLUSIONS
sources = list(all_sources().values())
catalog = {s.info.id: s.declaration.model_dump(mode='json') for s in sources}
starting = {
    s.info.id: {
        **catalog[s.info.id],
        'dataset_url': s.dataset.url if s.dataset else None,
        'data_restriction': s.info.data_restriction.value,
    }
    for s in sources
}
for source in pending_measurement_sources():
    source_id = source.info.id
    if source_id in starting:
        continue
    dataset = source.dataset
    claims = manual_exclusion_claims(source_id)
    starting[source_id] = dict(id=source_id, status='Excluded' if claims else 'Pending',
        dataset_id=dataset.name if dataset else None, dataset_revision=dataset.revision if dataset else None,
        dataset_url=dataset.url if dataset else None,
        exclusion_claims=[c.model_dump(mode='json') for c in claims],
        upstream_name=source.info.upstream_name, build_path=source.info.build_path,
        family=source.info.family, tags=list(source.info.tags), notes=source.info.notes,
        data_restriction=source.info.data_restriction.value)
for row in METADATA_EXCLUSIONS:
    if row.id in starting:
        continue
    starting[row.id] = dict(id=row.id, status='Excluded', dataset_id=row.dataset_id,
        dataset_revision=row.dataset_revision, dataset_url=row.upstream_url,
        exclusion_claims=[c.model_dump(mode='json') for c in row.claims],
        upstream_name=row.upstream_dataset, build_path='metadata_exclusions', family=row.origin,
        tags=[], notes=row.notes)
from experiments.post_training.task_curation.derived_status import ProjectionUnavailableError, apply_derived_status
from pathlib import Path as _Path
documents = {}
for qpath in _Path('experiments/post_training/task_curation/datasets').glob('*/qualification.json'):
    document = json.loads(qpath.read_text())
    sid = document.get('source_id')
    if sid:
        documents[sid] = document
# The derived-status rule (demote-only): an Available declaration whose locally checkable
# registry projection fails guard_available reads Pending with the typed claims. Sources
# without a local registry document are unverifiable offline and pass through unchanged —
# their demotion belongs to the DB boundary or the reconciliation, never to a guess.
starting = apply_derived_status(starting, documents)
print(json.dumps(dict(catalog=catalog, starting=starting), sort_keys=True))
"""


def catalog_snapshot(repo_root: Path) -> dict:
    paths = [repo_root, *sorted(repo_root.glob("lib/*/src")), repo_root / "infra/marina/src"]
    result = subprocess.check_output(
        [sys.executable, "-c", EXPORT_STATE],
        cwd=repo_root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))},
        text=True,
    )
    return json.loads(result)


def candidate_platform_gate(policy: IngestConfig) -> dict[str, list[str]]:
    """Refuse a candidate whose claimed rows' pinned images lack the consumer platform.

    The claimed rows come from the converter's ``IMPROVE_ROW_CLAIMS`` resolved against the
    candidate release's own rows (the config's upstream pin); their pinned image digests
    must run on the consumer platform — the Daytona x86_64 pool — or the candidate fails
    here, in seconds, before any queue claim or payload transfer.
    """
    module = importlib.import_module(policy.converter_module)
    claims = getattr(module, "IMPROVE_ROW_CLAIMS", None)
    if not isinstance(claims, Mapping):
        raise ValueError("the candidate platform gate requires the converter's IMPROVE_ROW_CLAIMS")
    rows: dict[str, dict] | None = None
    claimed_images: list[str] = []
    for identities in claims.values():
        for identity in identities:
            if rows is None:
                # The claimed-rows index is dead work for a zero-claim class (the
                # binding reconciliation claims no rows), and not every release
                # parquet carries the id column the claimed path keys by.
                local = hf_hub_download(
                    policy.upstream.repository,
                    policy.upstream.path,
                    revision=policy.upstream.revision,
                    repo_type="dataset",
                )
                rows = {record["id"]: record for record in pq.read_table(local).to_pylist()}
            record = rows.get(identity)
            if record is None:
                raise ValueError(f"the claimed row {identity} is absent from the candidate release")
            document = (
                json.loads(record[TASK_SPEC_COLUMN])
                if isinstance(record[TASK_SPEC_COLUMN], str)
                else record[TASK_SPEC_COLUMN]
            )
            # Every environment the row pins must run on the consumer platform: the actor
            # environment AND the grader's (the v5 first cut measured the gap — the actor
            # images were merged manifest lists while the grader environment kept the
            # parent's arm64-only digests, and the collect-grader controls refused the
            # mismatch at the machine check).
            environments = [
                document.get("environment_requirements") or {},
                (document.get("grader") or {}).get("environment") or {},
            ]
            for environment in environments:
                image = environment.get("docker_image")
                if image:
                    claimed_images.append(image)
    try:
        docker_config = resolve_secret_spec(GHCR_PULL_DOCKER_CONFIG_SPEC).value.encode()
    except Exception as error:
        raise CandidatePlatformRefused(
            f"CANDIDATE_PLATFORM_REFUSED: the pull dockercfg is unavailable ({error}); the "
            "candidate's pinned images cannot be platform-verified"
        ) from error
    return verify_candidate_platform(claimed_images, docker_config=docker_config)


def served_release_document(declaration: dict) -> dict:
    """The served pin's rows as the sealed served-release document (DESIGN section 4.1).

    The served declaration's own dataset pin is the served release: its ``tasks.parquet``
    rows carry the served-pin positional locators (the locators the ruled-exclusion
    document binds) beside their TaskSpec documents. The improve diff, the backend branch
    and the per-row carry all consume this artifact.
    """
    local = hf_hub_download(
        declaration["dataset_id"],
        "tasks.parquet",
        revision=declaration["dataset_revision"],
        repo_type="dataset",
    )
    rows = [
        {
            ROW_LOCATOR_COLUMN: f"tasks.parquet:{index}",
            TASK_COLUMN: (
                json.loads(record["task_spec"]) if isinstance(record["task_spec"], str) else record["task_spec"]
            ),
        }
        for index, record in enumerate(pq.read_table(local).to_pylist())
    ]
    return {SERVED_ROWS_DOCUMENT: rows}


def metadata_inputs(policy: IngestConfig, repo_root: Path, queue: Path, output: Path) -> dict[str, ArtifactRef]:
    """Check eligibility before queue mutation, issue comments or any payload transfer."""
    state = catalog_snapshot(repo_root)
    documents: dict[str, dict] = {}
    if policy.mode is IngestMode.IMPROVE:
        declaration = state["starting"][policy.source_id]
        documents["served-release"] = served_release_document(declaration)
        # The candidate platform gate: the claimed rows' pinned images must run where the
        # consumers run (the Daytona x86_64 pool) — the RST improve's measured finding
        # (2026-11-30) was an arm64-only candidate discovered hours into the prepare.
        candidate_platform_gate(policy)
    require_starting_state(policy, state["starting"])
    if policy.mode is IngestMode.INGEST:
        selection = select_queue(queue.read_bytes(), policy)
    else:
        declaration = state["starting"][policy.source_id]
        if policy.mode is IngestMode.IMPROVE:
            # The improve work claim names the release the improvement answers to (the
            # candidate pin, or the served pin for a binding reconciliation): the claim
            # re-validation runs select_queue against the configured upstream, so the row
            # must carry the upstream's HF tree link, not the declaration's. Assembled
            # from parts: the stage-source guard refuses scheme-bearing literals.
            assert policy.improvement is not None
            url = urlunsplit(
                (
                    "https",
                    "huggingface.co",
                    f"/datasets/{policy.upstream.repository}/tree/{policy.upstream.revision}" f"/{policy.upstream.path}",
                    "",
                    "",
                )
            )
            label = "Improve " + "+".join(change.value for change in policy.improvement.changes)
        elif policy.mode is IngestMode.CONTINUE:
            # The continue work claim names the declared pin the continuation continues:
            # the claim re-validation runs select_queue against the configured upstream,
            # so the row must carry the upstream's HF tree link. The declaration-derived
            # claim carries no queue row and no requester issue.
            url = urlunsplit(
                (
                    "https",
                    "huggingface.co",
                    f"/datasets/{policy.upstream.repository}/tree/{policy.upstream.revision}" f"/{policy.upstream.path}",
                    "",
                    "",
                )
            )
            label = "Pending continuation"
        else:
            url = declaration["dataset_url"]
            label = "Excluded repair"
        row = f"| {policy.source_id} | {url} | {label} |"
        selection = QueueSelection(
            source_id=policy.source_id,
            policy_sha256=policy.digest(),
            queue_sha256=canonical_sha256(declaration),
            row=row,
            requester_issue=None,
        )
    queue_claim = QueueClaim(
        selection=selection,
        claimed_row_sha256=hashlib.sha256(claimed_row(selection).encode()).hexdigest(),
    )
    documents.update(
        {
            "catalog-declarations": state["catalog"],
            "starting-declarations": state["starting"],
            "queue-claim": queue_claim.model_dump(mode="json"),
            "license-context": (
                capture_license_context(policy, repo_root / LICENSE_RECEIPT_INDEX.relative_to(repo_root)).model_dump(
                    mode="json"
                )
            ),
            "registry-pointers": pointers_at_revision(repo_root, "HEAD").model_dump(mode="json"),
        }
    )
    return {name: seal_manifest(document, str(output / f"{name}.json")) for name, document in documents.items()}
