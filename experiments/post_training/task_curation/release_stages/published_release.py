# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify a verified public cut independently of in-flight catalog selections."""

import hashlib
import json
import sys
from dataclasses import dataclass
from typing import Literal

from finestore.rl.lifecycle import LifecycleInventory, LifecycleRow
from finestore.rl.status_taxonomy import evidence_backing_findings
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.catalog_identity import (
    backend_survey_payload,
    canonical_backend_survey,
    canonical_identity_survey,
    identity_survey_payload,
    verify_population_coverage,
)
from experiments.post_training.task_curation.release_stages.exposure_probe import exposure_lists, seal, seal_bytes
from experiments.post_training.task_curation.release_stages.history_staging import Query
from experiments.post_training.task_curation.release_stages.live_applet import live_applet
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from infra.marina.apps.rl_data_catalog.load import ensure_tables
from infra.marina.apps.rl_data_catalog.server.lifecycle import LIFECYCLE_SELECT


class CanonicalEvidence(BaseModel):
    """Private canonical inputs; public redactions cannot replace these bindings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    declarations: ArtifactRef
    census: ArtifactRef
    source_counts: ArtifactRef
    identity: ArtifactRef
    backend: ArtifactRef
    composed_release: ArtifactRef
    composed_coverage: ArtifactRef
    lifecycle: ArtifactRef | None = None
    legacy_intake: ArtifactRef | None = None


class PublicationChecks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    preflight: ArtifactRef
    hosted: ArtifactRef
    strict_after: ArtifactRef
    postpublish: ArtifactRef
    exposure: ArtifactRef


class PublicLocation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    root: str
    revision: int
    applet_id: str


class PublicEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    location: PublicLocation
    provenance: ArtifactRef
    projection: Literal["private-and-license-content-withheld"] = "private-and-license-content-withheld"


class FrozenPriorPublication(BaseModel):
    """Exact predecessor evidence carried by plans predating publication pins."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release_id: str
    catalog_load_id: str
    curriculum_load_id: str
    catalog_root: str
    declarations: ArtifactRef
    identity: ArtifactRef
    backend: ArtifactRef
    composed_release: ArtifactRef
    composed_coverage: ArtifactRef
    source_counts: ArtifactRef


class PublishedRelease(BaseModel):
    """Catalog loads are import provenance, not admitted payload membership."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-published-release-v1"] = "atlas-published-release-v1"
    release_id: str
    source_revision: str
    code_revision: str
    catalog_load_id: str
    catalog_root: str
    curriculum_load_id: str
    snapshot_id: str
    lifecycle_schema_version: Literal[0, 1]
    canonical: CanonicalEvidence
    public: PublicEvidence
    checks: PublicationChecks
    package: ArtifactRef
    published_at: str

    def prior_pins(self) -> dict[str, ArtifactRef]:
        return {
            name: ref for name in type(self.canonical).model_fields if (ref := getattr(self.canonical, name)) is not None
        }


@dataclass(frozen=True)
class PublishedReleaseInputs:
    release_id: str
    source_revision: str
    snapshot_id: str
    catalog_root: str
    lifecycle_schema_version: Literal[0, 1]
    canonical: CanonicalEvidence
    public: PublicLocation
    checks: PublicationChecks
    package: ArtifactRef
    output_root: str
    service_url: str
    prior_published: ArtifactRef | None = None
    frozen_prior: FrozenPriorPublication | None = None


@dataclass(frozen=True)
class PublishedCut:
    reference: ArtifactRef
    release: PublishedRelease


def prior_publication(inputs: PublishedReleaseInputs, query: Query) -> PublishedCut | None:
    """Resolve an immutable predecessor; never adopt a mutable current pointer."""
    if inputs.prior_published is not None:
        if inputs.frozen_prior is not None:
            raise ValueError("Publication requires one predecessor authority")
        return PublishedCut(inputs.prior_published, PublishedRelease.model_validate(read_ref(inputs.prior_published)))
    frozen = inputs.frozen_prior
    if frozen is None:
        return None
    rows = query(
        "SELECT manifest_sha256,manifest_ref,catalog_load_id,curriculum_load_id FROM atlas_published_releases "
        "WHERE applet_id=:applet AND revision=:revision",
        {"applet": inputs.public.applet_id, "revision": inputs.public.revision - 1},
    )["rows"]
    if len(rows) != 1:
        raise ValueError("Frozen prior requires one immutable predecessor publication")
    row = rows[0]
    reference = ArtifactRef.model_validate(row["manifest_ref"])
    prior = PublishedRelease.model_validate(read_ref(reference))
    identity = canonical_identity_survey(read_ref(frozen.identity))
    backend = canonical_backend_survey(read_ref(frozen.backend))
    if (
        reference.sha256 != row["manifest_sha256"]
        or prior.public.location.applet_id != inputs.public.applet_id
        or prior.public.location.revision != inputs.public.revision - 1
        or prior.release_id != frozen.release_id
        or prior.catalog_load_id != frozen.catalog_load_id
        or row["catalog_load_id"] != frozen.catalog_load_id
        or prior.curriculum_load_id != frozen.curriculum_load_id
        or row["curriculum_load_id"] != frozen.curriculum_load_id
        or prior.catalog_root != frozen.catalog_root
        or identity.catalog_root != frozen.catalog_root
        or backend.catalog_root != frozen.catalog_root
        or identity.snapshot_id != prior.snapshot_id
        or backend.snapshot_id != prior.snapshot_id
        or any(
            getattr(prior.canonical, name) != getattr(frozen, name)
            for name in ("declarations", "identity", "backend", "composed_release", "composed_coverage", "source_counts")
        )
    ):
        raise ValueError("Immutable predecessor differs from the frozen prior evidence")
    return PublishedCut(reference, prior)


def read_current_publication(query: Query, applet_id: str) -> PublishedCut:
    """Resolve the selected immutable publication, independently of staging pointers."""
    rows = query(
        "SELECT p.manifest_sha256,p.manifest_ref,p.catalog_load_id,p.curriculum_load_id,p.revision "
        "FROM atlas_publication_current c JOIN atlas_published_releases p USING(manifest_sha256) "
        "WHERE c.applet_id=:applet AND p.applet_id=:applet",
        {"applet": applet_id},
    )["rows"]
    if len(rows) != 1:
        raise ValueError("No unique verified publication is selected; record the verified release through atlas-release")
    row = rows[0]
    reference = ArtifactRef.model_validate(row["manifest_ref"])
    release = PublishedRelease.model_validate(read_ref(reference))
    if (
        reference.sha256 != row["manifest_sha256"]
        or release.public.location.applet_id != applet_id
        or release.public.location.revision != row["revision"]
        or release.catalog_load_id != row["catalog_load_id"]
        or release.curriculum_load_id != row["curriculum_load_id"]
    ):
        raise ValueError("Selected publication metadata differs from its immutable manifest")
    return PublishedCut(reference=reference, release=release)


def checker_document(ref: ArtifactRef, phase: str, inputs: PublishedReleaseInputs) -> dict:
    wrapper = read_ref(ref)
    if (
        wrapper.get("phase") != phase
        or wrapper.get("release_id") != inputs.release_id
        or wrapper.get("passed") is not True
        or wrapper.get("source_revision") != inputs.source_revision
        or wrapper.get("dry_run") is not False
    ):
        raise ValueError(f"Published release requires a passing, bound {phase} receipt")
    checker = read_ref(ArtifactRef.model_validate(wrapper["checker_receipt"]))
    if (
        checker.get("passed") is not True
        or checker.get("phase") != phase
        or checker.get("target", {}).get("id") != inputs.public.applet_id
    ):
        raise ValueError(f"Published release {phase} checker receipt did not pass")
    if phase != "preflight" and checker.get("revision") != inputs.public.revision:
        raise ValueError(f"Published release {phase} checker targeted another revision")
    return checker


@dataclass(frozen=True)
class SelectedLoads:
    catalog_load_id: str
    curriculum_load_id: str
    snapshot_id: str


def selected_loads(checker: dict) -> SelectedLoads:
    observed = checker["evidence_after"]
    catalog = observed["selected"]
    curriculum = [row for row in observed["curriculum"] if row["name"] == "latest"]
    if len(curriculum) != 1:
        raise ValueError("Published release requires one actual selected curriculum load")
    return SelectedLoads(catalog["load_id"], curriculum[0]["load_id"], catalog["snapshot_id"])


def verify_attribution_checks(
    exposure: dict, declarations: dict[str, dict], lifecycle: tuple[LifecycleRow, ...] | None
) -> None:
    """Require conclusive checks for every applicable or historical display decision."""
    approvals = exposure.get("public_display_approvals")
    if not isinstance(approvals, list) or any(row.get("status") != "verified" for row in approvals):
        raise ValueError("Published release requires every attribution browser check to be verified")
    if lifecycle is None:
        if not approvals:
            raise ValueError("Published release requires every attribution browser check to be verified")
        return
    expected = exposure_lists(declarations, lifecycle=lifecycle)
    if (
        exposure.get("publication_decision_ids") != list(expected.publication_decision_ids)
        or exposure.get("non_payload_sources") != list(expected.non_payload_sources)
        or {row["source_id"] for row in approvals} != {row["source_id"] for row in expected.publication_grants}
        or len(approvals) != len(expected.publication_grants)
        or exposure.get("inapplicable_publication_grants")
        != [{**row, "status": "verified-not-applicable"} for row in expected.inapplicable_publication_grants]
    ):
        raise ValueError("Published release attribution checks do not account for every frozen display decision")
    checked = {row["source_id"] for row in exposure.get("content_route_checks", [])}
    if checked != set(expected.withheld_sources) or exposure.get("withheld_sources") != len(expected.withheld_sources):
        raise ValueError("Published release exposure checks do not cover every frozen withheld source")


def verified_publication(inputs: PublishedReleaseInputs) -> PublishedRelease:
    """Derive actual load IDs from passed readbacks, never proposed plan targets."""
    canonical = {
        name: read_ref(ref)
        for name in type(inputs.canonical).model_fields
        if (ref := getattr(inputs.canonical, name)) is not None
    }
    if inputs.lifecycle_schema_version == 1 and inputs.canonical.lifecycle is None:
        raise ValueError("Published lifecycle schema requires its complete immutable inventory")
    declarations = canonical["declarations"]
    census = canonical["census"]
    if census["sources"] != len(declarations) or {row["source_id"] for row in census["results"]} != set(declarations):
        raise ValueError("Published release requires the full declaration census")
    if {row["id"] for row in canonical["composed_release"]["inventory"]} != set(declarations):
        raise ValueError("Published curriculum inventory differs from the full catalog cut")
    release, coverage = canonical["composed_release"], canonical["composed_coverage"]
    if coverage["alignment_release_id"] != release["release_id"] or coverage["task_count"] != release["task_count"]:
        raise ValueError("Published curriculum coverage does not bind the release")
    counts = {row["source_id"]: row for row in canonical["source_counts"]["sources"]}
    measured = {row["source_id"] for row in census["results"] if row.get("inventory") is not None}
    if set(counts) != measured or any(
        counts[source_id]["input"] != declarations[source_id].get("actor_census_input") for source_id in counts
    ):
        raise ValueError("Published source counts do not cover the full measured current-input census")
    package = read_ref(inputs.package)
    if (
        package["release_id"] != inputs.release_id
        or package["source_revision"] != inputs.source_revision
        or ArtifactRef.model_validate(package["census"]) != inputs.canonical.census
    ):
        raise ValueError("Published package does not bind the full frozen census")
    if ArtifactRef.model_validate(package["source_counts"]) != inputs.canonical.source_counts:
        raise ValueError("Published package and canonical source counts differ")
    preflight = checker_document(inputs.checks.preflight, "preflight", inputs)
    hosted = checker_document(inputs.checks.hosted, "hosted", inputs)
    if (
        hosted["browser"]["scope"] != "full"
        or hosted["browser"]["errors"]
        or hosted["browser"]["readability"]["violations"]
    ):
        raise ValueError("Published release requires the successful full hosted browser sweep")
    postpublish = checker_document(inputs.checks.postpublish, "postpublish", inputs)
    loads = selected_loads(postpublish)
    if loads != selected_loads(hosted) or loads.snapshot_id != inputs.snapshot_id:
        raise ValueError("Published load readbacks disagree with each other or the frozen snapshot")
    strict = read_ref(inputs.checks.strict_after)
    if (
        strict.get("release_id") != inputs.release_id
        or strict.get("source_revision") != inputs.source_revision
        or strict.get("phase") != "after"
        or strict.get("mismatches") != {}
        or strict.get("dry_run") is not False
    ):
        raise ValueError("Published release requires the successful after-publication strict audit")
    exposure = read_ref(inputs.checks.exposure)
    if (
        exposure.get("status") != "PASS"
        or exposure.get("anonymous") is not True
        or exposure.get("revision") != inputs.public.revision
        or exposure.get("root") != inputs.public.root
    ):
        raise ValueError("Published release requires the matching anonymous exposure receipt")
    lifecycle = LifecycleInventory.model_validate(canonical["lifecycle"]).sources if "lifecycle" in canonical else None
    verify_attribution_checks(exposure, declarations, lifecycle)
    # Hosted/postpublish verify this package against the preflight baseline;
    # their own package field is null because they do not rebuild the app.
    provenance = preflight["package"]
    if provenance.get("source_revision") != package["code_revision"]:
        raise ValueError("Public redacted package provenance differs from the deployed code revision")
    public_bytes = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()
    public_ref = ArtifactRef(
        uri=f"{inputs.output_root}/public-provenance.json", sha256=hashlib.sha256(public_bytes).hexdigest()
    )
    canonical_refs = inputs.canonical
    if "legacy_intake" in canonical:
        legacy_bytes = (json.dumps(canonical["legacy_intake"], indent=2, sort_keys=True) + "\n").encode()
        legacy_ref = ArtifactRef(
            uri=f"{inputs.output_root}/legacy-intake.json", sha256=hashlib.sha256(legacy_bytes).hexdigest()
        )
        canonical_refs = canonical_refs.model_copy(update={"legacy_intake": legacy_ref})
    return PublishedRelease(
        release_id=inputs.release_id,
        source_revision=inputs.source_revision,
        code_revision=package["code_revision"],
        catalog_load_id=loads.catalog_load_id,
        catalog_root=inputs.catalog_root,
        curriculum_load_id=loads.curriculum_load_id,
        snapshot_id=loads.snapshot_id,
        lifecycle_schema_version=inputs.lifecycle_schema_version,
        canonical=canonical_refs,
        public=PublicEvidence(location=inputs.public, provenance=public_ref),
        checks=inputs.checks,
        package=ArtifactRef(uri=f"{inputs.output_root}/package-receipt.json", sha256=inputs.package.sha256),
        published_at=exposure["sealed_at"],
    )


def _published_lifecycle_rows(published: PublishedRelease) -> tuple[dict, list[str]]:
    """The published lifecycle inventory's rows and its unbacked-evidence findings.

    A published cut is immutable history: it may predate the evidence invariant
    and can never be rewritten into compliance. The integrity comparison below
    still runs over its rows; the evidence drift it carries is reported as
    findings for the next cut to clear rather than raised here — a raise would
    deadlock every landing against the currently published load until a new
    cut publishes, and a new cut can only publish through a landing.
    """
    assert published.canonical.lifecycle is not None
    document = read_ref(published.canonical.lifecycle)
    findings: list[str] = []
    sources = document.get("sources") or []
    for index, row in enumerate(sources):
        claims = list(row.get("exclusion_claims") or []) + list(row.get("pending_claims") or [])
        for finding in evidence_backing_findings(row.get("id") or f"row {index}", claims):
            findings.append(f"published lifecycle {finding}")
    return document, findings


def verify_lifecycle_inventory(published: PublishedRelease, query: Query) -> list[str]:
    """Verify the published lifecycle rows and count provenance without moving selection."""
    if published.lifecycle_schema_version == 1:
        document, findings = _published_lifecycle_rows(published)
        lifecycle = query(LIFECYCLE_SELECT, {"load_id": published.catalog_load_id})["rows"][0]
        provenance = query(
            "SELECT input_sha256 FROM atlas_lifecycle_loads WHERE load_id=:load_id",
            {"load_id": published.catalog_load_id},
        )["rows"]
        if document["load_id"] != published.catalog_load_id or provenance != [
            {"input_sha256": document["input_sha256"]}
        ]:
            raise ValueError("Published lifecycle inventory belongs to another catalog import")
        observed = lifecycle["sources"]
        if observed != document["sources"]:
            raise ValueError("Published lifecycle rows or counts differ from the immutable inventory")
        return findings
    return []


def run_published_release(inputs: PublishedReleaseInputs, *, dry_run: bool, query: Query) -> dict:
    """Seal and select only a fully verified publication; dry runs are read-only."""
    published = verified_publication(inputs)
    live = live_applet(inputs.service_url, inputs.public.applet_id)
    if live.version != inputs.public.revision or live.mode != "public":
        raise ValueError("Verified publication is no longer the applet's live public revision")
    predecessor = prior_publication(inputs, query)
    if predecessor is not None:
        prior = predecessor.release
        if (
            prior.public.location.applet_id != published.public.location.applet_id
            or prior.public.location.revision + 1 != published.public.location.revision
        ):
            raise ValueError("Published prior does not continue this applet's verified revision chain")
    catalog = query(
        "SELECT catalog_root,snapshot_id FROM atlas_loads WHERE load_id=:load", {"load": published.catalog_load_id}
    )["rows"]
    curriculum = query(
        "SELECT release_uri FROM curriculum_loads WHERE load_id=:load", {"load": published.curriculum_load_id}
    )["rows"]
    if catalog != [{"catalog_root": published.catalog_root, "snapshot_id": published.snapshot_id}] or curriculum != [
        {"release_uri": published.canonical.composed_release.uri}
    ]:
        raise ValueError("Published cut does not bind the recorded catalog and curriculum imports")
    identity = canonical_identity_survey(read_ref(inputs.canonical.identity))
    backend = canonical_backend_survey(read_ref(inputs.canonical.backend))
    verify_population_coverage(
        read_ref(inputs.canonical.declarations),
        set(identity.fingerprints),
        {source.source_id for source in backend.sources},
    )
    expected_surveys = [
        {
            "identity_id": canonical_sha256(identity_survey_payload(identity)),
            "backend_id": canonical_sha256(backend_survey_payload(backend)),
        }
    ]
    surveys = query(
        "SELECT i.survey_id AS identity_id,b.survey_id AS backend_id FROM atlas_identity_surveys i "
        "JOIN atlas_backend_surveys b USING(load_id) WHERE i.load_id=:load",
        {"load": published.catalog_load_id},
    )["rows"]
    if surveys != expected_surveys:
        raise ValueError("Published identity/backend evidence differs from the recorded catalog import")
    for finding in verify_lifecycle_inventory(published, query):
        # The release publication path reports the same published-evidence drift
        # the declaration audit reports; it never blocks a release on the
        # immutable prior cut's pre-invariant rows.
        print(f"published lifecycle: {finding}", file=sys.stderr)
    if dry_run:
        return {
            "kind": published.kind,
            "release_id": inputs.release_id,
            "dry_run": True,
            "sql_writes": 0,
            "manifest": published.model_dump(mode="json"),
        }
    prior_binding: ArtifactRef | None = None
    if inputs.frozen_prior is not None:
        assert predecessor is not None
        prior_binding = seal(
            f"{inputs.output_root}/prior-publication-binding.json",
            {
                "kind": "atlas-frozen-prior-publication-v1",
                "derivation": "legacy-plan-frozen-prior-pins",
                "applet_id": inputs.public.applet_id,
                "revision": predecessor.release.public.location.revision,
                "publication": predecessor.reference.model_dump(mode="json"),
                "frozen_prior": inputs.frozen_prior.model_dump(mode="json"),
            },
        )
    ensure_tables(query, ("atlas_published_releases", "atlas_publication_current"))
    if seal_bytes(published.package.uri, StoragePath(inputs.package.uri).read_bytes()) != published.package:
        raise ValueError("Archived package receipt differs from its verified original digest")
    if inputs.canonical.legacy_intake is not None:
        assert published.canonical.legacy_intake is not None
        copied = seal(published.canonical.legacy_intake.uri, read_ref(inputs.canonical.legacy_intake))
        if copied != published.canonical.legacy_intake:
            raise ValueError("Legacy intake snapshot differs from the verified migration input")
    provenance = checker_document(inputs.checks.preflight, "preflight", inputs)["package"]
    if seal(published.public.provenance.uri, provenance) != published.public.provenance:
        raise ValueError("Public provenance seal differs from the verified public projection")
    reference = seal(f"{inputs.output_root}/published-release.json", published.model_dump(mode="json"))
    parameters = {
        "sha": reference.sha256,
        "release": published.release_id,
        "applet": published.public.location.applet_id,
        "revision": published.public.location.revision,
        "catalog": published.catalog_load_id,
        "curriculum": published.curriculum_load_id,
        "reference": reference.model_dump_json(),
    }
    query(
        "INSERT INTO atlas_published_releases("
        "manifest_sha256,release_id,applet_id,revision,catalog_load_id,curriculum_load_id,manifest_ref) "
        "VALUES (:sha,:release,:applet,:revision,:catalog,:curriculum,CAST(:reference AS JSONB)) ON CONFLICT DO NOTHING",
        parameters,
    )
    stored = query(
        "SELECT manifest_ref FROM atlas_published_releases WHERE applet_id=:applet AND revision=:revision", parameters
    )["rows"]
    if stored != [{"manifest_ref": reference.model_dump(mode="json")}]:
        raise ValueError("The immutable applet revision already has another publication manifest")
    query(
        "INSERT INTO atlas_publication_current(applet_id,manifest_sha256) VALUES (:applet,:sha) "
        "ON CONFLICT (applet_id) DO UPDATE SET manifest_sha256=EXCLUDED.manifest_sha256 "
        "WHERE atlas_publication_current.manifest_sha256 IS NOT DISTINCT FROM CAST(:prior AS TEXT) "
        "OR atlas_publication_current.manifest_sha256=EXCLUDED.manifest_sha256",
        {
            "applet": published.public.location.applet_id,
            "sha": reference.sha256,
            "prior": predecessor.reference.sha256 if predecessor else None,
        },
    )
    selected = query(
        "SELECT manifest_sha256 FROM atlas_publication_current WHERE applet_id=:applet",
        {"applet": published.public.location.applet_id},
    )["rows"]
    if selected != [{"manifest_sha256": reference.sha256}]:
        raise ValueError("Published release selection moved; refuse to replace another publication")
    return {
        "kind": published.kind,
        "release_id": inputs.release_id,
        "dry_run": False,
        "sql_writes": 4,
        "receipt": reference.model_dump(mode="json"),
        "catalog_load_id": published.catalog_load_id,
        "curriculum_load_id": published.curriculum_load_id,
        **({"prior_publication_binding": prior_binding.model_dump(mode="json")} if prior_binding else {}),
    }
