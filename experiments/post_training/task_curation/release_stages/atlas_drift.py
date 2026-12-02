# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mandatory admission drift decisions, separate from cached release stages."""

from dataclasses import replace
from enum import StrEnum

from finestore.rl.curation import OracleFiltrationEvidence, QualifiedSourceDeclaration, RuledTaskExclusion
from finestore.rl.status_taxonomy import (
    ExclusionClaim,
    ExclusionEvidence,
    ExclusionEvidenceKind,
    ExclusionReason,
    PendingClaim,
    PendingStage,
    SourceStatus,
)
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef
from experiments.post_training.task_curation.release_stages.qualification_types import QualificationFreshness
from experiments.post_training.task_curation.release_stages.recipe_identity import RecipeIdentity
from experiments.post_training.task_curation.release_stages.reverification_deferral import ReverificationDeferral
from experiments.post_training.task_curation.source import RlDataSource
from infra.marina.apps.rl_data_catalog.server.admission import require_declaration_license
from infra.marina.apps.rl_data_catalog.server.admission_projection import admission_pending_claims, guard_available
from infra.marina.apps.rl_data_catalog.server.filtration import filtration
from infra.marina.apps.rl_data_catalog.server.licensing import declaration_license_ban
from infra.marina.apps.rl_data_catalog.server.source_counts import SourceCountEvidence


class CheckState(StrEnum):
    CLEAN = "CLEAN"
    DRIFT = "DRIFT"
    UNAVAILABLE = "UNAVAILABLE"
    REVERIFICATION_REQUIRED = "REVERIFICATION_REQUIRED"


class DriftCheck(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    check: str
    state: CheckState
    evidence: ExclusionEvidence
    reason: ExclusionReason | None = None


class DriftDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: SourceStatus
    exclusion_claims: tuple[ExclusionClaim, ...] = ()
    pending_claims: tuple[PendingClaim, ...] = ()

    @model_validator(mode="after")
    def claims_bind_status(self) -> "DriftDecision":
        if self.status is SourceStatus.EXCLUDED and self.exclusion_claims and not self.pending_claims:
            return self
        if self.status is SourceStatus.PENDING and self.pending_claims and not self.exclusion_claims:
            return self
        raise ValueError("A drift decision requires typed claims matching its Pending or Excluded status")


class DriftReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    checks: tuple[DriftCheck, ...]
    admitted_source_ids: tuple[str, ...]
    pending: dict[str, tuple[PendingClaim, ...]] = Field(default_factory=dict)
    deprecated_evidence_gaps: dict[str, str] = Field(default_factory=dict)
    current_evidence: dict = Field(default_factory=dict)
    build_receipt: ArtifactRef | None = None

    @property
    def blocked(self) -> bool:
        return any(check.state in {CheckState.UNAVAILABLE, CheckState.REVERIFICATION_REQUIRED} for check in self.checks)

    def declarations(self, declared: dict[str, dict]) -> dict[str, dict]:
        """Apply every measured demotion automatically; unavailable evidence blocks."""
        decisions = self.demotions()
        result = {source_id: dict(row) for source_id, row in declared.items()}
        for source_id, decision in decisions.items():
            row = result[source_id]
            stage = None
            if decision.status is SourceStatus.PENDING:
                stage = PendingStage.MEASUREMENTS_PENDING
            result[source_id] = {
                **row,
                "status": decision.status.value,
                "stage": stage.value if stage else None,
                "replacement_source_id": None,
                "exclusion_claims": [
                    *(row.get("exclusion_claims") or []),
                    *(claim.model_dump(mode="json") for claim in decision.exclusion_claims),
                ],
                "pending_claims": [claim.model_dump(mode="json") for claim in decision.pending_claims],
            }
        return result

    def demotions(self) -> dict[str, DriftDecision]:
        """Return the decisions carried into every source-consuming stage."""
        unavailable = [f"{row.source_id}/{row.check}" for row in self.checks if row.state is CheckState.UNAVAILABLE]
        if unavailable:
            raise ValueError(f"atlas-drift UNAVAILABLE blocks build: {unavailable}")
        reverification = [row.source_id for row in self.checks if row.state is CheckState.REVERIFICATION_REQUIRED]
        if reverification:
            raise ValueError(f"atlas-drift requires current-definition control re-verification: {reverification}")
        exclusions: dict[str, tuple[ExclusionClaim, ...]] = {}
        for check in self.checks:
            if check.state is not CheckState.DRIFT:
                continue
            if check.reason is None:
                raise ValueError(f"drift finding lacks a typed Reason: {check.source_id}/{check.check}")
            claim = ExclusionClaim(reason=check.reason, evidence=check.evidence)
            exclusions[check.source_id] = (*exclusions.get(check.source_id, ()), claim)
        return {
            **{
                source_id: DriftDecision(status=SourceStatus.PENDING, pending_claims=claims)
                for source_id, claims in self.pending.items()
            },
            **{
                source_id: DriftDecision(status=SourceStatus.EXCLUDED, exclusion_claims=claims)
                for source_id, claims in exclusions.items()
            },
        }


def apply_demotions(sources: dict[str, RlDataSource], demotions: dict[str, DriftDecision]) -> dict[str, RlDataSource]:
    """Bind automatic decisions to normal source status and declaration generation."""
    unknown = set(demotions) - {source.info.id for source in sources.values()}
    if unknown:
        raise ValueError(f"drift demotions name unknown sources: {sorted(unknown)}")
    return {
        key: (
            replace(
                source,
                info=replace(
                    source.info,
                    measured_exclusion_claims=demotions[source.info.id].exclusion_claims,
                    measured_pending_claims=demotions[source.info.id].pending_claims,
                ),
            )
            if source.info.id in demotions
            else source
        )
        for key, source in sources.items()
    }


class RecipeBinding(BaseModel):
    """Grader identity tied to the exact census actor and its sealed producer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_converter_revision: str
    identity: RecipeIdentity


class DriftEvidence(BaseModel):
    """Explicit census and semantic recipe bindings derived from sealed receipts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    census: dict[str, dict]
    recipes: dict[str, RecipeBinding]
    current_revision: str = Field(validation_alias=AliasChoices("current_revision", "main_revision"))
    current_tree_sha: str = ""
    census_uri: str
    census_sha256: str
    counts: dict[str, SourceCountEvidence] = Field(default_factory=dict)
    unavailable: dict[str, str] = Field(default_factory=dict)
    qualifications: dict[str, QualificationFreshness] = Field(default_factory=dict)
    qualification_index: ArtifactRef | None = None
    reverification_demotions: dict[str, tuple[ExclusionClaim, ...]] = Field(default_factory=dict)
    row_exclusions: dict[str, tuple[RuledTaskExclusion, ...]] = Field(default_factory=dict)
    deferred_reverifications: dict[str, ReverificationDeferral] = Field(default_factory=dict)
    reverification_unavailable: dict[str, ExclusionEvidence] = Field(default_factory=dict)


def license_check_evidence(message: str, declaration: dict) -> ExclusionEvidence:
    """Checkable evidence for one drift license check.

    The check consumes the declaration's license receipt; the claim cites it
    in every state. A declaration without a receipt names the receipt the
    license stage would write.
    """
    receipt = declaration.get("license_receipt")
    if receipt and receipt.get("uri") and receipt.get("sha256"):
        return ExclusionEvidence(
            kind=ExclusionEvidenceKind.CHECK_OUTPUT, message=message, uri=receipt["uri"], sha256=receipt["sha256"]
        )
    return ExclusionEvidence(
        kind=ExclusionEvidenceKind.MISSING_ARTIFACT,
        message=message,
        expected="license-receipt",
    )


def grader_check_evidence(message: str, evidence: "DriftEvidence") -> ExclusionEvidence:
    """Checkable evidence for one drift grader check.

    The check compares sealed recipes against the qualification bindings;
    the claim cites the qualification index receipt, or the census binding
    when no qualification index is sealed.
    """
    if evidence.qualification_index is not None:
        return ExclusionEvidence(
            kind=ExclusionEvidenceKind.CHECK_OUTPUT,
            message=message,
            uri=evidence.qualification_index.uri,
            sha256=evidence.qualification_index.sha256,
        )
    return ExclusionEvidence(
        kind=ExclusionEvidenceKind.CHECK_OUTPUT, message=message, uri=evidence.census_uri, sha256=evidence.census_sha256
    )


def measure_drift(declared: dict[str, dict], evidence: DriftEvidence) -> DriftReport:
    """Check Available sources; Deprecated evidence gaps remain informational."""
    admitted = tuple(sorted(source_id for source_id, row in declared.items() if row["status"] == "Available"))
    checks = []
    pending = {}
    for source_id in admitted:
        row = declared[source_id]
        census = evidence.census.get(source_id)
        if row["status"] == "Available":
            projection = filtration(row, evidence.counts.get(source_id))
            guarded = guard_available(row, projection)
            if guarded["status"] == "Excluded":
                claim = ExclusionClaim.model_validate(guarded["exclusion_claims"][-1])
                checks.append(
                    DriftCheck(
                        source_id=source_id,
                        check="static-retention",
                        state=CheckState.DRIFT,
                        reason=claim.reason,
                        evidence=claim.evidence,
                    )
                )
                continue
            else:
                claims = admission_pending_claims(projection)
                if claims:
                    pending[source_id] = claims
        # A user-ruled carried admission skips the census, population-pin and
        # grader checks for the ruled reason: the reference-solution checks
        # behind them have not been run at the current version (the exact
        # premise of the 2026-12-01 user no-flip carry). Only an honored carry
        # skips: a carried row whose input drifted projects its normal pending
        # shape and keeps every check. The license check below still runs.
        carried = projection.get("state") == "carried"
        for name in ("population-pin", "census"):
            if census is None:
                if source_id in pending or carried:
                    continue
                state, reason, message = (
                    CheckState.UNAVAILABLE,
                    None,
                    evidence.unavailable.get(source_id, "Full census evidence is unavailable"),
                )
            else:
                if carried:
                    continue
                old = census["declaration"]
                same = (
                    old.get("actor_census_input") == row.get("actor_census_input")
                    and old.get("pipeline") == row.get("pipeline")
                    and old.get("dataset_revision") == row.get("dataset_revision")
                    and old.get("dataset_id") == row.get("dataset_id")
                )
                population = census.get("population")
                if population is not None:
                    binding = row.get("actor_census_input") or {}
                    same = same and all(
                        population.get(name) == binding.get(bound_name)
                        for name, bound_name in (
                            ("dataset_id", "dataset_id"),
                            ("dataset_revision", "dataset_revision"),
                            ("source_version", "converter_version"),
                            ("converter_revision", "converter_revision"),
                            ("task_specs_sha256", "task_specs_sha256"),
                        )
                    )
                if name == "census":
                    same = same and (census.get("inventory") or {}).get("retained_tasks") == row.get("task_count")
                state = CheckState.CLEAN if same else CheckState.DRIFT
                reason = None if same else ExclusionReason.ACTOR_CENSUS_STALE
                message = (
                    "Full census binds the current population"
                    if same
                    else "Full census no longer binds the current population"
                )
            receipt = (census or {}).get("derived_from") or {
                "uri": evidence.census_uri,
                "sha256": evidence.census_sha256,
            }
            checks.append(
                DriftCheck(
                    source_id=source_id,
                    check=name,
                    state=state,
                    reason=reason,
                    evidence=ExclusionEvidence(
                        kind=ExclusionEvidenceKind.RECEIPT, message=message, uri=receipt["uri"], sha256=receipt["sha256"]
                    ),
                )
            )

        license_reason = None
        try:
            require_declaration_license(QualifiedSourceDeclaration.model_validate(row))
            message = "Current canonical license permission is valid"
        except ValueError as error:
            license_reason = (
                ExclusionReason.LICENSE_BAN if declaration_license_ban(row) else ExclusionReason.LICENSE_MISSING
            )
            message = str(error)
        checks.append(
            DriftCheck(
                source_id=source_id,
                check="license",
                state=CheckState.CLEAN if license_reason is None else CheckState.DRIFT,
                reason=license_reason,
                evidence=license_check_evidence(message, row),
            )
        )

        # The P0 guard removes candidate admission, but cannot erase measured
        # population or license drift. Those Excluded decisions outrank Pending.
        if source_id in evidence.reverification_demotions:
            for claim in evidence.reverification_demotions[source_id]:
                checks.append(
                    DriftCheck(
                        source_id=source_id,
                        check="grader",
                        state=CheckState.DRIFT,
                        reason=claim.reason,
                        evidence=claim.evidence,
                    )
                )
            continue
        if source_id in pending or carried:
            continue
        required_exclusions = evidence.row_exclusions.get(source_id, ())
        if required_exclusions:
            raw_filtration = row.get("oracle_filtration")
            applied = OracleFiltrationEvidence.model_validate(raw_filtration).ruled_exclusions if raw_filtration else []
            missing = [exclusion.task_id for exclusion in required_exclusions if exclusion not in applied]
            checks.append(
                DriftCheck(
                    source_id=source_id,
                    check="task-exclusions",
                    state=CheckState.UNAVAILABLE if missing else CheckState.CLEAN,
                    evidence=ExclusionEvidence(
                        kind=ExclusionEvidenceKind.RECEIPT,
                        message=(
                            f"Full current-pin filtration must apply ruled task exclusions before admission: {missing}"
                            if missing
                            else "Full current-pin filtration carries every ruled task exclusion"
                        ),
                        uri=evidence.qualification_index.uri if evidence.qualification_index else None,
                        sha256=evidence.qualification_index.sha256 if evidence.qualification_index else None,
                    ),
                )
            )
        recipe = evidence.recipes.get(source_id)
        if source_id in evidence.reverification_unavailable:
            state, reason, message = (
                CheckState.UNAVAILABLE,
                None,
                evidence.reverification_unavailable[source_id].message,
            )
        elif source_id in evidence.deferred_reverifications:
            state, reason, message = (
                CheckState.REVERIFICATION_REQUIRED,
                None,
                evidence.deferred_reverifications[source_id].model_dump_json(),
            )
        elif recipe is None:
            state, reason, message = (
                CheckState.UNAVAILABLE,
                None,
                evidence.unavailable.get(source_id, "Explicit recipe definition and dependency binding is unavailable"),
            )
        elif recipe.actor_converter_revision != (row.get("actor_census_input") or {}).get("converter_revision"):
            state, reason, message = (
                CheckState.UNAVAILABLE,
                None,
                "Recipe measurement does not bind the current census converter revision",
            )
        elif recipe.identity.main_revision != evidence.current_revision:
            state, reason, message = (
                CheckState.UNAVAILABLE,
                None,
                "Recipe measurement does not bind the CURRENT build revision",
            )
        elif source_id in evidence.qualifications:
            qualification = evidence.qualifications[source_id]
            if (
                qualification.current_revision != evidence.current_revision
                or qualification.current_input.model_dump(mode="json") != row.get("actor_census_input")
                or qualification.authority != evidence.qualification_index
            ):
                state, reason, message = (
                    CheckState.UNAVAILABLE,
                    None,
                    "Qualification does not bind CURRENT and its input",
                )
            else:
                state = CheckState.CLEAN if qualification.unchanged else CheckState.REVERIFICATION_REQUIRED
                reason = None
                message = qualification.model_dump_json()
        else:
            same = not recipe.identity.drift_definitions
            state = CheckState.CLEAN if same else CheckState.REVERIFICATION_REQUIRED
            reason = None
            message = (
                "No CURRENT executable definition or dependency changes affect the sealed recipe"
                if same
                else recipe.identity.model_dump_json()
            )
        checks.append(
            DriftCheck(
                source_id=source_id,
                check="grader",
                state=state,
                reason=reason,
                evidence=(
                    evidence.reverification_unavailable.get(source_id) or grader_check_evidence(message, evidence)
                ),
            )
        )
    return DriftReport(
        checks=tuple(checks),
        admitted_source_ids=admitted,
        pending=pending,
        deprecated_evidence_gaps={
            source_id: message
            for source_id, message in evidence.unavailable.items()
            if declared.get(source_id, {}).get("status") == "Deprecated"
        },
    )
