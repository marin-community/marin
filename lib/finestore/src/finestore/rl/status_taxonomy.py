# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Atlas source-status taxonomy: statuses, stages, exclusion reasons and column values.

This module is the single source of truth for every source status, pending
stage, exclusion reason and Use/Method/Format column value, with the canonical
labels and explanations each renders from. The catalog writer attaches typed
claims to declarations, the Atlas status page renders them, and the guide and
docs render the same explanation metadata from here. Nothing else may define
status, stage, reason or column-value labels.
"""

import re
from collections.abc import Sequence
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceStatus(StrEnum):
    """Catalog status of a source population.

    ``Deprecated`` means trainable but no longer supported or recommended:
    selection may use a Deprecated source when explicitly asked, never by
    default, and a Deprecated row must carry no exclusion reason.

    ``Drifted`` means a declaration change invalidated admission evidence of a
    served source. The row keeps the task release, hash, count and commit
    receipt it last committed, so selection may still use it, while the caveat
    beside it names the entry stage the pipeline resumes from and the
    components that changed.
    """

    PENDING = "Pending"
    AVAILABLE = "Available"
    DRIFTED = "Drifted"
    EXCLUDED = "Excluded"
    DEPRECATED = "Deprecated"
    REMOVED = "Removed"
    """The source is absent from the current declaration set and omitted from new snapshots."""


USABLE_SOURCE_STATUSES: frozenset[SourceStatus] = frozenset({SourceStatus.AVAILABLE, SourceStatus.DRIFTED})
"""Statuses whose committed task release a consumer may select.

``Available`` clears every admission claim at the pin. ``Drifted`` serves the
release it committed before its declaration changed; its drift record names
the changed components and the pipeline stage a re-run resumes from.
"""


class DriftComponent(StrEnum):
    """Typed declaration component whose digest changed on a Drifted source."""

    UPSTREAM = "upstream"
    CONVERTER = "converter"
    ENV = "env"
    GRADER = "grader"
    MODES = "modes"


class SourceMethod(StrEnum):
    """Typed value of the Atlas Method column (ruling 70).

    A source's Method is the union of its dataset variants' preparation
    evidence: ``RL`` for the RL ingestion environment variant every source
    carries, and ``SFT-viable`` for a completed Datakit preparation receipt.
    The stored legacy tags ``rl`` and ``sft`` validate as these members and
    never re-enter new records. An unknown tag is refused.
    """

    RL = "RL"
    SFT_VIABLE = "SFT-viable"

    @classmethod
    def _missing_(cls, value: object) -> "SourceMethod | None":
        if value == "rl":
            return cls.RL
        if value == "sft":
            return cls.SFT_VIABLE
        return None


class DataRestriction(StrEnum):
    """Typed restriction tier of a source population.

    The tier is orthogonal to license, intended use and catalog status: an
    ``Open`` source can be license-restricted and a ``PRIVATE_ALWAYS`` source
    can be ``Available``. Every source declares the tier explicitly in code on
    its ``SourceInfo``; the declaration, every derived artifact and every
    published record carry it, and a downgrade or a missing tag on a derived
    artifact is refused. A ``PRIVATE_ALWAYS`` source's task text, prompts,
    answers, resources, samples and transcripts never leave its private store:
    the Atlas shows counts, statuses, hashes, receipts and a visible private
    data marker instead of content, no matter what else changes.
    """

    OPEN = "open"
    PRIVATE_ALWAYS = "private_always"


class PendingStage(StrEnum):
    """Intake stage of a queued source that is not configured for the catalog yet.

    Every Pending source carries exactly one stage, computed from pipeline
    evidence of unfinished data or grader preparation, never
    hand-entered text. ``STAGE_EXPLANATIONS`` holds each stage's canonical
    label, meaning and advancing evidence.
    """

    INTAKE_QUEUED = "Intake queued"
    """No prepared task data or executable-grader evidence covers the source yet."""

    MEASUREMENTS_PENDING = "Measurements pending"
    """Task data or executable-grader preparation remains incomplete."""

    LEXICAL_REMEDIATION_QUEUED = "Lexical remediation queued"
    """The source waits for a remediation agent to produce the clean or
    remediated private-release receipt its training use requires."""

    BACKEND_PREPARATION_PENDING = "Backend preparation pending"
    """The grader Docker build context is unresolved on every task, so no
    surveyed production backend can run the population; the image preparation
    lane re-admits the source with pinned grader images."""


class ExclusionEvidenceKind(StrEnum):
    """What kind of artifact backs an exclusion claim.

    Every kind is checkable: the evidence always names where to look. Free
    text without a location (the old ``note`` kind) is not valid evidence and
    no longer parses.
    """

    RECEIPT = "receipt"
    """A pinned receipt: its URI plus the SHA-256 of its exact payload."""

    CHECK_OUTPUT = "check-output"
    """The failing check's own output, quoted as the message, bound to the
    receipt or log that produced it."""

    ISSUE_LINK = "issue-link"
    """A tracker issue that records the ruling, e.g. a license ban."""

    MISSING_ARTIFACT = "missing-artifact"
    """The expected-but-absent artifact the failing stage would produce."""


SHA256_PATTERN = r"^[0-9a-f]{64}$"
"""The exact payload digest form every pinned evidence URI must carry."""

URI_PATTERN = r"^([a-z][a-z0-9+.\-]*://|/)\S+$"
"""An addressable artifact location: a URI scheme plus nonempty path, or an
absolute local path (sealed fixtures and local runs write those; both resolve
to bytes a reviewer can re-hash). The path must be nonempty: a bare scheme or
a bare ``/`` names nothing."""

LOCAL_PATH_PATTERN = r"^/[^?#]*$"
"""The absolute-path arm of URI_PATTERN, for callers that normalize inputs."""

REMOTE_URI_PATTERN = r"^[a-z][a-z0-9+.\-]*://\S+$"
"""The remote arm of URI_PATTERN. Production documents carry only remote
receipts: every audit of a maintained or sealed document refuses a local
filesystem path, so a sealed fixture's tmp_path uri can never ship in the
served Atlas. Fixture-only code (typed models, sealed local artifacts) accepts
the full URI_PATTERN."""

GITHUB_ISSUE_PATTERN = r"^https://github\.com/[\w.\-]+/[\w.\-]+/issues/\d+$"
UPSTREAM_LICENSE_PAGE_PATTERN = r"^https://huggingface\.co/\S+$"
"""The upstream card or license page a license ruling was read from.

A license ban decided on an upstream card or a generating model's license page
has no repair lane and no separate receipt, so the page the ruling was made on
is its evidence: it is the artifact a reviewer re-reads to check the ruling.
"""
"""The one tracker link form an issue-link claim may cite."""

STAGE_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {
        "actor-census-receipt",
        "admission-receipt",
        "backend-survey-receipt",
        "ban-registry-receipt",
        "build-admission-receipt",
        "consumer-receipt",
        "contamination-receipt",
        "count-evidence",
        "definition-qualification-receipt",
        "delivery-contract-census",
        "grading-census-receipt",
        "grader-defect-remeasurement-receipt",
        "ingest-admission-receipt",
        "lexical-receipt",
        "license-receipt",
        "measurement-receipt-set",
        "oracle-admitted-release-receipt",
        "oracle-release-receipt",
        "overlap-receipt",
        "oversight-review-receipt",
        "population-release-receipt",
        "remediated-release-receipt",
        "retained-release-receipt",
        "snapshot-identity-measurement",
        "execution-requirement-measurement",
        "static-retention-receipt",
        "taskspec-conversion-receipt",
        "upstream-inventory-receipt",
        "within-source-dedup-receipt",
    }
)
"""The closed registry of canonical stage-artifact keys a missing-artifact
claim may name. Each key is one maintained artifact family a stage writes;
a key may carry an ``@<locator>`` suffix when the stage's output location is
known. Free text is refused: ``expected`` must be a concrete URI or one of
these keys, so a reviewer can always tell which stage would write it."""

CANONICAL_ARTIFACT_KEY_PATTERN = re.compile(rf"^({'|'.join(sorted(STAGE_ARTIFACT_KEYS))})(@\S+)?$")


class ExclusionReason(StrEnum):
    """Every reason a source can be Excluded, with one canonical explanation.

    The explanation for each member is the single ``REASON_EXPLANATIONS`` entry
    below; the status page, guide and docs all render from it.
    """

    LICENSE_BAN = "license-ban"
    LICENSE_MISSING = "license-missing"
    NOT_RL_TASK_DATA = "not-rl-task-data"
    ORACLE_FILTRATION_RETAINED_ZERO = "oracle-filtration-retained-zero"
    STATIC_RETENTION_ZERO = "static-retention-zero"
    ACTOR_CENSUS_MISSING = "actor-census-missing"
    ACTOR_CENSUS_STALE = "actor-census-stale"
    RETAINED_POPULATION_EMPTY = "retained-population-empty"
    GRADING_CENSUS_INCOMPLETE = "grading-census-incomplete"
    MEASUREMENT_RECEIPTS_INCOMPLETE = "measurement-receipts-incomplete"
    GRADING_CENSUS_COUNTS_INCOMPLETE = "grading-census-counts-incomplete"
    GRADER_MISSING = "grader-missing"
    LEXICAL_RECEIPT_MISSING = "lexical-receipt-missing"
    LEXICAL_REMEDIATION_REQUIRED = "lexical-remediation-required"
    OVERSIGHT_MISSING = "oversight-missing"
    AGENTIC_TASK_FORMAT_MISSING = "agentic-task-format-missing"
    NOT_TASKSPEC_CONVERTED = "not-taskspec-converted"
    SNAPSHOT_IDENTITY_MISSING = "snapshot-identity-missing"
    EXECUTION_REQUIREMENT_MISSING = "execution-requirement-missing"
    DELIVERY_CONTRACT_MISSING = "delivery-contract-missing"
    GRADER_DEFECT = "grader-defect"
    RECIPE_DRIFT = "recipe-drift"
    CONSUMER_REJECTED = "consumer-rejected"
    CONTAMINATION_RISK = "contamination-risk"
    DUPLICATE_OF_SOURCE = "duplicate-of-source"
    UNSPECIFIED_LEGACY = "unspecified-legacy"
    ENVIRONMENT_ARTIFACT_MISSING = "environment-artifact-missing"
    NO_SUPPORTED_BACKEND = "no-supported-backend"
    GRADER_JUDGE_UNAVAILABLE = "grader-judge-unavailable"
    INVALID_REFERENCE = "invalid-reference"
    THIRD_PARTY_CREDENTIALS_REQUIRED = "third-party-credentials-required"
    ARCHIVE_INTEGRITY_FAILED = "archive-integrity-failed"
    """The pinned upstream archive failed verification before conversion."""

    # The v1 catalog recorded these reasons, and the atlas_v2 stages still write the
    # stage-failure ones, so the served taxonomy carries both vocabularies.
    EVAL_ONLY_BENCHMARK = "eval-only-benchmark"
    SUPERSEDED_BY_REPLACEMENT = "superseded-by-replacement"
    SNAPSHOT_BUDGET_EXCEEDED = "snapshot-budget-exceeded"
    CONVERSION_FAILED = "conversion-failed"
    CONVERTER_FORMAT_MISMATCH = "converter-format-mismatch"
    ALL_ROWS_REJECTED = "all-rows-rejected"
    EMPTY_SOURCE = "empty-source"
    SHELLBOX_ADMISSION_FAILED = "shellbox-admission-failed"
    ENVIRONMENT_BUILD_FAILED = "environment-build-failed"
    ENVIRONMENT_TIMEOUT_UNDERSIZED = "environment-timeout-undersized"
    BACKEND_START_FAILED = "backend-start-failed"
    GRADER_BROKEN = "grader-broken"
    POSITIVE_CONTROL_FAILED = "positive-control-failed"

    # A Datakit SFT source review states these about a pinned upstream payload.
    LICENSE_NOT_ESTABLISHED = "license-not-established"
    """The pinned license claim does not establish training rights for every payload row."""
    PAYLOAD_FORMAT_UNSUPPORTED = "payload-format-unsupported"
    """The pinned payload's storage format cannot be read by the source's ingest contract."""
    PAYLOAD_NOT_FAITHFUL = "payload-not-faithful"
    """The pinned payload does not faithfully carry the content the source declares."""


TERMINAL_EXCLUSION_REASONS: frozenset["ExclusionReason"] = frozenset(
    {
        ExclusionReason.LICENSE_BAN,
        ExclusionReason.LICENSE_MISSING,
        ExclusionReason.NOT_RL_TASK_DATA,
        ExclusionReason.DUPLICATE_OF_SOURCE,
        ExclusionReason.CONTAMINATION_RISK,
        ExclusionReason.THIRD_PARTY_CREDENTIALS_REQUIRED,
    }
)
"""Exclusions a ruling keeps closed: no repair lane produces a receipt for
them, so their claims must cite the ruling receipt or issue itself — never
a promised artifact."""


class ReasonExplanation(BaseModel):
    """The canonical compact explanation of one exclusion reason."""

    model_config = ConfigDict(frozen=True)

    label: str
    """Short display label used by the status page and filter chips."""

    meaning: str
    """One line: what the reason asserts about the source."""

    clears: str
    """One line: which pipeline step and receipt clear the reason."""


class RemediationOwner(StrEnum):
    """Workstreams that can clear typed exclusion Reasons."""

    TASKSPEC = "repair-taskspec"
    CENSUS = "repair-census"
    ENV_GRADER_LEXICAL = "repair-env-grader-lexical"
    NONE = "none"


class RemediationStage(IntEnum):
    """Dependency order for clearing a source's unresolved Reasons."""

    CONVERSION = 0
    ENVIRONMENT = 1
    CENSUS = 2
    GRADER = 3
    LEXICAL = 4
    TERMINAL = 5


class ReasonRoute(BaseModel):
    """Owner and pipeline position of one unresolved exclusion."""

    model_config = ConfigDict(frozen=True)

    owner: RemediationOwner
    pipeline_order: RemediationStage


REASON_ROUTES: dict[ExclusionReason, ReasonRoute] = {
    ExclusionReason.STATIC_RETENTION_ZERO: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.NOT_TASKSPEC_CONVERTED: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.AGENTIC_TASK_FORMAT_MISSING: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.NO_SUPPORTED_BACKEND: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.SNAPSHOT_IDENTITY_MISSING: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.DELIVERY_CONTRACT_MISSING: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.EXECUTION_REQUIREMENT_MISSING: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.ENVIRONMENT_ARTIFACT_MISSING: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.ACTOR_CENSUS_MISSING: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.ACTOR_CENSUS_STALE: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.GRADING_CENSUS_INCOMPLETE: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.GRADING_CENSUS_COUNTS_INCOMPLETE: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.RETAINED_POPULATION_EMPTY: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.ORACLE_FILTRATION_RETAINED_ZERO: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.OVERSIGHT_MISSING: ReasonRoute(
        owner=RemediationOwner.CENSUS, pipeline_order=RemediationStage.CENSUS
    ),
    ExclusionReason.GRADER_MISSING: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.RECIPE_DRIFT: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.CONSUMER_REJECTED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.GRADER_DEFECT: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.GRADER_JUDGE_UNAVAILABLE: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.INVALID_REFERENCE: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.LEXICAL_REMEDIATION_REQUIRED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.LEXICAL
    ),
    ExclusionReason.LEXICAL_RECEIPT_MISSING: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.LEXICAL
    ),
    ExclusionReason.LICENSE_BAN: ReasonRoute(owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL),
    ExclusionReason.LICENSE_MISSING: ReasonRoute(owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL),
    ExclusionReason.NOT_RL_TASK_DATA: ReasonRoute(owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL),
    ExclusionReason.CONTAMINATION_RISK: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
    ExclusionReason.DUPLICATE_OF_SOURCE: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
    ExclusionReason.THIRD_PARTY_CREDENTIALS_REQUIRED: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
    ExclusionReason.ARCHIVE_INTEGRITY_FAILED: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.CONVERSION_FAILED: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.CONVERTER_FORMAT_MISMATCH: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.ALL_ROWS_REJECTED: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.EMPTY_SOURCE: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.SNAPSHOT_BUDGET_EXCEEDED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.SHELLBOX_ADMISSION_FAILED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.ENVIRONMENT_BUILD_FAILED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.ENVIRONMENT_TIMEOUT_UNDERSIZED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.BACKEND_START_FAILED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.ENVIRONMENT
    ),
    ExclusionReason.GRADER_BROKEN: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.LICENSE_NOT_ESTABLISHED: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
    ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.PAYLOAD_NOT_FAITHFUL: ReasonRoute(
        owner=RemediationOwner.TASKSPEC, pipeline_order=RemediationStage.CONVERSION
    ),
    ExclusionReason.POSITIVE_CONTROL_FAILED: ReasonRoute(
        owner=RemediationOwner.ENV_GRADER_LEXICAL, pipeline_order=RemediationStage.GRADER
    ),
    ExclusionReason.EVAL_ONLY_BENCHMARK: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
    ExclusionReason.SUPERSEDED_BY_REPLACEMENT: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
    ExclusionReason.UNSPECIFIED_LEGACY: ReasonRoute(
        owner=RemediationOwner.NONE, pipeline_order=RemediationStage.TERMINAL
    ),
}


def remediation_owner(reasons: Sequence[ExclusionReason]) -> RemediationOwner:
    """Return the owner of the first unresolved Reason in pipeline order."""
    return min((REASON_ROUTES[reason] for reason in reasons), key=lambda route: route.pipeline_order).owner


REASON_EXPLANATIONS: dict[ExclusionReason, ReasonExplanation] = {
    ExclusionReason.LICENSE_BAN: ReasonExplanation(
        label="License ban",
        meaning="The pinned upstream or publisher license is banned for training use.",
        clears="A license receipt the ban registry accepts, with the registry updated off the ban list.",
    ),
    ExclusionReason.LICENSE_MISSING: ReasonExplanation(
        label="License missing",
        meaning="No license declaration exists in the pinned upstream primary evidence.",
        clears="A recorded permissive grant or license receipt established at the pin.",
    ),
    ExclusionReason.NOT_RL_TASK_DATA: ReasonExplanation(
        label="Not RL task data",
        meaning="The upstream provides no RL task data; it ships harness code or trajectories only.",
        clears="A republished upstream that contains usable RL task data.",
    ),
    ExclusionReason.ORACLE_FILTRATION_RETAINED_ZERO: ReasonExplanation(
        label="Oracle filtration retained zero",
        meaning="Oracle filtration over the full population admitted zero tasks.",
        clears="A republished conversion whose filtration admits more than zero tasks, with a publication-seal receipt.",
    ),
    ExclusionReason.STATIC_RETENTION_ZERO: ReasonExplanation(
        label="Static retention zero",
        meaning="Every task carries a verified typed static blocker, so the no-oracle retained count is zero.",
        clears=(
            "A census at the current pin whose static audit retains >0 tasks after the blocker contracts are qualified."
        ),
    ),
    ExclusionReason.ACTOR_CENSUS_MISSING: ReasonExplanation(
        label="Actor census missing",
        meaning="No actor census evidence exists for the source at all.",
        clears="The QUICK actor-census receipt bound at the current pin.",
    ),
    ExclusionReason.ACTOR_CENSUS_STALE: ReasonExplanation(
        label="Actor census stale",
        meaning="The actor census measured a different dataset pin or converter than the configured input.",
        clears="A re-measured census receipt at the current dataset pin and converter version.",
    ),
    ExclusionReason.RETAINED_POPULATION_EMPTY: ReasonExplanation(
        label="Retained population empty",
        meaning="The retained population at the current pin is empty.",
        clears="A nonempty retained population at the current pin.",
    ),
    ExclusionReason.GRADING_CENSUS_INCOMPLETE: ReasonExplanation(
        label="Grading census incomplete",
        meaning="The grading census does not cover the complete retained population.",
        clears="A grading census receipt covering every retained task.",
    ),
    ExclusionReason.MEASUREMENT_RECEIPTS_INCOMPLETE: ReasonExplanation(
        label="Measurement receipts incomplete",
        meaning="The source's measurement receipt chain does not exist at its declared release pin.",
        clears="The measurement chain seals at the declared pin through atlas-repair.",
    ),
    ExclusionReason.GRADING_CENSUS_COUNTS_INCOMPLETE: ReasonExplanation(
        label="Grading census counts incomplete",
        meaning="The grading census's typed counts do not sum to the retained population.",
        clears="A grading census receipt whose required, declared, status and reason counts cover the population.",
    ),
    ExclusionReason.GRADER_MISSING: ReasonExplanation(
        label="Grader missing",
        meaning="Admitted tasks lack runnable graders.",
        clears="A grading census receipt with zero missing-grader tasks.",
    ),
    ExclusionReason.LEXICAL_RECEIPT_MISSING: ReasonExplanation(
        label="Lexical receipt missing",
        meaning="Evaluation use lacks a measured lexical receipt at the current dataset pin.",
        clears="A lexical receipt measured at the current pin for the declared use.",
    ),
    ExclusionReason.LEXICAL_REMEDIATION_REQUIRED: ReasonExplanation(
        label="Lexical remediation required",
        meaning="Training use lacks a clean or remediated private-release receipt at the current pin.",
        clears="A remediated private-release decontamination receipt bound to the current pin.",
    ),
    ExclusionReason.OVERSIGHT_MISSING: ReasonExplanation(
        label="Oversight missing",
        meaning="No oversight evidence exists at all: neither a QUICK conversion receipt "
        "nor a SAMPLE or FULL review receipt with recorded verification.",
        clears="A QUICK conversion receipt, or a SAMPLE or FULL review receipt with recorded verification.",
    ),
    ExclusionReason.NOT_TASKSPEC_CONVERTED: ReasonExplanation(
        label="Not TaskSpec converted",
        meaning="The source's admitted population carries no verified TaskSpec conversion receipt for its "
        "admitted revision: its declared shape is not an executable TaskSpec population, so the RL "
        "runtime cannot serve it.",
        clears="A verified TaskSpec conversion receipt covering the admitted revision — the conversion "
        "census bound at the admitted pin with the declared TaskSpec shape — produced by the required "
        "conversion stage.",
    ),
    ExclusionReason.AGENTIC_TASK_FORMAT_MISSING: ReasonExplanation(
        label="Agentic task format missing",
        meaning="An agentic source declares no accepted task format.",
        clears="A declared TaskSpec task format (or grandfathered registration).",
    ),
    ExclusionReason.SNAPSHOT_IDENTITY_MISSING: ReasonExplanation(
        label="Snapshot identity missing",
        meaning="No production snapshot identity measurement exists.",
        clears="The snapshot identity measurement receipt at the current pin.",
    ),
    ExclusionReason.DELIVERY_CONTRACT_MISSING: ReasonExplanation(
        label="Delivery contract missing",
        meaning=(
            "Current-definition controls found tasks without their own declared oracle execution "
            "or answer-delivery contract."
        ),
        clears=(
            "Declare the source-owned delivery contracts through atlas-repair and pass "
            "current-definition oracle/noop qualification."
        ),
    ),
    ExclusionReason.EXECUTION_REQUIREMENT_MISSING: ReasonExplanation(
        label="Execution requirement missing",
        meaning="No execution-requirement measurement exists for the population.",
        clears="The execution-requirement measurement receipt.",
    ),
    ExclusionReason.CONSUMER_REJECTED: ReasonExplanation(
        label="Consumer rejected",
        meaning="A current source-specific user ruling excludes the population for its measured consumer failure.",
        clears="A current population and runtime receipt clearing the recorded failure and the ruling.",
    ),
    ExclusionReason.RECIPE_DRIFT: ReasonExplanation(
        label="Grader recipe drift",
        meaning="Current-definition re-verification failed or changed the sealed graded outcome.",
        clears="Passing controls or static audit under the current recipe, followed by the normal re-admission chain.",
    ),
    ExclusionReason.GRADER_DEFECT: ReasonExplanation(
        label="Grader defect",
        meaning="A recorded grader or oracle defect makes the population's reward untrustworthy.",
        clears="A republished grader that passes the recorded defect check.",
    ),
    ExclusionReason.CONTAMINATION_RISK: ReasonExplanation(
        label="Contamination risk",
        meaning="A known canary or contamination exposure is present in the source.",
        clears="A decontamination receipt that removes the recorded exposure.",
    ),
    ExclusionReason.DUPLICATE_OF_SOURCE: ReasonExplanation(
        label="Duplicate",
        meaning="The population duplicates another admitted source's population.",
        clears="A distinct-population ruling recorded against the other source.",
    ),
    ExclusionReason.UNSPECIFIED_LEGACY: ReasonExplanation(
        label="Needs ruling",
        meaning="A legacy exclusion tag with no recoverable typed reason; transitional.",
        clears="A user ruling recorded as a typed reason; this reason must not persist.",
    ),
    ExclusionReason.ENVIRONMENT_ARTIFACT_MISSING: ReasonExplanation(
        label="Environment artifact missing",
        meaning="A declared environment artifact does not exist in any region.",
        clears="Rebuilding the artifact in-region and binding its receipt; "
        "exclusion applies only when it is unrebuildable.",
    ),
    ExclusionReason.NO_SUPPORTED_BACKEND: ReasonExplanation(
        label="No supported backend",
        meaning="No available backend can run the population's contracts, "
        "per the backend survey's per-source capabilities.",
        clears="A backend survey recording supported execution for at least one backend at the current pin.",
    ),
    ExclusionReason.GRADER_JUDGE_UNAVAILABLE: ReasonExplanation(
        label="Judge unavailable",
        meaning="The population's judge route is unqualified: no judge-model tier or judge API qualifies.",
        clears="Re-pinning to a JUDGE_TIERS tier through private remediation and running that version; "
        "exclusion applies only when no tier qualifies.",
    ),
    ExclusionReason.INVALID_REFERENCE: ReasonExplanation(
        label="Invalid reference",
        meaning="The population references an expected target that does not exist in its frozen sample.",
        clears="A faithfully repaired private remediation version whose references resolve.",
    ),
    ExclusionReason.LICENSE_NOT_ESTABLISHED: ReasonExplanation(
        label="License not established",
        meaning="The pinned license claim does not establish training rights for every payload row.",
        clears="A recorded license or per-row grant that covers the payload at the pin.",
    ),
    ExclusionReason.PAYLOAD_FORMAT_UNSUPPORTED: ReasonExplanation(
        label="Payload format unsupported",
        meaning="The pinned payload's storage format cannot be read by the source's ingest contract.",
        clears="A repinned payload in a format the ingest contract reads.",
    ),
    ExclusionReason.PAYLOAD_NOT_FAITHFUL: ReasonExplanation(
        label="Payload not faithful",
        meaning="The pinned payload does not faithfully carry the content the source declares.",
        clears="A repinned payload that carries the declared content in recoverable form.",
    ),
    ExclusionReason.THIRD_PARTY_CREDENTIALS_REQUIRED: ReasonExplanation(
        label="Third-party credentials required",
        meaning="Tasks call live third-party services whose credentials are not provisioned.",
        clears="An approved credential-provisioning design tracked in #12082 and a qualifier run "
        "with fixture credentials bound only to owned verifier/service jobs.",
    ),
    ExclusionReason.ARCHIVE_INTEGRITY_FAILED: ReasonExplanation(
        label="Archive integrity failed",
        meaning="A file failed verification against the pinned upstream manifest.",
        clears="A verified archive of the complete pinned source.",
    ),
    ExclusionReason.EVAL_ONLY_BENCHMARK: ReasonExplanation(
        label="Eval only",
        meaning="The source is admitted for evaluation only; its training use is excluded by a recorded benchmark rule.",
        clears="A user ruling that admits training use, recorded with the benchmark evidence.",
    ),
    ExclusionReason.SUPERSEDED_BY_REPLACEMENT: ReasonExplanation(
        label="Superseded",
        meaning="A repaired or re-pinned cohort replaces this source's population.",
        clears="Retiring the replacement claim, or restoring this pin as the current cohort.",
    ),
    ExclusionReason.SNAPSHOT_BUDGET_EXCEEDED: ReasonExplanation(
        label="Snapshot budget exceeded",
        meaning="Provisioning the cohort needs more machine-snapshot variants than the budget allows.",
        clears="A rebuilt payload whose provisioning fits the budget, with a snapshot-capacity-check receipt.",
    ),
    ExclusionReason.CONVERSION_FAILED: ReasonExplanation(
        label="Conversion failed",
        meaning="The archived input could not be read or converted.",
        clears="A successful conversion at the current source pin.",
    ),
    ExclusionReason.CONVERTER_FORMAT_MISMATCH: ReasonExplanation(
        label="Converter format mismatch",
        meaning="The archive contains no files in the converter's configured format.",
        clears="A converter configured for the format of the pinned archive.",
    ),
    ExclusionReason.ALL_ROWS_REJECTED: ReasonExplanation(
        label="All rows rejected",
        meaning="The converter rejected every input row.",
        clears="A repaired conversion that retains eligible tasks.",
    ),
    ExclusionReason.EMPTY_SOURCE: ReasonExplanation(
        label="Empty source",
        meaning="The configured archive yielded no input rows.",
        clears="A nonempty selection at a pinned upstream revision.",
    ),
    ExclusionReason.SHELLBOX_ADMISSION_FAILED: ReasonExplanation(
        label="Shellbox admission failed",
        meaning="A task's declared machine contract failed Atlas admission.",
        clears="A qualifying machine contract for the retained tasks.",
    ),
    ExclusionReason.ENVIRONMENT_BUILD_FAILED: ReasonExplanation(
        label="Environment build failed",
        meaning="A required task image failed static validation or construction.",
        clears="An image build that succeeds for the retained task population.",
    ),
    ExclusionReason.ENVIRONMENT_TIMEOUT_UNDERSIZED: ReasonExplanation(
        label="Startup timeout undersized",
        meaning="The declared startup timeout cannot accommodate the measured environment startup.",
        clears="A successful startup probe with an adequate timeout.",
    ),
    ExclusionReason.BACKEND_START_FAILED: ReasonExplanation(
        label="Backend start failed",
        meaning="An admitted backend failed to start the required environment or complete its setup.",
        clears="A successful backend startup and setup probe.",
    ),
    ExclusionReason.GRADER_BROKEN: ReasonExplanation(
        label="Grader control failed",
        meaning="Deterministic runtime controls found a source-caused grading failure.",
        clears="Passing runtime controls for the repaired or pruned population.",
    ),
    ExclusionReason.POSITIVE_CONTROL_FAILED: ReasonExplanation(
        label="Positive control failed",
        meaning="The grader failed an oracle submission with a known expected reward.",
        clears="A repaired population whose oracle controls earn their expected reward.",
    ),
}


STATUS_EXPLANATIONS: dict[SourceStatus, ReasonExplanation] = {
    SourceStatus.PENDING: ReasonExplanation(
        label="Pending",
        meaning="The source is not selectable yet; it waits on the intake stage shown beside it.",
        clears="The stage's own advancing evidence, recorded at the current pin.",
    ),
    SourceStatus.AVAILABLE: ReasonExplanation(
        label="Available",
        meaning="Every admission claim is cleared at the current pin; selection may admit the source.",
        clears="Nothing; the status holds while its receipts stay valid at the pin.",
    ),
    SourceStatus.DRIFTED: ReasonExplanation(
        label="Drifted",
        meaning="A declaration change invalidated admission evidence from its entry stage onward; "
        "the last committed task release stays selectable with that caveat.",
        clears="The pipeline committing a new release from the entry stage, or a terminal exclusion.",
    ),
    SourceStatus.EXCLUDED: ReasonExplanation(
        label="Excluded",
        meaning="A typed exclusion reason rules the source out of selection.",
        clears="The reason's own clearing evidence, recorded at the current pin.",
    ),
    SourceStatus.DEPRECATED: ReasonExplanation(
        label="Deprecated",
        meaning="Trainable but no longer supported or recommended; selection uses it only when explicitly asked.",
        clears="Nothing; deprecation is a recommendation, not an exclusion.",
    ),
    SourceStatus.REMOVED: ReasonExplanation(
        label="Removed",
        meaning="The source left the current declaration set and no longer appears in new snapshots.",
        clears="Re-declaring the source, which records it as a new snapshot row.",
    ),
}


DRIFT_COMPONENT_EXPLANATIONS: dict[DriftComponent, ReasonExplanation] = {
    DriftComponent.UPSTREAM: ReasonExplanation(
        label="Upstream",
        meaning="The upstream dataset pin or revision changed.",
        clears="Re-running from license check and archiving the new upstream pin.",
    ),
    DriftComponent.CONVERTER: ReasonExplanation(
        label="Converter",
        meaning="The source converter or declaration changed.",
        clears="Re-converting and re-committing the task release.",
    ),
    DriftComponent.ENV: ReasonExplanation(
        label="Environment",
        meaning="The execution environment specification changed.",
        clears="Rebuilding the environment and re-running downstream checks.",
    ),
    DriftComponent.GRADER: ReasonExplanation(
        label="Grader",
        meaning="The grader implementation or configuration changed.",
        clears="Re-running runtime checks, QC, decontamination, and commit.",
    ),
    DriftComponent.MODES: ReasonExplanation(
        label="Modes",
        meaning="The pipeline execution mode or policy tier changed.",
        clears="Re-running from the affected stage through commit.",
    ),
}


STAGE_EXPLANATIONS: dict[PendingStage, ReasonExplanation] = {
    PendingStage.INTAKE_QUEUED: ReasonExplanation(
        label="Intake queued",
        meaning="The source has neither nonempty task data nor executable-grader evidence.",
        clears="Prepare nonempty task data and executable graders, recording their census evidence.",
    ),
    PendingStage.MEASUREMENTS_PENDING: ReasonExplanation(
        label="Measurements pending",
        meaning="Task data exists without complete executable-grader evidence, or data preparation is incomplete.",
        clears="Complete the missing task data or grader preparation.",
    ),
    PendingStage.LEXICAL_REMEDIATION_QUEUED: ReasonExplanation(
        label="Lexical remediation queued",
        meaning="Training use waits on a remediation agent's clean or remediated private-release receipt.",
        clears="The remediated private-release decontamination receipt bound to the current pin.",
    ),
    PendingStage.BACKEND_PREPARATION_PENDING: ReasonExplanation(
        label="Backend preparation pending",
        meaning="The grader Docker build context is unresolved on every task, so no surveyed "
        "production backend can run the population.",
        clears="The image preparation lane pinning the grader images and re-admitting the source.",
    ),
}


class ValueExplanation(BaseModel):
    """The canonical compact explanation of one Use, Method or Format value."""

    model_config = ConfigDict(frozen=True)

    label: str
    """Short display label used by the Atlas tables and filter chips."""

    meaning: str
    """One line: what the value asserts about the source."""


USE_EXPLANATIONS: dict[str, ValueExplanation] = {
    "train": ValueExplanation(
        label="Training",
        meaning="The registered converter's policy admits the population for training use.",
    ),
    "eval": ValueExplanation(
        label="Evaluation",
        meaning="The registered converter's policy admits the population for evaluation use only.",
    ),
}


class ProductionBackend(StrEnum):
    """The production deployment backends an Atlas source's fit is measured against.

    Dev-only backends (local Docker, Docker+runsc) and the test simulators are
    not members: admission counts production backends only, and the Backend
    Evidence page renders this enum. The member set must stay identical to the
    survey layer's production ``BACKEND_DEPLOYMENT`` entries; the catalog tests
    pin the two together.
    """

    DAYTONA = "daytona"
    IRIS = "iris"
    LOCAL = "local"


class BackendBlockerReason(StrEnum):
    """Why a production backend cannot host a role, beyond its typed demands.

    A typed demand the backend's survey cells refuse renders as the demand's
    own value; these members cover the blockers that are not demands. The
    reasons are auto-derived from the measured survey fit, never hand-entered.
    """

    REQUIRED_BACKEND = "required-backend"
    """The task pins a different backend than this one."""

    UNCLASSIFIED_CAPABILITY = "unclassified-capability"
    """A declared capability the survey vocabulary does not classify yet."""

    VALIDATION_ERROR = "validation-error"
    """The backend's checker refused the task's declared environment."""

    UNSUPPORTED_ENVIRONMENT_KIND = "unsupported-environment-kind"
    """The role's declared environment kind (for example a host image) is one the backend cannot run."""


BACKEND_EXPLANATIONS: dict[ProductionBackend, ValueExplanation] = {
    ProductionBackend.DAYTONA: ValueExplanation(
        label="Daytona",
        meaning="The production Daytona RL sandbox backend; admission counts its measured fit.",
    ),
    ProductionBackend.IRIS: ValueExplanation(
        label="Iris (gVisor)",
        meaning="The production Iris backend running gVisor-sandboxed workers.",
    ),
    ProductionBackend.LOCAL: ValueExplanation(
        label="LOCAL",
        meaning="The production LOCAL backend on cluster workers with the verified disk pool.",
    ),
}

BACKEND_BLOCKER_EXPLANATIONS: dict[BackendBlockerReason, ValueExplanation] = {
    BackendBlockerReason.REQUIRED_BACKEND: ValueExplanation(
        label="Required backend",
        meaning="The task pins a different production backend, so this one cannot host the role.",
    ),
    BackendBlockerReason.UNCLASSIFIED_CAPABILITY: ValueExplanation(
        label="Unclassified capability",
        meaning="A declared capability the survey vocabulary does not classify yet; the cells stay "
        "VERIFY until the vocabulary classifies it or a live probe resolves the role.",
    ),
    BackendBlockerReason.VALIDATION_ERROR: ValueExplanation(
        label="Validation error",
        meaning="The backend's checker refused the task's declared environment outright.",
    ),
    BackendBlockerReason.UNSUPPORTED_ENVIRONMENT_KIND: ValueExplanation(
        label="Unsupported environment kind",
        meaning="The role declares an environment kind (such as a host image or a Docker build) that this "
        "backend does not run, so the survey marks the role not applicable here.",
    ),
}


def backend_blocker_reason_slugs(requirement_values: Sequence[str]) -> frozenset[str]:
    """Every blocker-reason slug the served backend-reason table can render.

    The backend-fit derivation labels each blocker it emits with one of these
    slugs and fails closed on a blocker it cannot label, so the evidence pages
    never meet a blocker the taxonomy has no reason for.
    """
    return frozenset({reason.value for reason in BackendBlockerReason} | set(requirement_values))


def requirement_blocker_explanation(requirement: str) -> ValueExplanation:
    """The canonical explanation of one typed-demand blocker reason.

    A demand reason renders as the measured requirement's own value with this
    meaning; the requirement vocabulary itself is validated by the serving app
    against the survey layer's enum.
    """
    return ValueExplanation(
        label=requirement,
        meaning=f"The population's measured '{requirement}' demand is not available on this backend at the current pin.",
    )


METHOD_EXPLANATIONS: dict[SourceMethod, ValueExplanation] = {
    SourceMethod.RL: ValueExplanation(
        label="RL",
        meaning="The RL ingestion path created the source's RL environment variant.",
    ),
    SourceMethod.SFT_VIABLE: ValueExplanation(
        label="SFT-viable",
        meaning="A completed Datakit preparation receipt qualifies the source's variant for SFT (ruling 70).",
    ),
}


def taxonomy_tables(requirement_values: Sequence[str]) -> dict[str, Any]:
    """The canonical status, stage, reason and Use/Method explanation tables.

    The Atlas ``/api/taxonomy`` endpoint serves exactly this document and every
    page renders its labels and explanations from it; the release checker
    answers the same route from the candidate's code while the served revision
    predates the endpoint. ``requirement_values`` is the survey layer's typed
    demand vocabulary (shellbox ``Requirement``), which lives outside this
    module: the serving app and the checker pass the same enumeration so both
    render one document, and the backend-blocker table covers every typed
    demand beside the canonical non-demand reasons.
    """
    return {
        "status": {status.value: item.model_dump(mode="json") for status, item in STATUS_EXPLANATIONS.items()},
        "drift-component": {
            component.value: item.model_dump(mode="json") for component, item in DRIFT_COMPONENT_EXPLANATIONS.items()
        },
        "stage": {stage.value: item.model_dump(mode="json") for stage, item in STAGE_EXPLANATIONS.items()},
        "reason": {
            reason.value: {**item.model_dump(mode="json"), **REASON_ROUTES[reason].model_dump(mode="json")}
            for reason, item in REASON_EXPLANATIONS.items()
        },
        "pending-reason": {
            reason.value: item.model_dump(mode="json") for reason, item in PENDING_REASON_EXPLANATIONS.items()
        },
        "use": {value: item.model_dump(mode="json") for value, item in USE_EXPLANATIONS.items()},
        "method": {method.value: item.model_dump(mode="json") for method, item in METHOD_EXPLANATIONS.items()},
        "backend": {backend.value: item.model_dump(mode="json") for backend, item in BACKEND_EXPLANATIONS.items()},
        "backend-reason": {
            **{reason.value: item.model_dump(mode="json") for reason, item in BACKEND_BLOCKER_EXPLANATIONS.items()},
            **{value: requirement_blocker_explanation(value).model_dump(mode="json") for value in requirement_values},
        },
    }


class ExclusionEvidence(BaseModel):
    """Typed evidence backing one exclusion claim, always checkable.

    A claim asserts something about a source; the evidence names where a
    reviewer verifies it. Every kind therefore requires its locating fields
    and the model refuses to construct otherwise:

    - ``receipt`` requires the receipt's ``uri`` AND its payload ``sha256``.
    - ``issue-link`` requires a GitHub issue ``uri``.
    - ``check-output`` requires the ``uri`` of the receipt or log that
      produced the output (plus its ``sha256`` when pinned).
    - ``missing-artifact`` requires ``expected``: the artifact URI the
      failing stage would write.

    Plain note text is not evidence: there is no ``note`` kind.
    """

    model_config = ConfigDict(frozen=True)

    kind: ExclusionEvidenceKind
    message: str = Field(min_length=1)
    """The failing check's output, or a one-line summary of the receipt."""

    uri: str | None = Field(default=None, pattern=URI_PATTERN)
    """Receipt or issue URI, when the kind carries one."""

    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    """SHA-256 of the receipt payload, when pinned."""

    expected: str | None = None
    """For MISSING_ARTIFACT evidence: the artifact the failing stage expected."""

    @model_validator(mode="after")
    def checkable_kind(self) -> "ExclusionEvidence":
        requirements = {
            ExclusionEvidenceKind.RECEIPT: "a receipt requires its uri and payload sha256",
            ExclusionEvidenceKind.ISSUE_LINK: "an issue link requires a GitHub issue uri",
            ExclusionEvidenceKind.CHECK_OUTPUT: "a check output requires the uri of the receipt or log that produced it",
            ExclusionEvidenceKind.MISSING_ARTIFACT: "a missing-artifact claim requires the expected artifact",
        }
        required = {
            ExclusionEvidenceKind.RECEIPT: (("uri", self.uri), ("sha256", self.sha256)),
            ExclusionEvidenceKind.ISSUE_LINK: (("uri", self.uri),),
            ExclusionEvidenceKind.CHECK_OUTPUT: (("uri", self.uri),),
            ExclusionEvidenceKind.MISSING_ARTIFACT: (("expected", self.expected),),
        }
        missing = [name for name, value in required[self.kind] if not value]
        if missing:
            raise ValueError(f"{self.kind.value} evidence is not checkable: {requirements[self.kind]}")
        if self.expected is not None and not (
            re.fullmatch(URI_PATTERN, self.expected) or re.fullmatch(CANONICAL_ARTIFACT_KEY_PATTERN, self.expected)
        ):
            raise ValueError(
                "an expected artifact must be a concrete URI or a canonical stage-artifact key from the "
                f"closed registry {sorted(STAGE_ARTIFACT_KEYS)}, not free text: {self.expected!r}"
            )
        if self.kind is ExclusionEvidenceKind.ISSUE_LINK and not re.fullmatch(GITHUB_ISSUE_PATTERN, self.uri or ""):
            raise ValueError(f"issue-link evidence must cite a GitHub issue ({GITHUB_ISSUE_PATTERN}), not {self.uri!r}")
        return self

    @property
    def is_backed(self) -> bool:
        """Whether the evidence names where a reviewer verifies the claim.

        The constructor already refuses unbacked evidence; this re-check
        exists for rows assembled through paths that bypass field validation.
        """
        if self.kind is ExclusionEvidenceKind.RECEIPT:
            return bool(self.uri and self.sha256)
        if self.kind is ExclusionEvidenceKind.MISSING_ARTIFACT:
            return bool(self.expected)
        return bool(self.uri)


class ExclusionBinding(StrEnum):
    """Whether an execution or license exclusion retains measured population lineage."""

    PRESERVE_MEASURED_POPULATION = "preserve-measured-population"


class ExclusionClaim(BaseModel):
    """One exclusion reason with its evidence for one source."""

    model_config = ConfigDict(frozen=True)

    reason: ExclusionReason
    evidence: ExclusionEvidence
    binding: ExclusionBinding | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def measured_population_binding(self):
        if self.binding is not None and (
            self.reason
            not in {
                ExclusionReason.EXECUTION_REQUIREMENT_MISSING,
                ExclusionReason.DELIVERY_CONTRACT_MISSING,
                ExclusionReason.LICENSE_BAN,
            }
            or self.evidence.kind is not ExclusionEvidenceKind.RECEIPT
            or not self.evidence.uri
            or not self.evidence.sha256
        ):
            raise ValueError("Preserved population requires a receipt-backed execution or license exclusion")
        if (
            self.reason in TERMINAL_EXCLUSION_REASONS
            and self.evidence.kind
            not in {
                ExclusionEvidenceKind.RECEIPT,
                ExclusionEvidenceKind.ISSUE_LINK,
            }
            and not self._license_ruling_on_pinned_page()
        ):
            # A terminal exclusion has no repair lane: nothing will ever produce
            # a promised artifact, so the claim must cite the ruling receipt or
            # issue itself instead of a missing artifact. A license ban decided
            # on a pinned upstream page cites that page, which cannot change.
            raise ValueError(
                f"Terminal exclusion {self.reason.value} requires receipt or issue-link evidence, "
                f"not {self.evidence.kind.value}"
            )
        return self

    def _license_ruling_on_pinned_page(self) -> bool:
        """A license ban may cite the pinned upstream page its ruling was read from."""
        return (
            self.reason is ExclusionReason.LICENSE_BAN
            and self.evidence.kind is ExclusionEvidenceKind.CHECK_OUTPUT
            and re.fullmatch(UPSTREAM_LICENSE_PAGE_PATTERN, self.evidence.uri or "") is not None
        )

    @property
    def explanation(self) -> ReasonExplanation:
        return REASON_EXPLANATIONS[self.reason]


class PendingReason(StrEnum):
    EXAMPLES_UNMEASURED = "examples-unmeasured"
    FILTRATION_INCOMPLETE = "filtration-incomplete"
    BUILD_ROUTE_UNRECORDED = "build-route-unrecorded"


def evidence_backing_findings(source_id: str, claims: Sequence[dict[str, Any]]) -> list[str]:
    """The claim rows on one source whose evidence is not checkable.

    The typed models refuse unbacked evidence at construction, but the
    audits measure plain JSON documents (status extras, sealed declarations,
    served rows) that never pass through pydantic as a whole. Each finding
    names the source, the claim and the missing locating field.
    """
    findings = []
    for index, claim in enumerate(claims):
        evidence = claim.get("evidence") or {}
        kind = evidence.get("kind")
        try:
            kind_value = ExclusionEvidenceKind(kind)
        except ValueError:
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): "
                f"evidence kind {kind!r} is not a member of ExclusionEvidenceKind"
            )
            continue
        if kind_value is ExclusionEvidenceKind.RECEIPT and not (evidence.get("uri") and evidence.get("sha256")):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): receipt evidence carries no pinned uri+sha256"
            )
        elif kind_value is ExclusionEvidenceKind.ISSUE_LINK and not (
            evidence.get("uri") and re.fullmatch(GITHUB_ISSUE_PATTERN, evidence["uri"])
        ):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): issue-link evidence carries no GitHub issue uri"
            )
        elif kind_value is ExclusionEvidenceKind.CHECK_OUTPUT and not evidence.get("uri"):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): "
                "check-output evidence carries no receipt or log uri"
            )
        elif kind_value is ExclusionEvidenceKind.MISSING_ARTIFACT and not evidence.get("expected"):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): "
                "missing-artifact evidence names no expected artifact"
            )
        # Production documents pin remote receipts only: a local filesystem path
        # is a sealed-fixture location that must never ship in the Atlas.
        if evidence.get("uri") is not None and not re.fullmatch(REMOTE_URI_PATTERN, evidence["uri"]):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): "
                f"evidence uri {evidence['uri']!r} is not a remote receipt location"
            )
        expected = evidence.get("expected")
        if expected is not None and not (
            re.fullmatch(REMOTE_URI_PATTERN, expected) or re.fullmatch(CANONICAL_ARTIFACT_KEY_PATTERN, expected)
        ):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): "
                f"expected artifact {expected!r} is neither a remote URI nor a canonical stage-artifact key"
            )
        if (
            claim.get("reason") in TERMINAL_EXCLUSION_REASONS
            and kind_value not in {ExclusionEvidenceKind.RECEIPT, ExclusionEvidenceKind.ISSUE_LINK}
            and not (
                claim.get("reason") == ExclusionReason.LICENSE_BAN
                and kind_value is ExclusionEvidenceKind.CHECK_OUTPUT
                and re.fullmatch(UPSTREAM_LICENSE_PAGE_PATTERN, evidence.get("uri") or "")
            )
        ):
            findings.append(
                f"{source_id} claim {index} ({claim.get('reason')}): terminal exclusion carries "
                f"{kind_value.value} evidence; only a receipt or issue link backs a closed ruling"
            )
    return findings


class PendingClaim(BaseModel):
    model_config = ConfigDict(frozen=True)

    reason: PendingReason
    evidence: ExclusionEvidence


PENDING_REASON_EXPLANATIONS: dict[PendingReason, ReasonExplanation] = {
    PendingReason.BUILD_ROUTE_UNRECORDED: ReasonExplanation(
        label="Build route unrecorded",
        meaning="A source carries a Docker build context but no sealed qualification records its execution route.",
        clears="Current-pin qualification recording the build route and passing the required controls or static audit.",
    ),
    PendingReason.EXAMPLES_UNMEASURED: ReasonExplanation(
        label="Examples unmeasured",
        meaning="Examples is not a measured nonnegative integer for the current population.",
        clears="Current-pin count evidence measuring Examples as an integer greater than or equal to zero.",
    ),
    PendingReason.FILTRATION_INCOMPLETE: ReasonExplanation(
        label="Filtration incomplete",
        meaning="The current population has neither completed oracle filtration nor qualified no-oracle retention.",
        clears="Current-pin qualification producing Complete or No Oracle filtration.",
    ),
}
