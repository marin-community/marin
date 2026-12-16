# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Published campaign cohorts and runnable rebuilt releases.

Each entry pins an immutable Hugging Face revision in the RL Data Atlas.
Rebuilt TaskCompendium cohorts use ``prebuilt.import_prebuilt`` to validate and
admit their published tasks without repeating conversion. Their qualification
evidence and oversight levels describe the checks behind admission.

Legacy Snowball Smartie releases remain inventory pointers: their host-local
image locators, absent image bytes and omitted verifier material cannot be used
to execute tasks from the screened public release alone.
"""

# Build provenance for the TaskTrove cohorts below: at 71f91c2cd0 on the unmerged atlas-env-audit
# branch, datasets/tasktrove/code_contests_built_image_repair.py with
# ingest_stages/configs/tasktrove-code-contests-built-image-repair.json republishes the code-contests
# cohort, datasets/tasktrove/taco_built_image_repair.py with
# ingest_stages/configs/tasktrove-taco-built-image-repair.json requalifies taco, and
# datasets/tasktrove/puzzles_qa.py converts puzzles-qa.

from collections.abc import Callable
from dataclasses import dataclass, replace

from finestore.rl.curation import (
    IndependentQC,
    OracleValidation,
    OversightEvidence,
    OversightLevel,
    Verdict,
    huggingface_dataset_url,
)
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep

from experiments.post_training.task_curation.campaign import CampaignArtifact
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REVISION
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt, import_prebuilt
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)

TASK_TROVE_PUBLIC = "open-athena/task-trove"
TASKTROVE_UPSTREAM_URL = f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}"
TASK_TROVE_RELEASE_REVISION = "ec049a4fb541ffbe5bbccb803e826563f5718dbf"
TASK_TROVE_RELEASE_URL = f"https://huggingface.co/datasets/{TASK_TROVE_PUBLIC}/tree/{TASK_TROVE_RELEASE_REVISION}"
PUBLIC_STAGED_REVISION = "5d6a5c9cbbf1541ae7325cbdba290a102ab05ca0"
CAMPAIGN_ISSUE = "https://github.com/marin-community/marin/issues/10305"
MATHTIR_DEDUP_REPO = "open-athena/nemotron-ultra-rlvr1-math-tir-boxed-v11-dedup-20261203-v1"
MATHTIR_DEDUP_REVISION = "dddb6e9278488647988ff03e27b174c2b86bda47"
MATHTIR_DEDUP_ROWS = 1501
CAMPAIGN_RELEASE_BUILD_PATH = "Campaign Release"

STAGE3_IMAGE_CAVEAT = (
    "Container image material is host-local and excluded from the screened release, so this "
    "release is data, not a runnable task environment."
)
QUALIFICATION_IS_NOT_ADMISSION = (
    "Campaign qualification is not curation admission: use the release's own admission "
    "manifest rather than treating archived rows as approved training examples."
)


def _public_release(release: str, revision: str) -> SourceReference:
    return SourceReference(
        TASK_TROVE_PUBLIC,
        revision,
        f"https://huggingface.co/datasets/{TASK_TROVE_PUBLIC}/tree/{revision}/releases/{release}",
    )


def _pinned_blob(reference: SourceReference, member: str = "") -> str:
    """Blob URL for a pinned tree reference itself or one of its members."""
    url = reference.url.replace("/tree/", "/blob/", 1)
    return f"{url}/{member}" if member else url


def _lock_grader_count_basis(identities: int, lock_graders: int) -> str:
    """The measured Daytona basis behind a rebuilt cohort whose graders need package locks."""
    return (
        "Production snapshot_identity over every pinned published TaskSpec: "
        f"{identities} distinct agent identities. "
        "Offline Daytona factory validation refuses all "
        f"{lock_graders:,} declared package-lock graders. "
        "The declared grader environments require local execution; this cohort is Daytona-unsafe."
    )


def _rebuilt_verification(converted: int, sampled: int, *, environments: str) -> str:
    """The oversight evidence a rebuilt cohort records; ``environments`` names the sample's spread."""
    return (
        "Unverified historical reward-only sample; does not certify test execution. "
        "setup fidelity executed on all "
        f"{converted:,} converted specs at this revision (all reproduce their archive's "
        "lowered base, working directory, steps and environment variables) and verifier "
        f"liveness on {sampled} sampled tasks {environments} "
        f"({sampled} negative verdicts, reward 0.0, no infrastructure errors)"
    )


SAMPLED_PER_BASE = 20
"""The verifier sample size the rebuilt cohorts record."""

SINGLE_ENVIRONMENT_SPREAD = "drawn across the cohort's single environment"
MULTI_ENVIRONMENT_SPREAD = "across the cohort's environments"


@dataclass(frozen=True)
class _LockGraderEvidence:
    agent_identities: int
    sampled: int
    spread: str
    campaign: str
    recipe_revision: str
    level: OversightLevel
    verification: str | None = None


def _rebuilt_cohort(
    config: PrebuiltCohort,
    info: SourceInfo,
    *,
    lock_grader: _LockGraderEvidence | None = None,
) -> RlDataSource[PrebuiltCohort]:
    """Derive inventory identity, optionally adding measured lock-grader evidence."""
    return _cohort(import_prebuilt, config, info, lock_grader=lock_grader)


def _canonical_cohort(
    config: PrebuiltCohort,
    info: SourceInfo,
    *,
    lock_grader: _LockGraderEvidence | None = None,
) -> RlDataSource[PrebuiltCohort]:
    """A cohort published as canonical task specs rather than lowered envelopes."""
    return _cohort(import_canonical_prebuilt, config, info, lock_grader=lock_grader)


def _cohort(
    pipeline: Callable[[RlDataSource[PrebuiltCohort], PipelineOptions], ArtifactStep[CampaignArtifact]],
    config: PrebuiltCohort,
    info: SourceInfo,
    *,
    lock_grader: _LockGraderEvidence | None = None,
) -> RlDataSource[PrebuiltCohort]:
    """Derive inventory identity, optionally adding measured lock-grader evidence."""
    rows = config.expected_rows
    if lock_grader is not None:
        oversight = OversightEvidence(
            campaign=lock_grader.campaign,
            recipe_revision=lock_grader.recipe_revision,
            verification=lock_grader.verification
            or _rebuilt_verification(rows, lock_grader.sampled, environments=lock_grader.spread),
            level=lock_grader.level,
            reviewed=rows,
            admitted=rows,
        )
        info = replace(
            info,
            daytona_count_basis=_lock_grader_count_basis(lock_grader.agent_identities, rows),
            daytona_execution_failures=rows,
            oversight=oversight,
        )
    return RlDataSource(
        pipeline=pipeline,
        config=config,
        info=replace(info, dataset=config.dataset),
    )


# dq answer-format repair @v2: the 26 published format-repaired releases (2026.12.04).
# Each record pins the immutable Hugging Face revision the campaign published; the
# pinned manifest.json carries the row lineage, re-applied TRAIN filters and the
# conversion summary. Panel facts come from the campaign's SAMPLE evidence.


DQ_V2_GRADER_VERSION = "2026.12.04.1"
"""The grader version every dq @v2 release pins."""

DQ_V2_GOLDEN_CONTROLS_VERIFICATION = (
    "Golden grader controls on 20 sampled tasks: every reference reply scored its "
    "expected reward (20 passed, 0 failed, 0 defective, 0 unsupported, 0 infrastructure "
    "errors)"
)
"""The SAMPLE-stage golden-control record behind every golden-wired source."""

DQ_V2_NEGATIVE_CONTROLS_VERIFICATION = (
    "Negative grader controls on 20 sampled tasks: every invalid or empty submission "
    "scored zero (20 passed, 0 failed, 0 defective, 0 unsupported, 0 infrastructure "
    "errors)"
)
"""The SAMPLE-stage negative-control record behind every negative-wired source."""

DQ_V2_NO_CONTROLS_VERIFICATION = "The source declares no controls, so no grader qualification exists"
"""The openqa sources' control record: they declare no controls by design."""

DQ_V2_VERIFICATION = {
    OracleValidation.EXECUTED: DQ_V2_GOLDEN_CONTROLS_VERIFICATION,
    OracleValidation.VERIFIER_EXECUTED: DQ_V2_NEGATIVE_CONTROLS_VERIFICATION,
    OracleValidation.SKIPPED: DQ_V2_NO_CONTROLS_VERIFICATION,
}
"""The control record each oracle-validation tier rests on, so the two never disagree."""


@dataclass(frozen=True)
class _DqV2Record:
    """One dq @v2 format-repaired release: identity, pin and campaign evidence."""

    upstream_dataset: str
    upstream_name: str
    origin: SourceOrigin
    family: str
    tags: tuple[str, ...]
    notes: str
    repo: str
    revision: str
    rows: int
    recipe_revision: str
    panel_reviewed: int
    qc_method: str
    qc_verdict: Verdict
    oracle_validation: OracleValidation


DQ_V2_RELEASES: tuple[_DqV2Record, ...] = (
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-abstention",
        upstream_name="Nemotron Ultra MOPD abstention format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-abstention",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the source system prompt demands \\boxed{...}, so the appended instruction"
            " agrees and the judge and exact gate unwrap boxed replies, with the exact gate accepting both [IDK]"
            " and \\boxed{[IDK]}. (marin#12717) The release re-applies the parent retained release's conversion"
            " with the repaired answer format. The parent's TRAIN filters are re-applied (duplicate within"
            " source: 1,726)."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-abstention-20261204-v1",
        revision="b41ac32fb86367e50ca77e52d88b19a60c71e094",
        rows=2299,
        recipe_revision="12",
        panel_reviewed=98,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (98 eligible, 2 excluded): 74 good, 21 defect, 3 uncertain,"
            " 0 unavailable, 2 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-math-cot",
        upstream_name="Nemotron Ultra MOPD math CoT format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="math-answer",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the verifyit math comparator reads the last boxed expression, so the appended"
            " instruction agrees with the task text's own \\boxed{} demand. (marin#12717) The release re-applies"
            " the parent retained release's conversion with the repaired answer format. The parent's TRAIN"
            " filters are re-applied (lexical contamination: 4). 507 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 3 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-math-cot-20261204-v1",
        revision="9e73e64463361fd7a5c8464b2019fac49d119327",
        rows=3896,
        recipe_revision="12",
        panel_reviewed=79,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (79 eligible, 21 excluded): 72 good, 6 defect, 1 uncertain,"
            " 0 unavailable, 21 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-math-tir",
        upstream_name="Nemotron Ultra MOPD math tool-integrated reasoning format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="math-answer",
        tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the verifyit math comparator reads the last boxed expression, so the appended"
            " instruction agrees with the task text's own \\boxed{} demand. (marin#12717) The release re-applies"
            " the parent retained release's conversion with the repaired answer format. The parent's TRAIN"
            " filters are re-applied (lexical contamination: 6). 219 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 14 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-math-tir-20261204-v1",
        revision="51d638f5517fbf0bd48146af2250fd642ea99fe6",
        rows=5585,
        recipe_revision="12",
        panel_reviewed=93,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (93 eligible, 7 excluded): 81 good, 9 defect, 3 uncertain,"
            " 0 unavailable, 7 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-nvarc-inductive",
        upstream_name="Nemotron Ultra MOPD NVARC inductive format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="arc-agi",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: the source system prompt already demands fenced ```python code, so no"
            " competing instruction is appended and the grader reads the whole reply. (marin#12707) The release"
            " re-applies the parent retained release's conversion with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-nvarc-inductive-20261204-v1",
        revision="589a8d2295317f73b474f5a1df074dc3dc3b21e6",
        rows=2097,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 85 good, 0 defect, 0 uncertain,"
            " 15 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.GOOD,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-nvarc-transductive",
        upstream_name="Nemotron Ultra MOPD NVARC transductive format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="arc-agi",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: the source system prompt already demands an output grid, so no competing"
            " instruction is appended and the grader reads the whole reply. (marin#12707) The release re-applies"
            " the parent retained release's conversion with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-nvarc-transductive-20261204-v1",
        revision="7e6478de007032d4bdcef995845f65f96bf009e6",
        rows=2069,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 90 good, 0 defect, 0 uncertain,"
            " 10 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.GOOD,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-stem-mcqa",
        upstream_name="Nemotron Ultra MOPD STEM MCQA format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-multiple-choice",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: each row's question states its own answer format, so no instruction is"
            " appended beside it. (marin#12707) The release re-applies the parent retained release's conversion"
            " with the repaired answer format. The parent's TRAIN filters are re-applied (lexical contamination:"
            " 2)."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-stem-mcqa-20261204-v1",
        revision="748a49a6a9212eadd70a57a4c699bd3b9d370ce3",
        rows=2095,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 77 good, 23 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-mopd-stem-mcqa-rima",
        upstream_name="Nemotron Ultra MOPD STEM MCQA CoT (RIMA) format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-multiple-choice",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: each row's question states its own answer format, so no instruction is"
            " appended beside it. (marin#12707) The release re-applies the parent retained release's conversion"
            " with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-mopd-stem-mcqa-rima-20261204-v1",
        revision="ea3fcb86117083cd9c7ab724d6505cf130266e9e",
        rows=2077,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 81 good, 19 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-abstention",
        upstream_name="Nemotron Ultra RLVR1 abstention format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-abstention",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the source system prompt demands \\boxed{...}, so the appended instruction"
            " agrees and the judge and exact gate unwrap boxed replies, with the exact gate accepting both [IDK]"
            " and \\boxed{[IDK]}. (marin#12717) The release re-applies the parent retained release's conversion"
            " with the repaired answer format. The parent's TRAIN filters are re-applied (duplicate within"
            " source: 1,726)."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-abstention-20261204-v1",
        revision="16070313f07c5e18ead54c09fb0d02871ea6b7c3",
        rows=2299,
        recipe_revision="12",
        panel_reviewed=99,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (99 eligible, 1 excluded): 70 good, 26 defect, 3 uncertain,"
            " 0 unavailable, 1 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-math-cot",
        upstream_name="Nemotron Ultra RLVR1 math CoT format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="math-answer",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the verifyit math comparator reads the last boxed expression, so the appended"
            " instruction agrees with the task text's own \\boxed{} demand. (marin#12717) The release re-applies"
            " the parent retained release's conversion with the repaired answer format. The parent's TRAIN"
            " filters are re-applied (lexical contamination: 4). 507 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 3 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-math-cot-20261204-v1",
        revision="1959ba22dba91a0859824ff3bc9fd1fb83bc1bf3",
        rows=3896,
        recipe_revision="12",
        panel_reviewed=70,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (70 eligible, 30 excluded): 61 good, 7 defect, 2 uncertain,"
            " 0 unavailable, 30 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-math-tir",
        upstream_name="Nemotron Ultra RLVR1 math tool-integrated reasoning format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="math-answer",
        tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the verifyit math comparator reads the last boxed expression, so the appended"
            " instruction agrees with the task text's own \\boxed{} demand. (marin#12717) The release re-applies"
            " the parent retained release's conversion with the repaired answer format. The parent's TRAIN"
            " filters are re-applied (lexical contamination: 6). 219 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 14 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-math-tir-20261204-v1",
        revision="af2b0151574ea781d143900ac9e9154c4c97d7ea",
        rows=5585,
        recipe_revision="12",
        panel_reviewed=92,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (92 eligible, 8 excluded): 77 good, 12 defect, 2 uncertain,"
            " 1 unavailable, 8 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-nvarc-inductive",
        upstream_name="Nemotron Ultra RLVR1 NVARC inductive format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="arc-agi",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: the source system prompt already demands fenced ```python code, so no"
            " competing instruction is appended and the grader reads the whole reply. (marin#12707) The release"
            " re-applies the parent retained release's conversion with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-nvarc-inductive-20261204-v1",
        revision="713ad1940b1ee5e197a4dd5b6f83bbf5ad72fb4d",
        rows=2097,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 83 good, 0 defect, 0 uncertain,"
            " 17 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.GOOD,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-nvarc-transductive",
        upstream_name="Nemotron Ultra RLVR1 NVARC transductive format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="arc-agi",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: the source system prompt already demands an output grid, so no competing"
            " instruction is appended and the grader reads the whole reply. (marin#12707) The release re-applies"
            " the parent retained release's conversion with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-nvarc-transductive-20261204-v1",
        revision="733f0a577578895ead4d793454eb683666110646",
        rows=2069,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 91 good, 0 defect, 0 uncertain,"
            " 9 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.GOOD,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-stem-mcqa",
        upstream_name="Nemotron Ultra RLVR1 STEM MCQA format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-multiple-choice",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: each row's question states its own answer format, so no instruction is"
            " appended beside it. (marin#12707) The release re-applies the parent retained release's conversion"
            " with the repaired answer format. The parent's TRAIN filters are re-applied (lexical contamination:"
            " 2)."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-stem-mcqa-20261204-v1",
        revision="0f15606373df08a70dd3c94a26a15cf477897bdd",
        rows=2095,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 74 good, 26 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr1-stem-mcqa-rima",
        upstream_name="Nemotron Ultra RLVR1 STEM MCQA CoT (RIMA) format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-multiple-choice",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: each row's question states its own answer format, so no instruction is"
            " appended beside it. (marin#12707) The release re-applies the parent retained release's conversion"
            " with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr1-stem-mcqa-rima-20261204-v1",
        revision="6fa9b2a2624ea9e501cb2a947b361bfc1e55be85",
        rows=2077,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 78 good, 22 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-abstention",
        upstream_name="Nemotron Ultra RLVR2 abstention format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-abstention",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the source system prompt demands \\boxed{...}, so the appended instruction"
            " agrees and the judge and exact gate unwrap boxed replies, with the exact gate accepting both [IDK]"
            " and \\boxed{[IDK]}. (marin#12717) The release re-applies the parent retained release's conversion"
            " with the repaired answer format. The parent's TRAIN filters are re-applied (duplicate within"
            " source: 1,726)."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-abstention-20261204-v1",
        revision="61ae6eb08ff44c7bb1302bbb161edb5b61161994",
        rows=2299,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 81 good, 18 defect, 1"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-math-cot",
        upstream_name="Nemotron Ultra RLVR2 math CoT format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="math-answer",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the verifyit math comparator reads the last boxed expression, so the appended"
            " instruction agrees with the task text's own \\boxed{} demand. (marin#12717) The release re-applies"
            " the parent retained release's conversion with the repaired answer format. The parent's TRAIN"
            " filters are re-applied (lexical contamination: 4). 507 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 3 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-math-cot-20261204-v1",
        revision="95d698d1a40a0724d579face02c21033645b281a",
        rows=3896,
        recipe_revision="12",
        panel_reviewed=80,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (80 eligible, 20 excluded): 74 good, 6 defect, 0 uncertain,"
            " 0 unavailable, 20 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-math-tir",
        upstream_name="Nemotron Ultra RLVR2 math tool-integrated reasoning format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="math-answer",
        tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Boxed answer format: the verifyit math comparator reads the last boxed expression, so the appended"
            " instruction agrees with the task text's own \\boxed{} demand. (marin#12717) The release re-applies"
            " the parent retained release's conversion with the repaired answer format. The parent's TRAIN"
            " filters are re-applied (lexical contamination: 6). 219 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 14 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-math-tir-20261204-v1",
        revision="bbf665b250b6bae3c05d954b0ce9c020df532654",
        rows=5585,
        recipe_revision="12",
        panel_reviewed=93,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (93 eligible, 7 excluded): 81 good, 9 defect, 1 uncertain,"
            " 2 unavailable, 7 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-nvarc-inductive",
        upstream_name="Nemotron Ultra RLVR2 NVARC inductive format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="arc-agi",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: the source system prompt already demands fenced ```python code, so no"
            " competing instruction is appended and the grader reads the whole reply. (marin#12707) The release"
            " re-applies the parent retained release's conversion with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-nvarc-inductive-20261204-v1",
        revision="03e50c3761d2d8415489f5fa2c0b651c60ffd5b4",
        rows=2097,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 80 good, 1 defect, 0 uncertain,"
            " 19 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-nvarc-transductive",
        upstream_name="Nemotron Ultra RLVR2 NVARC transductive format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="arc-agi",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: the source system prompt already demands an output grid, so no competing"
            " instruction is appended and the grader reads the whole reply. (marin#12707) The release re-applies"
            " the parent retained release's conversion with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-nvarc-transductive-20261204-v1",
        revision="6c0695da5d85b7b1ebff3771f3400c9ea6733283",
        rows=2069,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 84 good, 1 defect, 1 uncertain,"
            " 14 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-stem-mcqa",
        upstream_name="Nemotron Ultra RLVR2 STEM MCQA format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-multiple-choice",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: each row's question states its own answer format, so no instruction is"
            " appended beside it. (marin#12707) The release re-applies the parent retained release's conversion"
            " with the repaired answer format. The parent's TRAIN filters are re-applied (lexical contamination:"
            " 2)."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-stem-mcqa-20261204-v1",
        revision="11e97ef44f23c2c8e17f5dc2871f76a963e8ef40",
        rows=2095,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 64 good, 36 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-rlvr2-stem-mcqa-rima",
        upstream_name="Nemotron Ultra RLVR2 STEM MCQA CoT (RIMA) format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="qa-multiple-choice",
        tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release"),
        notes=(
            "Stated answer format: each row's question states its own answer format, so no instruction is"
            " appended beside it. (marin#12707) The release re-applies the parent retained release's conversion"
            " with the repaired answer format."
        ),
        repo="open-athena/dq-repair-format-v2-rlvr2-stem-mcqa-rima-20261204-v1",
        revision="2a36896d1604e01504f3f356284e5ef88089053d",
        rows=2077,
        recipe_revision="12",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 88 good, 11 defect, 1"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-hendrycks-math",
        upstream_name="EleutherAI/hendrycks_math format-repaired release",
        origin=SourceOrigin.ELEUTHERAI,
        family="math-answer",
        tags=("rlvr", "single-turn", "license:mit", "gym/aime", "campaign-release"),
        notes=(
            "Boxed answer format: the tasks declare the boxed answer format the math comparator grades, so the"
            " appended instruction agrees with the task text's own demand. The release re-applies the parent"
            " retained release's conversion with the repaired answer format. The parent's TRAIN filters are"
            " re-applied (lexical contamination: 39). 5 parent row(s) fail closed on their own reference (reward"
            " zero against their positive control) and are not carried."
        ),
        repo="open-athena/dq-repair-format-v2-hendrycks-math-20261204-v1",
        revision="f7a975798f65cf09b79e83ccb2bc5f4b32ecace0",
        rows=1700,
        recipe_revision="3",
        panel_reviewed=99,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (99 eligible, 1 excluded): 98 good, 2 defect, 0 uncertain,"
            " 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-knowledge-openqa",
        upstream_name="laion/nemotron-gym-knowledge-openqa-v4 format-repaired release",
        origin=SourceOrigin.TASKTROVE,
        family="qa-short-answer",
        tags=("agentic", "multi-turn", "campaign-release"),
        notes=(
            "Stated answer format: the converter strips the boxed demand lines from the task body so plain short"
            " answers reach the LLM judge. (marin#12713) The release re-applies the parent retained release's"
            " conversion with the repaired answer format. 1 parent row(s) fail closed on their own reference"
            " (reward zero against their positive control) and are not carried. 44 row(s) the parent census"
            " undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-knowledge-openqa-20261204-v1",
        revision="b96c9a78a2ad9343a5206a2d92db5f6a2001478d",
        rows=122357,
        recipe_revision="7",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 72 good, 28 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.SKIPPED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-science-openqa",
        upstream_name="laion/nemotron-gym-science-so-openq-v3 format-repaired release",
        origin=SourceOrigin.TASKTROVE,
        family="llm-judge-freeform",
        tags=("agentic", "multi-turn", "campaign-release"),
        notes=(
            "Stated answer format: the rows state their own answer contract in one-off phrasings, so no"
            " instruction is appended beside it. (marin#12713) The release re-applies the parent retained"
            " release's conversion with the repaired answer format. 1 parent row(s) fail closed on their own"
            " reference (reward zero against their positive control) and are not carried. 1 row(s) the parent"
            " census undercounted are carried; their conversion is unchanged."
        ),
        repo="open-athena/dq-repair-format-v2-science-openqa-20261204-v1",
        revision="fb95e8768bca8c0c3ede6b9e45cb5c8199beff42",
        rows=150644,
        recipe_revision="7",
        panel_reviewed=100,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (100 eligible, 0 excluded): 75 good, 25 defect, 0"
            " uncertain, 0 unavailable, 0 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.SKIPPED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-cascade-2-multi-domain-rl",
        upstream_name="Nemotron Cascade-2 RL data multi-domain format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="mixed",
        tags=("license:odc-by", "campaign-release"),
        notes=(
            "Stated answer format: the rows state their own answer contract, so no competing instruction is"
            " appended. (marin#12714) The release re-applies the parent retained release's conversion with the"
            " repaired answer format. The parent's TRAIN filters are re-applied (lexical contamination: 3)."
        ),
        repo="open-athena/dq-repair-format-v2-cascade-2-multi-domain-rl-20261204-v1",
        revision="613efea5a57d1be74c01411dbde5898847a0c38f",
        rows=12903,
        recipe_revision="2026.12.03.1",
        panel_reviewed=72,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (72 eligible, 28 excluded): 52 good, 20 defect, 0"
            " uncertain, 0 unavailable, 28 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
    ),
    _DqV2Record(
        upstream_dataset="dq-repair-format-v2-cascade-2-mopd",
        upstream_name="Nemotron Cascade-2 RL data MOPD format-repaired release",
        origin=SourceOrigin.NEMOTRON,
        family="mixed",
        tags=("license:odc-by", "campaign-release"),
        notes=(
            "Stated answer format: the rows state their own answer contract, so no competing instruction is"
            " appended. (marin#12714) The release re-applies the parent retained release's conversion with the"
            " repaired answer format. The parent's TRAIN filters are re-applied (lexical contamination: 9)."
        ),
        repo="open-athena/dq-repair-format-v2-cascade-2-mopd-20261204-v1",
        revision="6ee6592e1b62d8ad20a0a73b09fc19a46f1d65de",
        rows=3698,
        recipe_revision="2026.12.03.1",
        panel_reviewed=68,
        qc_method=(
            "Campaign SAMPLE panel of 100 drawn rows (68 eligible, 32 excluded): 58 good, 10 defect, 0"
            " uncertain, 0 unavailable, 32 unusable; panel status trust"
        ),
        qc_verdict=Verdict.SOME_ISSUES,
        oracle_validation=OracleValidation.VERIFIER_EXECUTED,
    ),
)


def _dq_v2_sources() -> list[RlDataSource]:
    """The dq answer-format repair @v2 retained releases, as inventory entries."""
    sources: list[RlDataSource] = []
    for record in DQ_V2_RELEASES:
        dataset = SourceReference(
            record.repo,
            record.revision,
            huggingface_dataset_url(record.repo, record.revision),
        )
        sources.append(
            RlDataSource(
                info=SourceInfo(
                    data_restriction=DataRestriction.OPEN,
                    upstream_dataset=record.upstream_dataset,
                    upstream_name=record.upstream_name,
                    subset=None,
                    build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                    origin=record.origin,
                    family=record.family,
                    tags=record.tags,
                    notes=(f"{record.notes} {record.rows:,} rows at grader version " f"{DQ_V2_GRADER_VERSION}."),
                    dataset=dataset,
                    independent_qc=IndependentQC(
                        verdict=record.qc_verdict,
                        method=record.qc_method,
                        reviewed=record.panel_reviewed,
                        evidence_url=_pinned_blob(dataset, "manifest.json"),
                    ),
                    oracle_validation=record.oracle_validation,
                    oversight=OversightEvidence(
                        campaign="dq answer-format repair",
                        recipe_revision=record.recipe_revision,
                        verification=DQ_V2_VERIFICATION[record.oracle_validation],
                        level=(
                            OversightLevel.SAMPLE
                            if record.oracle_validation is not OracleValidation.SKIPPED
                            else OversightLevel.NONE
                        ),
                        reviewed=record.panel_reviewed,
                        admitted=record.panel_reviewed,
                    ),
                )
            )
        )
    return sources


def sources() -> list[RlDataSource]:
    calibforge = _public_release("smartie-continuation-20261016/calibforge", "6a6429ccba098e11ea9f6297a70cb43a34670c0f")
    shared_v2 = _public_release("calibforge-shared-20261017-v2", "3b6c5b5533f1b702163f365b7ce869b834cb2994")
    swesmith = _public_release("smartie-continuation-20261016/swesmith", "0e8137a6a1eca1e2c8c12eeb90a16c5d7f1f750c")
    staged_v1 = _public_release("smartie-swesmith-staged-v1", PUBLIC_STAGED_REVISION)
    staged_v2 = _public_release("smartie-swesmith-staged-v2", PUBLIC_STAGED_REVISION)
    mathtir_dedup = SourceReference(
        MATHTIR_DEDUP_REPO,
        MATHTIR_DEDUP_REVISION,
        huggingface_dataset_url(MATHTIR_DEDUP_REPO, MATHTIR_DEDUP_REVISION),
    )
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-admitted",
                upstream_name="Snowball Smartie CalibForge admitted cohort",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "deprecated"),
                daytona_snapshot_count=2205,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned payloads; each task names its own "
                    "registry image (2,205 distinct docker_image references)"
                ),
                notes=(
                    "2,205 quality-admitted CalibForge tasks. Deprecated: every task names its own "
                    "prebuilt registry image in task.toml, so running the cohort provisions one "
                    "Daytona snapshot per task — 2,205 distinct images across 2,205 tasks on the "
                    "pinned release payloads, far beyond the ten-snapshot budget. Oracle solution "
                    "execution was also skipped, so successful execution is not certified, and the "
                    "pinned release manifest records the cohort as not published. A snapshot-safe "
                    "rebuild from these candidates is planned. See the campaign report: " + CAMPAIGN_ISSUE
                ),
                dataset=calibforge,
                independent_qc=IndependentQC(
                    verdict=Verdict.SOME_ISSUES,
                    method="release quality review accepted the task text; oracle execution skipped and "
                    "privacy, split and overlap checks remain before publication",
                    reviewed=2205,
                    admitted=2205,
                    evidence_url=_pinned_blob(calibforge, "manifest.json"),
                ),
                oracle_validation=OracleValidation.SKIPPED,
            )
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="calibforge-v1-rebuilt",
                version="2026.12.04.1",
                repo="open-athena/calibforge-v3-rebuilt-taskcompendium-20261204",
                revision="41eb4e300b959ab388d6788619dcb896aa6dd79d",
                expected_rows=1347,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-rebuilt-v1",
                upstream_name="Snowball Smartie CalibForge rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=7,
                daytona_count_basis=(
                    "production snapshot_identity over the V3 lowered task specs at the pinned revision: "
                    "1,347 specs, seven distinct identities, zero snapshot-build failures (release README)"
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                oversight=OversightEvidence(
                    campaign="Snowball Smartie RL",
                    recipe_revision=(
                        "experiments/post_training/task_curation/calibforge_rebuild.py @ "
                        "b23070b880a7e17b8d15031e841735eda110aa09 (PR #12758)"
                    ),
                    verification=(
                        "Release README qualification: 50 stratified untouched workspaces graded through the "
                        "rollout engine with Daytona machines; 48 graded exactly 0 with 491 executed tests "
                        "recorded through the artifact path, zero pristine 1.0s; the policy leg produced "
                        "graded 1.0s with tool calls and byte-diffed workspaces. Ten defect tasks excluded."
                    ),
                    reviewed=1347,
                    admitted=1347,
                    level=OversightLevel.NONE,
                ),
                notes=(
                    "1,347 CalibForge V3 rebuilt tasks (2026-12-04 lowered TaskCompendium release) "
                    "updating smartie-calibforge-rebuilt-v1 in place. The V3 rebuild excludes the ten "
                    "defect tasks that kept V1 out of the mix; importer_revision 5."
                ),
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="nl2bash-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/nl2bash-v1-rebuilt-taskcompendium-20261111",
                revision="1be6be13a89ab3ef30c7390ca2f29d7b9eeb40dd",
                expected_rows=1498,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-nl2bash-rebuilt-v1",
                upstream_name="TaskTrove nl2bash rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "language:bash", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "1,498 nl2bash tasks converted to run in the environment their archives specify: the "
                    "ubuntu:24.04 recipe each task ships is lowered onto the digest-pinned base and its RUN "
                    "steps replay as setup commands, one distinct environment across the cohort. Measured "
                    "at the pinned upstream revision "
                    f"DCAgent2__nl2bash-tasks-cleaned-oracle-v2 @ {TASKTROVE_REVISION}: "
                    "zero refusals, zero substitutions. Withdrawn reward-only claim: setup fidelity "
                    f"matches on all 1,498 rows and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled verifiers return "
                    "a negative verdict on an empty submission at this revision. The repository is private "
                    "pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=SINGLE_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/nl2bash.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="codeforces-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-codeforces-v1-taskcompendium-20261112",
                revision="05167566303b67a1adea08743d26c39101c5c30a",
                expected_rows=9745,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-codeforces-rebuilt-v1",
                upstream_name="TaskTrove codeforces rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="competitive-programming",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "9,745 codeforces tasks converted to run in the environment their archives specify: "
                    "the ubuntu:24.04 recipe each task ships is lowered onto the digest-pinned base and "
                    "its RUN steps replay as setup commands, one distinct environment across the cohort, "
                    "measured at the pinned upstream revision laion__codeforces-v3 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. 240 rows are "
                    "refused as null graders and 15 for gold leaked into the instruction; refused rows "
                    "are the conversion's own reviewed outcome classes. Withdrawn reward-only claim: setup "
                    f"fidelity matches on every converted row and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled "
                    "verifiers return a negative verdict on an empty submission. The repository is private "
                    "pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=SINGLE_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/code.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="competitive-coding-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-competitive-coding-v1-taskcompendium-20261112",
                revision="5a7b7a75eb32901947157e39516a15d894db332b",
                expected_rows=13973,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-competitive-coding-rebuilt-v1",
                upstream_name="TaskTrove competitive-coding rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="competitive-programming",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "13,973 competitive-coding tasks converted to run in the environment their archives "
                    "specify: the ubuntu:24.04 recipe each task ships is lowered onto the digest-pinned "
                    "base and its RUN steps replay as setup commands, one distinct environment across the "
                    "cohort, measured at the pinned upstream revision "
                    f"laion__nemotron-gym-competitive-coding-v2 @ {TASKTROVE_REVISION} "
                    "with zero substitutions. 1,739 rows are refused for gold leaked into the instruction "
                    "and one as a reviewed defect; refused rows are the conversion's own reviewed outcome "
                    "classes. Withdrawn reward-only claim: setup fidelity matches on every converted row "
                    f"and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled verifiers return a negative verdict on an"
                    "empty submission. "
                    "The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=SINGLE_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/code.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="curriculum-easy-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-curriculum-easy-v1-taskcompendium-20261112",
                revision="4151b071dbb38df532b38c7de1becb12ca1e0f73",
                expected_rows=505,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-curriculum-easy-rebuilt-v1",
                upstream_name="TaskTrove curriculum-easy rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=2,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "505 curriculum-easy tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_curriculum-easy @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=2,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="curriculum-medium-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-curriculum-medium-v1-taskcompendium-20261112",
                revision="db17ab9b01d960d01f7a75c3d1d896504ceaf9fa",
                expected_rows=488,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-curriculum-medium-rebuilt-v1",
                upstream_name="TaskTrove curriculum-medium rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "488 curriculum-medium tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_curriculum-medium-v2 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="e2egit-v2-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-e2egit-v2-taskcompendium-20261112",
                revision="dd34672091d917c96c922fd2ebf0d583a1dfc5b9",
                expected_rows=477,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-e2egit-v2-rebuilt",
                upstream_name="TaskTrove e2egit-v2 rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "477 e2egit-v2 tasks preserve their archived environment, lowered onto its digest-pinned base. "
                    f"The upstream is DCAgent__exp_rpt_e2egit-v2 at {TASKTROVE_REVISION}; "
                    "ten reviewed source defects remain excluded. The private release includes setup and liveness "
                    "evidence, retained rejections, and an explicit durable compiler grader lock. "
                    "Qualification uses an empty submission; no oracle or model-quality run is claimed. "
                    "Daytona execution remains untested"
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py version 8; verifyit @ f0155c1143",
                level=OversightLevel.NONE,
                verification="Unverified historical reward-only sample; does not certify test execution. "
                "setup fidelity compared on all 477 converted specs against their native archives; "
                "the sole shared setup recipe executed successfully with real package installation. "
                "Production grading with COMPILER_GRADER_PACKAGES, build identity "
                "42bb937b102dd758b4d1210769750d7e259a036169ef1458d11821809118888b, "
                "returned 20 negative verdicts (reward 0.0, no infrastructure errors) on the seed-0 sample. "
                "Evidence is published beside tasks.parquet at the pinned revision",
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="e2egit-large-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-e2egit-large-v1-taskcompendium-20261112",
                revision="4bdaeaaf069eb6ad7b0a716d445e9e789f37a758",
                expected_rows=4993,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-e2egit-large-rebuilt-v1",
                upstream_name="TaskTrove e2egit-large rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "4,993 e2egit-large tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision DCAgent__exp_rpt_e2egit-large @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="multifile-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-multifile-v1-taskcompendium-20261112",
                revision="5accbb5851dc5774a05424aa7d22f995cbfd7e34",
                expected_rows=4842,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-multifile-rebuilt-v1",
                upstream_name="TaskTrove multifile rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "4,842 multifile tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision DCAgent__exp_rpt_multifile-v3 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="pymethods2test-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-pymethods2test-v1-taskcompendium-20261112",
                revision="f6a20442763e152ec662483dc0ee1476caa6d541",
                expected_rows=500,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-pymethods2test-rebuilt-v1",
                upstream_name="TaskTrove pymethods2test rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "500 pymethods2test tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_pymethods2test-v3 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="pymethods2test-large-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-pymethods2test-large-v1-taskcompendium-20261112",
                revision="a9ed5c72ade6670853fc28af8bf1b59541d3827c",
                expected_rows=4990,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-pymethods2test-large-rebuilt-v1",
                upstream_name="TaskTrove pymethods2test-large rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "4,990 pymethods2test-large tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_pymethods2test-large-v2 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="stack-pytest-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-stack-pytest-v1-taskcompendium-20261112",
                revision="f6909b5b5fe8d207fb442f24d4140556431d02a3",
                expected_rows=492,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-stack-pytest-rebuilt-v1",
                upstream_name="TaskTrove stack-pytest rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "492 stack-pytest tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_stack-pytest-v2 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="unitsyn-python-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-unitsyn-python-v1-taskcompendium-20261112",
                revision="3ed40d26a51c8ca0cf26c15cc84316409534a937",
                expected_rows=4991,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-unitsyn-python-rebuilt-v1",
                upstream_name="TaskTrove unitsyn-python rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "4,991 unitsyn-python tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_unitsyn-python-v4 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="unitsyn-python-large-v1-rebuilt",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-unitsyn-python-large-v1-taskcompendium-20261112",
                revision="3a64ac3ed258bd184c24c24e7c7578f64142c180",
                expected_rows=4991,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-unitsyn-python-large-rebuilt-v1",
                upstream_name="TaskTrove unitsyn-python-large rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "4,991 unitsyn-python-large tasks converted to run in their archived environment, lowered onto "
                    "the digest-pinned base, measured at the pinned upstream revision "
                    "DCAgent__exp_rpt_unitsyn-python-large-v2 @ "
                    f"{TASKTROVE_REVISION} with zero substitutions. Qualified without "
                    f"oracles: per-row setup fidelity matches and {SAMPLED_PER_BASE} of {SAMPLED_PER_BASE} sampled"
                    "verifiers return a "
                    "negative verdict on an empty submission. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=SAMPLED_PER_BASE,
                spread=MULTI_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas",
                recipe_revision="datasets/tasktrove/python_tests.py @ e6be97168d",
                level=OversightLevel.NONE,
            ),
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-shared-v2",
                upstream_name="Snowball Smartie repaired CalibForge shared environment v2",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "deprecated"),
                daytona_snapshot_count=23,
                daytona_count_basis=(
                    "campaign provisioning record snapshot-capacity-check.json (the public lowered "
                    "payloads carry no resource shapes and pin only two verifier contexts)"
                ),
                notes=(
                    "324 environment-admitted CalibForge tasks split 259 train / 65 validation. "
                    "Deprecated pending the snapshot-safe CalibForge rebuild: the campaign's "
                    "provisioning records (snapshot-capacity-check) report the cohort needing 23 "
                    "image/resource snapshot variants (19 on the retained training slice), over "
                    "the ten-snapshot budget. The public lowered payloads pin only two verifier "
                    "contexts and carry no per-task resource shapes, so the variants are invisible "
                    "there; admission checks cover fixture equivalence and setup and verifier "
                    "execution, and oracle solution execution was waived."
                ),
                dataset=shared_v2,
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method="fixture equivalence plus setup and verifier execution admission checks; "
                    "oracle solution execution waived",
                    reviewed=2205,
                    admitted=324,
                    evidence_url=_pinned_blob(shared_v2, "manifest.json"),
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-swesmith-admitted",
                upstream_name="Snowball Smartie SWE-Smith admitted cohort",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", "campaign-release"),
                daytona_snapshot_count=5,
                daytona_count_basis="shellbox-identity over the pinned tasks.parquet build contexts",
                notes=(
                    "8,045 quality-admitted SWE-Smith tasks. The release keeps only tasks that passed "
                    "the Daytona oracle and a Good quality verdict; quality review is not a "
                    "model-solving accuracy claim, and campaign-specific train and validation splits "
                    "remain in the private archive. Tasks share five build contexts (two FROM bases, "
                    "floating python:3.10/3.11-bookworm tags), so a run provisions five snapshots; "
                    "the campaign's capacity check budgets all five."
                ),
                dataset=swesmith,
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method="every retained task passed Daytona oracle execution and a Good quality verdict",
                    reviewed=8045,
                    admitted=8045,
                    evidence_url=_pinned_blob(swesmith, "manifest.json"),
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-swesmith-staged-v1",
                upstream_name="Snowball Smartie staged SWE-Smith Stage 1 cohort",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", "campaign-release"),
                notes=(
                    "1,683 setup-branch parents from qualified repositories, retained as 1,699 staged "
                    "variants. Stage 1 tests repository and workspace readiness, not issue repair. The "
                    "verifier inspects actual checkout state and rejects upstream defaults and wrong "
                    "branches. The public release is screened to agent-visible instructions; execution "
                    "and verifier materials remain host-local. "
                    + QUALIFICATION_IS_NOT_ADMISSION
                    + " "
                    + STAGE3_IMAGE_CAVEAT
                ),
                dataset=staged_v1,
                independent_qc=IndependentQC(
                    verdict=Verdict.UNKNOWN,
                    method="Stage 1 workspace-readiness verification; the release makes no task-quality claim",
                    reviewed=1699,
                    evidence_url=_pinned_blob(staged_v1, "manifest.json"),
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-swesmith-staged-v2",
                upstream_name="Snowball Smartie staged SWE-Smith Stage 3 handoffs",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", "campaign-release"),
                notes=(
                    "778 repair handoffs from 600 parents: 600 complete and 178 partial, retained as "
                    "762 train / 16 validation. Complete handoffs start from repaired code that passed "
                    "the original required tests; partials start from partially repaired code with a "
                    "witnessed remaining failure that the known repair clears. Stage 3 was not used in "
                    "run 2026.10.19.57. The public release is screened to agent-visible instructions; "
                    "execution and verifier materials remain host-local. "
                    + QUALIFICATION_IS_NOT_ADMISSION
                    + " "
                    + STAGE3_IMAGE_CAVEAT
                ),
                dataset=staged_v2,
                independent_qc=IndependentQC(
                    verdict=Verdict.SOME_ISSUES,
                    method="Stage 3 handoff verification against required tests; 178 of 778 handoffs are partial "
                    "and none were used in run 2026.10.19.57",
                    reviewed=778,
                    evidence_url=_pinned_blob(staged_v2, "manifest.json"),
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="nemotron-ultra-math-tir-boxed-v11-dedup",
                upstream_name="Nemotron Ultra math_tir v11 de-duplicated campaign release",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.NEMOTRON,
                family="math-answer",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release"),
                notes=(
                    "1,501 first-of-group survivors of the math_tir Boxed v11 release "
                    "(open-athena/nemotron-ultra-rlvr1-math-tir-boxed-v11-20261202-v1 @ "
                    "932028430a8a3c8319858a4d0ca313b0da33c7fd, 5,591 rows), dropping 4,090 exact "
                    "upstream repeats Nemotron-RL-Ultra-Training-Blends publishes under different "
                    "provenance. Rows are grouped by the taskcompendium deduplication_key and the "
                    "first row of each group in source order is kept, with every survivor's bytes "
                    "unchanged. Selection-time dedup previously collapsed the release to the same "
                    "1,501 tasks, so the training population is unchanged. Nine of the 40 parent "
                    "rows that fail closed on their own reference (reward 0 against their positive "
                    "control) survive deduplication. The release manifest and "
                    "per-group lineage receipts record the kept and dropped rows."
                ),
                dataset=mathtir_dedup,
                independent_qc=IndependentQC(
                    verdict=Verdict.SOME_ISSUES,
                    method="read-back verification of the pinned release (sha256, row count, TaskSpec parse, "
                    "row checksums) plus the parent v11 conversion checks and positive-control sweep; "
                    "no independent model review of the task text",
                    reviewed=MATHTIR_DEDUP_ROWS,
                    admitted=MATHTIR_DEDUP_ROWS,
                    evidence_url=_pinned_blob(mathtir_dedup, "manifest.json"),
                ),
            )
        ),
        *_dq_v2_sources(),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="code-contests-built-image",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-code-contests-taskcompendium-20261112",
                revision="5b43c6f4c2322a5808e4dbdfaf4f0052037d3607",
                expected_rows=8222,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-code-contests-built-image",
                upstream_name="tasktrove-code-contests-built-image",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="competitive-programming",
                tags=("language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production daytona_identity, Harbor machine_spec and Shellbox snapshot_identity over "
                    "all 8222 specs: one identity across actor and grader, at 2 CPU / 4096 MB / 10240 MB. "
                    "Zero identity failures and execution-requirement refusals; within the ten-identity budget"
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "Excluded: the pinned payload reads only numeric rewards and can hide verifier failures. "
                    "8,222 tasks retain the built output of their archived environment for both actor and grader."
                ),
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="taco-built-image",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-taco-taskcompendium-20261112",
                revision="c96a95bc94e4824fae425811f246501f64abfadd",
                expected_rows=5116,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-taco-built-image",
                upstream_name="tasktrove-taco-built-image",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="competitive-programming",
                tags=("language:python", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production daytona_identity, Harbor machine_spec and Shellbox snapshot_identity over "
                    "all 5116 specs: one identity across actor and grader, at 2 CPU / 4096 MB / 10240 MB. "
                    "Zero identity failures and execution-requirement refusals; within the ten-identity budget"
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "5,116 tasks retain the built output of their archived environment for both actor and grader "
                    "(converter version 3; pending Stage 6 runtime verification)."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-puzzles-qa",
                version="2026.11.14.1",
                repo="open-athena/tasktrove-puzzles-taskcompendium-20261114",
                revision="adfcbd4a8ddefc9e69febc91931c08ba03372bad",
                expected_rows=6921,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-puzzles-qa",
                upstream_name="tasktrove-puzzles-qa",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="math-answer",
                tags=("rlvr", "qa-format-repair", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                notes=(
                    "QA-format repair of TaskTrove:laion__all-puzzles-v2 (6,921 retained tasks): non-agentic "
                    "one-message conversation tasks graded in process by the pinned Verifyit exact/math grader."
                ),
            ),
        ),
        # RL Data Atlas QA campaigns: four TaskTrove math cohorts privately published after
        # conversion-fidelity, grader-soundness and blinded-reference review. The builder is
        # datasets/tasktrove/math.py version 3 (archive open-thoughts/TaskTrove @ 02923004846e);
        # each pinned revision's build.json records the measured rejections, dedup collapse and
        # row counts, and the evidence strings carry the measured results.
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-math_oracle-qa",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-math_oracle-taskcompendium-20261112",
                revision="1ac3735fcbd85bb059053b37d1c5891622e4fc5a",
                expected_rows=57424,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-math_oracle-qa",
                upstream_name="math_oracle",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="math-answer",
                tags=("rlvr", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                notes=(
                    "Scalar sympy compare with hidden gold references. All 57,777 rows re-converted "
                    "row-by-row against the archive with zero discrepancies; 353 rows whose typed "
                    "references the production math-verify parser rejects are excluded at admission. "
                    "Contained grader controls on the 24-task seeded sample: golden 23/24 (the failing "
                    "task is the unparseable-reference row, now rejected), empty 24/24, wrong 24/24. "
                    "Blinded review: 19/19 solved cases agree. The pinned cohort revision was "
                    "downloaded back and every task hash re-validated."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-math_stack-qa",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-math_stack-taskcompendium-20261112",
                revision="2cef971f0e6de40011aa5b5a423aca97be27cac7",
                expected_rows=110604,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-math_stack-qa",
                upstream_name="math_stack",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="math-answer",
                tags=("rlvr", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                notes=(
                    "Typed sympy comparison with per-task oracle. All 110,730 rows re-converted "
                    "row-by-row against the archive (the single pre-existing reviewed defect "
                    "unchanged); 125 rows whose typed references the production math-verify parser "
                    "rejects are excluded at admission. Contained grader controls on the 24-task "
                    "seeded sample: 72/72. Blinded review: 20/20 solved cases agree. The pinned "
                    "cohort revision was downloaded back and every task hash re-validated."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-math_openreasoning-qa",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-math_openreasoning-taskcompendium-20261112",
                revision="af81284226c98852a60e0946ec084867e22875e1",
                expected_rows=42621,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-math_openreasoning-qa",
                upstream_name="math_openreasoning",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="math-answer",
                tags=("rlvr", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                notes=(
                    "Open-reasoning problems with a rigorous scalar/interval/set/tuple/equation "
                    "verifier and oracle. All 42,636 rows re-converted row-by-row against the archive "
                    "with zero discrepancies; 15 rows whose typed references the production "
                    "math-verify parser rejects are excluded at admission. Contained grader "
                    "controls on the 24-task seeded sample: 72/72. Blinded review: 16/16 addressed "
                    "cases agree; 2 sampled rows carry suspected conversion defects (statements "
                    "unanswerable as converted), recorded in the audit evidence. The pinned cohort "
                    "revision was downloaded back and every task hash re-validated."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-math_prism-qa",
                version="2026.11.12.1",
                repo="open-athena/tasktrove-math_prism-taskcompendium-20261112",
                revision="ddb6f6cc8dbb09638d496739ab204b3ba5c6c37e",
                expected_rows=2221,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-math_prism-qa",
                upstream_name="math_prism",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=f"https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/{TASKTROVE_REVISION}",
                family="math-answer",
                tags=("rlvr", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                notes=(
                    "Symbolic exact compare with hidden gold references. All 2,404 rows re-converted "
                    "row-by-row against the archive with zero discrepancies; 2 rows whose typed "
                    "references the production math-verify parser rejects are excluded at "
                    "admission and 181 exact duplicates collapse under the pipeline dedup key, "
                    "2,221 retained. Contained grader controls on the 24-task seeded sample: 72/72. "
                    "Blinded review of 20 seeded cases: 8 solvable blind; after adjudication all 8 "
                    "references verified correct (3 solver errors on the reviewer's side, each "
                    "confirmed by independent recomputation), 12 cases unsolved blind so their "
                    "references remain unverified by this method. The pinned cohort revision was "
                    "downloaded back and every task hash re-validated."
                ),
            ),
        ),
        # The taskspec re-pin of the SWE-smith verifier repair campaign: the same upstream
        # content converted by harbor-cohort-taskspec-v1 with built executable graders, per-task
        # byte and grader identity verified against the prior conversion output. The prior
        # release's qualification evidence stays at its revisions and in the atlas branch's
        # declaration history.
        _canonical_cohort(
            config=PrebuiltCohort(
                name="swesmith-verifier-repaired-v5",
                version="harbor-cohort-taskspec-v1",
                repo="open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g",
                revision="aab66e36193afed777ceea90bf04e2001f2cf11e",
                expected_rows=7016,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="swesmith-verifier-repaired-v5",
                upstream_name="swesmith-verifier-repaired-v5",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                upstream_url=TASKTROVE_UPSTREAM_URL,
                family="swe-repo",
                tags=("language:python", "agentic", "multi-turn", "campaign-release", "verified"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                oracle_validation=OracleValidation.EXECUTED,
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "per-task grading-boundary census over the complete staged population plus "
                        "the passing acceptance replay; the conversion receipts account for every row"
                    ),
                    reviewed=7016,
                    admitted=7016,
                    evidence_url="s3://marin-us-east-02a/marin/rl-data/grading-census-taskspec-20261126/",
                ),
                notes=(
                    "7,016 SWE-smith tasks re-pinned to the taskspec conversion release: the same "
                    "upstream content converted by harbor-cohort-taskspec-v1 with built executable "
                    "graders; per-task byte and grader identity verified against the prior conversion "
                    "output. The prior release's qualification evidence (5,628 admitted v4 packages, "
                    "the control receipts, the independent review) stays at its revisions and in this "
                    "file's history. The repair-campaign repositories are private."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="polaris-dataset-53k",
                version="2026.12.04.1",
                repo="open-athena/polaris-project-polaris-dataset-53k-contracts-v7-20261204-v1",
                revision="50a68c9be84f3c208ce9000d4ac7fda99eeb60fc",
                expected_rows=51767,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="Polaris-Dataset-53K",
                upstream_name="POLARIS Dataset 53K",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.POLARIS_PROJECT,
                upstream_url="https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K",
                family="math-answer",
                tags=("rlvr", "math", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "51,767 POLARIS-Project/Polaris-Dataset-53K math tasks (2026-12-04 contracts v7 "
                    "canonical TaskSpec release). The canonical tasks.parquet is minted by "
                    "experiments/post_training/task_curation/scripts/release_mint.py @ "
                    "71f91c2cd0a184350d1686f5ef4efd130ad60a5f from the converter in "
                    "experiments/post_training/task_curation/datasets/polaris/tasks.py on the "
                    "atlas-env-audit branch. This declaration owns the "
                    "POLARIS-Project:Polaris-Dataset-53K source id; the unmerged atlas-env-audit "
                    "converter still declares its own polaris-53k source and must drop it before landing."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-gair__openswe__openswe_oss",
                version="2026.12.07.1",
                repo="open-athena/tasktrove-gair-openswe-oss-qc-drop-20261207-v1",
                revision="3fcf18750b228034b408da396d9b5c80fe0f0e9a",
                expected_rows=36715,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="GAIR__OpenSWE__openswe_oss",
                upstream_name="GAIR/OpenSWE__openswe_oss",
                subset=None,
                upstream_url=TASK_TROVE_RELEASE_URL,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="swe",
                tags=("agentic", "multi-turn", "license:other", "language:unknown", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop across 3 passes (44/36,759 defective tasks removed) followed by "
                        "100-task Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 70 good, 6 some_issues, "
                        "24 unknown, 0 bad (issue_rate=0.060)."
                    ),
                    reviewed=100,
                    evidence_url=(
                        "s3://marin-us-east-02a/marin/rl-data/atlas/qc/"
                        "tasktrove-gair__openswe__openswe_oss/sample/"
                        "172d411b-186a-45a1-8973-574e3670371a.parquet"
                    ),
                ),
                notes=(
                    "Repaired via Atlas v2 qc-drop across 3 passes: 44 defective tasks dropped from the "
                    "36,759-task deduped pool, leaving 36,715 tasks published in canonical TaskSpec layout "
                    "to a private open-athena repository. Post-drop 100-task Sample QC improved "
                    "monotonically from 0.280 (Some issues) -> 0.200 -> 0.140 -> 0.100 -> 0.060 (Good, 0 bad). "
                    "Native runtime controls cover one selected OSS task; a separate OTHER-configuration "
                    "control reproduced a native grading false positive in the shared harness, which is "
                    "cross-configuration evidence rather than an executed OSS bypass or a prevalence estimate."
                ),
            ),
        ),
    ]
