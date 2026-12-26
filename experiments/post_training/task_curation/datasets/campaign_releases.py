# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Published campaign cohorts and runnable rebuilt releases.

Each entry pins an immutable Hugging Face revision in the RL Data Atlas.
Rebuilt TaskCompendium cohorts use ``prebuilt.import_prebuilt`` (or
``import_canonical_prebuilt`` where the release publishes canonical task specs
instead of lowered envelopes) to validate and admit their published tasks
without repeating conversion. Their qualification evidence and oversight
levels describe the checks behind admission.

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

# Build provenance for the Atlas v2 qc-drop cohorts below: the qc-drop pass and the canonical
# republish are not part of this repository. They run at 031a5471db on benfeuer/atlas-v2-core:
# experiments/post_training/atlas_v2/enrichment/qc_drop.py prunes the defective tasks and revokes
# and re-runs dedup over the survivors, and experiments/post_training/atlas_v2/stages/qc_review.py
# records the Sample QC panels cited below.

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
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt, LicenseSourcePin
from finestore.rl.status_taxonomy import DataRestriction
from marin.execution.lazy import ArtifactStep
from rigging.filesystem.storage_path import prefix_join

from experiments.post_training.task_curation.campaign import CampaignArtifact
from experiments.post_training.task_curation.config import PipelineOptions
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import (
    BLENDS,
    MATHTIR_QC_COHORT,
    ULTRA_REPO,
    ULTRA_REVISION,
)
from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REVISION
from experiments.post_training.task_curation.datasets.tasktrove.python_tests import (
    CURRICULUM_EASY_QC_COHORT,
    CURRICULUM_EASY_QC_RECIPE_REVISION,
)
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt, import_prebuilt
from experiments.post_training.task_curation.source import (
    DEPRECATED_TAG,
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
MATHTIR_CAMPAIGN_SOURCE = "nemotron-ultra-math-tir-boxed-v11-dedup"
CAMPAIGN_RELEASE_BUILD_PATH = "Campaign Release"
ATLAS_QC_EVIDENCE_ROOT = "s3://marin-us-east-02a/marin/rl-data/atlas/qc"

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


# Build provenance for the pinned RiMA cohort below: at a7f20352e7, convert_mcqa in
# datasets/nemotron_ultra/graders.py rendered the answer slot and stripped the annotation. The
# release is imported as a prebuilt cohort, so later converter changes do not reach it: its rows
# carry the answer regexes that converter wrote, without the optional-decoration forms a later
# converter change added, so only a rebuild gives them those forms.
RIMA_REPAIRED_REPO = "open-athena/nemotron-ultra-rlvr2-stem-mcqa-rima-20261213-v1"
RIMA_REPAIRED_REVISION = "8f0dd9fff863edca06abc7110a837bab446d0936"
RIMA_REPAIRED_VERSION = "2026.12.13.1"
RIMA_REPAIRED_ROWS = 2061


def sources() -> list[RlDataSource]:
    calibforge = _public_release("smartie-continuation-20261016/calibforge", "6a6429ccba098e11ea9f6297a70cb43a34670c0f")
    shared_v2 = _public_release("calibforge-shared-20261017-v2", "3b6c5b5533f1b702163f365b7ce869b834cb2994")
    swesmith = _public_release("smartie-continuation-20261016/swesmith", "0e8137a6a1eca1e2c8c12eeb90a16c5d7f1f750c")
    staged_v1 = _public_release("smartie-swesmith-staged-v1", PUBLIC_STAGED_REVISION)
    staged_v2 = _public_release("smartie-swesmith-staged-v2", PUBLIC_STAGED_REVISION)
    mathtir_qc = replace(MATHTIR_QC_COHORT, name=MATHTIR_CAMPAIGN_SOURCE)
    return [
        _canonical_cohort(
            config=PrebuiltCohort(
                name="nemotron-ultra-rlvr2-stem-mcqa-rima-repaired",
                version=RIMA_REPAIRED_VERSION,
                repo=RIMA_REPAIRED_REPO,
                revision=RIMA_REPAIRED_REVISION,
                expected_rows=RIMA_REPAIRED_ROWS,
            ),
            info=replace(
                BLENDS["rlvr2"]["ultra_sft_step3200_stem_mcqa_cot_rima_new"],
                variant="repaired-20261213",
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                upstream_url=huggingface_dataset_url(ULTRA_REPO, ULTRA_REVISION),
                task_format=TaskFormat.TASKCOMPENDIUM,
                tags=("rlvr", "single-turn", "license:cc-by-4.0", "campaign-release", "converted"),
                notes=(
                    "RiMA multiple-choice tasks with the answer instruction rendered and the reasoning "
                    "annotation removed."
                ),
            ),
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-admitted",
                upstream_name="Snowball Smartie CalibForge admitted cohort",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", DEPRECATED_TAG),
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
                    "pinned release manifest records the cohort as not published. The snapshot-safe "
                    "rebuild of these candidates is TaskTrove:smartie-calibforge-rebuilt-v1, which "
                    "admits 1,294 tasks across 17 snapshot identities and records the deferred "
                    "remainder in its release README. See the campaign report: " + CAMPAIGN_ISSUE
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
        _canonical_cohort(
            # The release publishes the canonical task_spec rows the rollout consumes
            # (derived from the rebuild's lowered envelopes at publish time), so it
            # imports through the canonical reader instead of the lowered-envelope one.
            config=PrebuiltCohort(
                name="calibforge-v1-rebuilt",
                version="2026.12.16.1",
                repo="open-athena/calibforge-v4-rebuilt-taskcompendium-20261209",
                revision="883c460ade70afd067d2bca64886e754638368bd",
                expected_rows=1294,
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
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:smartie-calibforge-rebuilt-v1",
                    dataset_id="open-athena/calibforge-v4-rebuilt-taskcompendium-20261209",
                    revision="883c460ade70afd067d2bca64886e754638368bd",
                    resolved_at="2026-12-21T22:02:45+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/ricdomolm/CalibForge-decontaminated/resolve/a33f23c4f489d7a543a28fd2038f78cd1eb2c38a/README.md",
                            kind="dataset_card",
                            sha256="11700ba2957410d22335b7a731ba2476e0db2339233ea3a38cfc6c6ae6a26d7b",
                            license_ids=["cc-by-4.0"],
                            quoted_lines=["L7: license: cc-by-4.0"],
                        ),
                    ],
                    bundled_third_party=False,
                    model_generated_outputs=False,
                    resolved_source=LicenseSourcePin(
                        dataset_id="ricdomolm/CalibForge-decontaminated",
                        revision="a33f23c4f489d7a543a28fd2038f78cd1eb2c38a",
                        url="https://huggingface.co/datasets/ricdomolm/CalibForge-decontaminated/tree/a33f23c4f489d7a543a28fd2038f78cd1eb2c38a",
                        declaration=LicenseEvidence(
                            url="https://huggingface.co/datasets/open-athena/calibforge-v4-rebuilt-taskcompendium-20261209/resolve/883c460ade70afd067d2bca64886e754638368bd/README.md",
                            kind="wrapper_source",
                            sha256="ae9bc2223907001d77c40b5079cd4d023d50f340eed48d6d9eff7d45d511ff3a",
                            license_ids=[],
                            quoted_lines=[
                                "L34: | Upstream source | CalibForge V1, "
                                "`smartie-continuation-20261016/calibforge` |",
                            ],
                        ),
                    ),
                ),
                daytona_snapshot_count=17,
                daytona_count_basis=(
                    "Daytona's production snapshot naming function measured 17 distinct image and "
                    "resource identities across all 1,294 released rows. The release manifest records the counts."
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                oversight=OversightEvidence(
                    campaign="Snowball Smartie RL",
                    recipe_revision="experiments/post_training/task_curation/calibforge_rebuild.py @ 95386bc10a",
                    verification=(
                        "Every rebuilt tb2 row matched its native agent Python and resolved grader packages "
                        "independently. With online setup and an offline cutoff, all 563 untouched tb2 workspaces "
                        "graded exactly 0 with exit code 0 and 5,868 executed tests. Earlier offline receipts "
                        "cover sampled non-tb2 tasks whose task specs are unchanged. The private release contains "
                        "the per-task qualification receipts and rebuild manifest."
                    ),
                    reviewed=563,
                    admitted=1294,
                    level=OversightLevel.NONE,
                ),
                notes=(
                    "The 2026.12.16.1 release contains 1,294 tasks. It preserves the native tb2 "
                    "agent interpreter and installs grader dependencies into separate virtual environments. "
                    "Grading stays offline after recipe setup. Five audited contract failures were removed. "
                    "The in-place grader shares the agent machine, where the agent retains root access."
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
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-xiaomimimo__mimo-v2.6-rl-oss__music",
                version="2026.12.07.1",
                repo="open-athena/tasktrove-mimo-v2-6-rl-oss-music-qc-drop-20261207-v1",
                revision="7994dbf91202035a8b85fbd3ab7c3905d84bab08",
                expected_rows=992,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="XiaomiMiMo__MiMo-V2.6-RL-oss__music",
                upstream_name="XiaomiMiMo/MiMo-V2.6-RL-oss__music",
                subset=None,
                upstream_url=TASKTROVE_UPSTREAM_URL,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="music",
                tags=(
                    "agentic",
                    "multi-turn",
                    "license:apache-2.0",
                    "language:zh",
                    "language:en",
                    "campaign-release",
                    "converted",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:XiaomiMiMo__MiMo-V2.6-RL-oss__music",
                    dataset_id="open-athena/tasktrove-mimo-v2-6-rl-oss-music-qc-drop-20261207-v1",
                    revision="7994dbf91202035a8b85fbd3ab7c3905d84bab08",
                    resolved_at="2026-12-21T22:02:44+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss/resolve/639865fd3374018d6cb29b9fb82dd531406fcf5f/README.md",
                            kind="dataset_card",
                            sha256="a7a6216652a80d91a9dbbc558a406bb3344abdc462e850707477c8a7fb8b3ba9",
                            license_ids=["apache-2.0"],
                            quoted_lines=["L2: license: apache-2.0"],
                        ),
                    ],
                    bundled_third_party=True,
                    model_generated_outputs=True,
                    resolved_source=LicenseSourcePin(
                        dataset_id="XiaomiMiMo/MiMo-V2.6-RL-oss",
                        revision="639865fd3374018d6cb29b9fb82dd531406fcf5f",
                        url="https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss/tree/639865fd3374018d6cb29b9fb82dd531406fcf5f",
                        declaration=LicenseEvidence(
                            url="https://huggingface.co/datasets/open-athena/tasktrove-mimo-v2-6-rl-oss-music-qc-drop-20261207-v1/resolve/7994dbf91202035a8b85fbd3ab7c3905d84bab08/README.md",
                            kind="wrapper_source",
                            sha256="a29a5f1eb3a09ab61be0f969fe3dfd2b595530173dc38f2ecea4d192d3284d73",
                            license_ids=[],
                            quoted_lines=["L10: - Marin PR: `#12993`"],
                        ),
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop (8/1,000 defective tasks removed) followed by 100-task "
                        "Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 91 good, 5 some_issues, "
                        "4 unknown, 0 bad (issue_rate=0.050)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "tasktrove-xiaomimimo__mimo-v2.6-rl-oss__music/sample/"
                        "ae971e6b-646d-4277-93f5-43d7cfd39e40.parquet",
                    ),
                ),
                daytona_snapshot_count=1000,
                daytona_count_basis=(
                    "Measured on the 1,000-task parent release this cohort is dropped from: production "
                    "snapshot_identity over its payloads; task.toml environment config"
                ),
                notes=(
                    "Canonical prompts with the complete native ABC-to-MIDI continuous scorer; no shipped "
                    "solutions. Repaired via Atlas v2 qc-drop: 8 defective tasks dropped from the "
                    "1,000-task deduped pool, leaving 992 tasks published in canonical TaskSpec layout to "
                    "a private open-athena repository. Post-drop 100-task Sample QC improved "
                    "from 0.130 (Some issues) to 0.050 (Good, 0 bad)."
                ),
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
        _canonical_cohort(
            # The build recipe rewrites the canonical task_spec rows, not the lowered envelopes,
            # so the release reads through the canonical reader, as python_tests.py does. The pin
            # is shared with python_tests.py; only the campaign inventory name differs.
            config=replace(CURRICULUM_EASY_QC_COHORT, name="curriculum-easy-qc-20261215"),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="tasktrove-curriculum-easy-qc-20261215",
                upstream_name="TaskTrove curriculum-easy QC release for launch27 (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="python-tests",
                tags=("agentic", "multi-turn", "language:python", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=0,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "QC derivative of the curriculum-easy daytona verifier release consumed by selection "
                    "mochi-combined-105-115-native@2026.12.13.1 (source "
                    "open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261116-v1 @ "
                    "7a71017f7c78bfc7938a42e28709467fa0b08908, lowered to atlas-repair/curriculum-easy-daytona-"
                    "20261212-v4). 22 of the 25 task IDs that failed grading in launch27 run abc4bd0253f4 are "
                    "repaired (test import contracts fixed to the declared deliverable, candidate_modules "
                    "corrected, Django settings and spaCy pre-E966 bootstraps, candidate-fail-closed loader "
                    "guards, verifier environment moved to grader lock images/env-fc2c155fd0c2eb6c which adds "
                    "rasterio 1.5.2, gensim 4.4.0, spacy 3.8.16 and pscript 0.8.1); 3 are excluded with "
                    "fail-closed evidence recorded in the release manifest. Every unrepaired row is "
                    "byte-identical to the pinned source. On Iris in-region each repaired task scores 0.0 on "
                    "an empty submission and 1.0 on an authored reference solution in the new grader "
                    "environment. The repository is private pending release."
                ),
            ),
            lock_grader=_LockGraderEvidence(
                agent_identities=1,
                sampled=22,
                spread=SINGLE_ENVIRONMENT_SPREAD,
                campaign="RL Data Atlas QC lane (launch27)",
                recipe_revision=CURRICULUM_EASY_QC_RECIPE_REVISION,
                level=OversightLevel.NONE,
                verification=(
                    "Authoritative-test validation on Iris in-region (jobs qc-curriculum-validation-repaired-"
                    "20261215-v1 and qc-curriculum-validation-riocogeo-20261215-v1): all 22 repaired tasks "
                    "return a negative verdict (reward 0.0) on an empty submission and reward 1.0 on an "
                    "authored reference solution in the extended grader lock; the pinned-environment runs "
                    "(qc-curriculum-repro-empty-20261215-v4, qc-curriculum-reference-pinned-20261215-v3) "
                    "reproduce the launch27 invalid-task verdicts that motivated each repair or exclusion"
                ),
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
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-swe-gym__swe-gym",
                version="2026.12.07.1",
                repo="open-athena/tasktrove-swe-gym-qc-drop-20261207-v1",
                revision="5ee0ad172c5fd208247ee10dcc887676cfc861d7",
                expected_rows=2401,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="SWE-Gym__SWE-Gym",
                upstream_name="SWE-Gym/SWE-Gym",
                subset=None,
                upstream_url=TASKTROVE_UPSTREAM_URL,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="swe",
                tags=(
                    "agentic",
                    "multi-turn",
                    "license:mit",
                    "language:python",
                    "campaign-release",
                    "converted",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:SWE-Gym__SWE-Gym",
                    dataset_id="open-athena/tasktrove-swe-gym-qc-drop-20261207-v1",
                    revision="5ee0ad172c5fd208247ee10dcc887676cfc861d7",
                    resolved_at="2026-12-21T22:02:44+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/SWE-Gym/SWE-Gym/resolve/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb/README.md",
                            kind="dataset_card",
                            sha256="d6fc7d653a1b65c486b0a273bedf14b6a9c892c201bb85776bc0132d29639c31",
                            license_ids=["mit"],
                            quoted_lines=["L37: license: mit"],
                        ),
                    ],
                    bundled_third_party=True,
                    model_generated_outputs=True,
                    resolved_source=LicenseSourcePin(
                        dataset_id="SWE-Gym/SWE-Gym",
                        revision="bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb",
                        url="https://huggingface.co/datasets/SWE-Gym/SWE-Gym/tree/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb",
                        declaration=LicenseEvidence(
                            url="https://huggingface.co/datasets/open-athena/tasktrove-swe-gym-qc-drop-20261207-v1/resolve/5ee0ad172c5fd208247ee10dcc887676cfc861d7/README.md",
                            kind="wrapper_source",
                            sha256="316380c821ec45bb0addd525e55b9841d1daf09f9c075b646dde62d2d0408176",
                            license_ids=[],
                            quoted_lines=["L10: - Marin PR: `#12996`"],
                        ),
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop (9/2,410 defective tasks removed) followed by 100-task "
                        "Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 87 good, 4 some_issues, "
                        "9 unknown, 0 bad (issue_rate=0.040)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "tasktrove-swe-gym__swe-gym/sample/54371858-652d-4256-b95b-47df87d33678.parquet",
                    ),
                ),
                daytona_snapshot_count=2163,
                daytona_count_basis=(
                    "Measured on the 2,410-task parent release: production snapshot_identity over pinned "
                    "shard contexts; one Dockerfile but 2,163 distinct per-task setup_repo.sh payloads"
                ),
                notes=(
                    "Canonical SWE-Gym tasks with native test selection and grading; oracle patches "
                    "remain separate. Repaired via Atlas v2 qc-drop: 9 defective tasks dropped from the "
                    "2,410-task deduped pool, leaving 2,401 tasks published in canonical TaskSpec layout "
                    "to a private open-athena repository. Post-drop 100-task Sample QC improved "
                    "from 0.150 (Some issues) to 0.040 (Good, 0 bad)."
                ),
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
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-laion__nemotron-gym-math-advanced-calculations-v4",
                version="2026.12.07.1",
                repo="open-athena/tasktrove-nemotron-math-adv-calc-v4-qc-drop-20261207-v1",
                revision="50f60372d9a391c07866adbfb28005ec7bee3753",
                expected_rows=5213,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-math-advanced-calculations-v4",
                upstream_name="laion/nemotron-gym-math-advanced-calculations-v4",
                subset=None,
                upstream_url=TASKTROVE_UPSTREAM_URL,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="math-answer",
                tags=("agentic", "multi-turn", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:laion__nemotron-gym-math-advanced-calculations-v4",
                    dataset_id="open-athena/tasktrove-nemotron-math-adv-calc-v4-qc-drop-20261207-v1",
                    revision="50f60372d9a391c07866adbfb28005ec7bee3753",
                    resolved_at="2026-12-21T22:02:44+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/open-thoughts/TaskTrove/resolve/02923004846e4e73862c20962f823a6d05100e7a/README.md",
                            kind="dataset_card",
                            sha256="a446fa7ff63164d0b2321a807155d13e11d828b20621c43c15924ed826784517",
                            license_ids=["apache-2.0"],
                            quoted_lines=["L4: license: apache-2.0"],
                        ),
                    ],
                    bundled_third_party=True,
                    model_generated_outputs=True,
                    resolved_source=LicenseSourcePin(
                        dataset_id="open-thoughts/TaskTrove",
                        revision="02923004846e4e73862c20962f823a6d05100e7a",
                        url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
                        declaration=LicenseEvidence(
                            url="https://huggingface.co/datasets/open-athena/tasktrove-nemotron-math-adv-calc-v4-qc-drop-20261207-v1/resolve/50f60372d9a391c07866adbfb28005ec7bee3753/README.md",
                            kind="wrapper_source",
                            sha256="7aae823cdb5fd40e8183da2528f7f1379d4ee3dfcba110b07819ce40d270e7ec",
                            license_ids=[],
                            quoted_lines=["L10: - Marin PR: `#13003`"],
                        ),
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop across 3 passes (50/5,263 defective tasks removed) followed by "
                        "100-task Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 92 good, "
                        "8 some_issues, 0 unknown, 0 bad (issue_rate=0.080)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "tasktrove-laion__nemotron-gym-math-advanced-calculations-v4/sample/"
                        "0443c201-0cc2-4812-a3de-504a23773863.parquet",
                    ),
                ),
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
                notes=(
                    "Repaired via Atlas v2 qc-drop across 3 passes: 50 defective tasks dropped from the "
                    "5,263-task deduped pool, leaving 5,213 tasks published in canonical TaskSpec layout "
                    "to a private open-athena repository. Post-drop 100-task Sample QC issued 92 good and "
                    "0 bad verdicts at issue rates 0.160 -> 0.210 -> 0.130 -> 0.080, ending Good."
                ),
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
        _canonical_cohort(
            config=PrebuiltCohort(
                name="primeintellect-swe-lego-real-data-verified",
                version="2026.12.07.1",
                repo="open-athena/primeintellect-swe-lego-real-data-verified-qc-drop-20261207-v1",
                revision="78363b4436893125567e0dab4e25eeeacf6e4cd5",
                expected_rows=4301,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="PrimeIntellect/SWE-Lego-Real-Data-Verified",
                upstream_name="PrimeIntellect/SWE-Lego-Real-Data-Verified",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.PRIME_INTELLECT,
                upstream_url=(
                    "https://huggingface.co/datasets/PrimeIntellect/SWE-Lego-Real-Data-Verified/"
                    "tree/0a1b227ec41f0e96cb8f5c7a1c225258a80edb8d"
                ),
                family="swe-repo",
                tags=("language:python", "agentic", "multi-turn", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop (7/4,308 defective tasks removed) followed by 100-task "
                        "Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 87 good, 5 some_issues, "
                        "2 bad, 6 unknown (issue_rate=0.070)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "primeintellect-primeintellect-swe-lego-real-data-verified/sample/"
                        "46a95a17-1667-4a20-8289-b265e813b309.parquet",
                    ),
                ),
                notes=(
                    "4,301 PrimeIntellect/SWE-Lego-Real-Data-Verified SWE tasks repaired by Atlas v2 "
                    "qc-drop (4,308 -> 4,301 tasks; Sample QC converged to Good at 0.070 issue rate: "
                    "87 good, 5 some_issues, 2 bad, 6 unknown; decontam NO ISSUES) and published in "
                    "canonical TaskSpec layout to a private open-athena repository. Apache-2.0 "
                    "license verified at "
                    "hf://PrimeIntellect/SWE-Lego-Real-Data-Verified@0a1b227ec41f0e96cb8f5c7a1c225258a80edb8d/LICENSE."
                ),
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
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", DEPRECATED_TAG),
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
                tags=("agentic", "multi-turn", "campaign-release", DEPRECATED_TAG),
                notes=(
                    "1,683 setup-branch parents from qualified repositories, retained as 1,699 staged "
                    "variants. Stage 1 tests repository and workspace readiness, not issue repair. The "
                    "verifier inspects actual checkout state and rejects upstream defaults and wrong "
                    "branches. The public release is screened to agent-visible instructions; execution "
                    "and verifier materials remain host-local. Deprecated: the pinned release publishes "
                    "task identity and instruction text only, so a converted task would have to invent "
                    "the readiness verifier and image material the release withholds. Each row names its "
                    "parent, and those parent tasks are curated as "
                    "TaskTrove:laion__swesmith-oracle-filtered-v2, whose repair verifier does not grade "
                    "this stage's setup-only instruction. " + QUALIFICATION_IS_NOT_ADMISSION + " " + STAGE3_IMAGE_CAVEAT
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
                tags=("agentic", "multi-turn", "campaign-release", DEPRECATED_TAG),
                notes=(
                    "778 repair handoffs from 600 parents: 600 complete and 178 partial, retained as "
                    "762 train / 16 validation. Complete handoffs start from repaired code that passed "
                    "the original required tests; partials start from partially repaired code with a "
                    "witnessed remaining failure that the known repair clears. Stage 3 was not used in "
                    "run 2026.10.19.57. The public release is screened to agent-visible instructions; "
                    "execution and verifier materials remain host-local. Deprecated: the pinned release "
                    "publishes task identity and instruction text only, and the partially repaired "
                    "starting state, gold patches, mutation overlays and image material it withholds "
                    "are what define each handoff. Each row names its parent, and those parent tasks "
                    "are curated as TaskTrove:laion__swesmith-oracle-filtered-v2. "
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
        _canonical_cohort(
            config=mathtir_qc,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset=MATHTIR_CAMPAIGN_SOURCE,
                upstream_name="Nemotron Ultra math_tir v11 de-duplicated campaign release",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.NEMOTRON,
                family="math-answer",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "1,401 of the 1,501 de-duplicated math_tir tasks, rebuilt from the build-recipe release "
                    "s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/math-tir-build-recipe-20261211-v1 "
                    "(rows carry the docker_build recipe from datasets/nemotron_ultra/math_tir_image/ instead of "
                    "the private ghcr.io/marin-community/rl-data-math-tir-slim image, so Daytona builds snapshots "
                    "from public bases). A read-every-zero QC pass over all 1,501 rows appended the boxed-only "
                    "answer instruction to every task, rewrote 31 AMC option-letter references so the letter and "
                    "the value both grade, corrected 15 wrong or unparsable references, and dropped 89 "
                    "open-ended or unverifiable rows. Rollout checks on #13028 drove the rest: one wrong "
                    "reference corrected (the floor-product count that ignores negative x, to 28), one fixed by "
                    "exhaustive brute force (the Bobo board stabilization, to 2n+1), and eleven rows dropped - two "
                    "rounded-percentage references, the 9x2004 first-row sum whose reference rewards a "
                    "non-minimal answer, and eight further wrong, unsolvable, ambiguous, two-part or open-ended "
                    "rows; the last three are the reciprocal-sum product minimum beaten by an exact "
                    "smaller-product construction, the integer-function row whose range cardinality exceeds the "
                    "reference, and a bound-improvement question whose reference is an inequality statement. Every "
                    "row change and its reason is in the release manifest, and every kept row grades its "
                    "reference 1.0 while crafted wrong answers grade 0. Replaces the prior amd64-only math_tir "
                    f"Boxed v11 dedup release ({MATHTIR_DEDUP_REPO} @ {MATHTIR_DEDUP_REVISION})."
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.SOME_ISSUES,
                    method="Offline verification of every kept row (reference grades 1.0, crafted wrong answers "
                    "grade 0) plus a GLM-5.3 rollout sample on Daytona with every graded zero read; "
                    "the task text is unchanged apart from the appended boxed-only instruction",
                    reviewed=MATHTIR_DEDUP_ROWS,
                    admitted=mathtir_qc.expected_rows,
                    evidence_url=_pinned_blob(mathtir_qc.dataset, "manifest.json"),
                ),
            ),
        ),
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
        _canonical_cohort(
            config=PrebuiltCohort(
                name="taco-built-image",
                version="2026.12.07.1",
                repo="open-athena/tasktrove-taco-built-image-qc-drop-20261207-v1",
                revision="eaaf91e9180bc6fbead91e8ee3cd63b117d205f4",
                expected_rows=5092,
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
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:tasktrove-taco-built-image",
                    dataset_id="open-athena/tasktrove-taco-built-image-qc-drop-20261207-v1",
                    revision="eaaf91e9180bc6fbead91e8ee3cd63b117d205f4",
                    resolved_at="2026-12-21T22:02:45+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/open-thoughts/TaskTrove/resolve/02923004846e4e73862c20962f823a6d05100e7a/README.md",
                            kind="dataset_card",
                            sha256="a446fa7ff63164d0b2321a807155d13e11d828b20621c43c15924ed826784517",
                            license_ids=["apache-2.0"],
                            quoted_lines=["L4: license: apache-2.0"],
                        ),
                    ],
                    bundled_third_party=True,
                    model_generated_outputs=True,
                    resolved_source=LicenseSourcePin(
                        dataset_id="open-thoughts/TaskTrove",
                        revision="02923004846e4e73862c20962f823a6d05100e7a",
                        url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
                        declaration=LicenseEvidence(
                            url="https://huggingface.co/datasets/open-athena/tasktrove-taco-built-image-qc-drop-20261207-v1/resolve/eaaf91e9180bc6fbead91e8ee3cd63b117d205f4/README.md",
                            kind="wrapper_source",
                            sha256="7d32a7c849e97aa36cb593b20fcbb469440e7dab434b0aac54c3229fb95ed208",
                            license_ids=[],
                            quoted_lines=["L10: - Marin PR: `#13000`"],
                        ),
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop across 2 passes (24/5,116 defective tasks removed) followed by "
                        "100-task Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 92 good, "
                        "5 some_issues, 3 bad, 0 unknown (issue_rate=0.080)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "tasktrove-tasktrove-taco-built-image/sample/8bb2cd37-7dc2-47bc-b634-610cb87b8400.parquet",
                    ),
                ),
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "Measured on the 5,116-task lowered parent release using production daytona_identity, "
                    "Harbor machine_spec and Shellbox snapshot_identity. One identity covered actor and grader "
                    "at 2 CPU / 4096 MB / 10240 MB, within the ten-identity budget. "
                    "The parent had zero identity failures and execution-requirement refusals."
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.SKIPPED,
                notes=(
                    "Two qc-drop passes removed 24 defective tasks from the 5,116-task lowered parent release. "
                    "Published in canonical TaskSpec layout to a private open-athena repository; "
                    "Stage 6 runtime verification is pending for the repaired release."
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
        # declaration history. The pinned 2026-12-15 rebuild changes only each row's bootstrap
        # checkout, so its task IDs, checksums and graders are the same as the taskspec release's.
        _canonical_cohort(
            config=PrebuiltCohort(
                name="swesmith-verifier-repaired-v5",
                version="harbor-cohort-taskspec-base-only-v1",
                repo="open-athena/swesmith-verifier-repaired-v5-base-only-20261215-v1",
                revision="ca34178e05a9b2df477d51acdde2f8fdcf1c074d",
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
                    "file's history. The repair-campaign repositories are private. The 2026-12-15 "
                    "rebuild that this pin names replaces each row's bootstrap clone of the task "
                    "branch with a depth-one fetch of the bug commit into an empty /testbed, so the "
                    "parent commit that holds the deleted tests and the mirror remote are gone."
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
                version="2026.12.15.1",
                repo="open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1",
                revision="f63e303750661a9172c1bbf9921c3fefab24ab78",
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
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:GAIR__OpenSWE__openswe_oss",
                    dataset_id="open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1",
                    revision="f63e303750661a9172c1bbf9921c3fefab24ab78",
                    resolved_at="2026-12-21T23:12:00+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="s3://marin-us-east-02a/marin/rl-data/atlas/openswe-license-sweep/2026.11.18.1/openswe-task-partition.json",
                            kind="permissive_partition_audit",
                            sha256="fda841a6efaf5f60ddd15c3cfebbc1d67c786fd8ac50127ab043dda9ec901769",
                            license_ids=[
                                "apache-2.0",
                                "bsd-2-clause",
                                "bsd-2-clause-patent",
                                "bsd-3-clause",
                                "cc-by-2.5",
                                "cc-by-3.0",
                                "cc-by-4.0",
                                "cc-by-sa-3.0",
                                "cc-by-sa-4.0",
                                "cc0-1.0",
                                "mit",
                            ],
                            quoted_lines=[
                                "keep=26799 rows (all repo_verdict=PASS, repo_rule=P1); "
                                "repaired base-only revision in PR #13484 inherits ingest-time permissive set",
                            ],
                        ),
                    ],
                    bundled_third_party=True,
                    model_generated_outputs=False,
                    resolved_source=LicenseSourcePin(
                        dataset_id="GAIR/OpenSWE",
                        revision="a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
                        url="https://huggingface.co/datasets/GAIR/OpenSWE/tree/a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
                        declaration=LicenseEvidence(
                            url="https://github.com/marin-community/marin/pull/13484",
                            kind="wrapper_source",
                            sha256="d488ca24d5545056b79586228e320a7663e61b0c9b37ae32c81c781a66a5d5ab",
                            license_ids=[],
                            quoted_lines=[
                                "PR #13484 pins open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1@f63e3037 "
                                "(36,715 rows, base-only repair of GAIR__OpenSWE__openswe_oss)",
                            ],
                        ),
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop across 3 passes (44/36,759 defective tasks removed) followed by "
                        "100-task Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 70 good, 6 some_issues, "
                        "24 unknown, 0 bad (issue_rate=0.060)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "tasktrove-gair__openswe__openswe_oss/sample/172d411b-186a-45a1-8973-574e3670371a.parquet",
                    ),
                ),
                notes=(
                    "Repaired via Atlas v2 qc-drop across 3 passes: 44 defective tasks dropped from the "
                    "36,759-task deduped pool, leaving 36,715 tasks published in canonical TaskSpec layout "
                    "to a private open-athena repository. Post-drop 100-task Sample QC improved "
                    "monotonically from 0.280 (Some issues) -> 0.200 -> 0.140 -> 0.100 -> 0.060 (Good, 0 bad). "
                    "The 2026-12-15 rebuild that this pin names changes only the repository stage of each "
                    "task image: it fetches the base commit into an empty repository instead of cloning the "
                    "whole upstream history and keeping its origin remote. Native runtime controls cover "
                    "one selected OSS task; a separate OTHER-configuration control reproduced a native "
                    "grading false positive in the shared harness, which is cross-configuration evidence "
                    "rather than an executed OSS bypass or a prevalence estimate."
                ),
            ),
        ),
        _canonical_cohort(
            config=PrebuiltCohort(
                name="tasktrove-laion__exp_rpt_stack-php-large-v9",
                version="2026.12.07.1",
                repo="open-athena/tasktrove-stack-php-large-v9-qc-drop-20261207-v1",
                revision="da222819e63582de8f7f6d91d14681523b7cbe84",
                expected_rows=412,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-php-large-v9",
                upstream_name="laion/exp_rpt_stack-php-large-v9",
                subset=None,
                upstream_url=TASKTROVE_UPSTREAM_URL,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=LicenseReceipt(
                    source_id="TaskTrove:laion__exp_rpt_stack-php-large-v9",
                    dataset_id="open-athena/tasktrove-stack-php-large-v9-qc-drop-20261207-v1",
                    revision="da222819e63582de8f7f6d91d14681523b7cbe84",
                    resolved_at="2026-12-21T22:02:44+00:00",
                    resolver_version=LICENSE_RESOLVER_VERSION,
                    evidence=[
                        LicenseEvidence(
                            url="https://huggingface.co/datasets/open-thoughts/TaskTrove/resolve/02923004846e4e73862c20962f823a6d05100e7a/README.md",
                            kind="dataset_card",
                            sha256="a446fa7ff63164d0b2321a807155d13e11d828b20621c43c15924ed826784517",
                            license_ids=["apache-2.0"],
                            quoted_lines=["L4: license: apache-2.0"],
                        ),
                    ],
                    bundled_third_party=True,
                    model_generated_outputs=True,
                    resolved_source=LicenseSourcePin(
                        dataset_id="open-thoughts/TaskTrove",
                        revision="02923004846e4e73862c20962f823a6d05100e7a",
                        url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
                        declaration=LicenseEvidence(
                            url="https://huggingface.co/datasets/open-athena/tasktrove-stack-php-large-v9-qc-drop-20261207-v1/resolve/da222819e63582de8f7f6d91d14681523b7cbe84/README.md",
                            kind="wrapper_source",
                            sha256="034a32aeabeabb923db6b8320723689921f3d9e4799718f8df7c0b15795b688d",
                            license_ids=[],
                            quoted_lines=["L10: - Marin PR: `#12991`"],
                        ),
                    ),
                ),
                independent_qc=IndependentQC(
                    verdict=Verdict.GOOD,
                    method=(
                        "Atlas v2 qc-drop across 3 passes (50/462 defective tasks removed) followed by "
                        "100-task Sample QC (zai-org/GLM-5.3-Flash, atlas-v2-qc-v1): 88 good, "
                        "9 some_issues, 3 unknown, 0 bad (issue_rate=0.090)."
                    ),
                    reviewed=100,
                    evidence_url=prefix_join(
                        ATLAS_QC_EVIDENCE_ROOT,
                        "tasktrove-laion__exp_rpt_stack-php-large-v9/sample/a5dae622-32e9-4fed-b412-7e3039ca6912.parquet",
                    ),
                ),
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
                notes=(
                    "Repaired via Atlas v2 qc-drop across 3 passes: 50 defective tasks dropped from the "
                    "462-task deduped pool, leaving 412 tasks published in canonical TaskSpec layout to a "
                    "private open-athena repository. Post-drop 100-task Sample QC improved from "
                    "0.280 (Some issues) -> 0.210 -> 0.160 -> 0.090 (Good, 0 bad)."
                ),
            ),
        ),
    ]
