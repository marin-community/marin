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

from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REVISION
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_prebuilt
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)

TASK_TROVE_PUBLIC = "open-athena/task-trove"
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
        pipeline=import_prebuilt,
        config=config,
        info=replace(info, dataset=config.dataset),
    )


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
                version="2026.11.12.1",
                repo="open-athena/calibforge-v1-rebuilt-taskcompendium-20261111",
                revision="8f00c12884d6a68107b245e7c98711b6bd64f4af",
                expected_rows=1357,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-rebuilt-v1",
                upstream_name="Snowball Smartie CalibForge V1 rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path=CAMPAIGN_RELEASE_BUILD_PATH,
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=7,
                daytona_count_basis=(
                    "production snapshot_identity with Harbor's machine_spec over the lowered task specs "
                    "at the pinned revision: 1,357 specs, seven distinct identities, zero failures"
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.SKIPPED,
                oversight=OversightEvidence(
                    campaign="Snowball Smartie RL",
                    recipe_revision="calibforge_rebuild.py @ 817f7dbd00",
                    verification=(
                        "Unverified historical reward-only sample; does not certify test execution. "
                        "setup fidelity executed on all 1,357 tasks (1,357 pass) and verifier liveness on "
                        "76 sampled tasks drawn across all seven bases (76 negative verdicts, reward 0.0, "
                        "no infrastructure errors)"
                    ),
                    reviewed=1357,
                    admitted=1357,
                    level=OversightLevel.NONE,
                ),
                notes=(
                    "Excluded pending file-delivery repair and qualification with verifier execution receipts. "
                    "1,357 CalibForge V1 tasks rebuilt onto seven digest-pinned base images, with fixtures "
                    "staged through task resources and environment_requirements.setup_commands. Upstream: "
                    "smartie-continuation-20261016/calibforge @ 6a6429ccba098e11ea9f6297a70cb43a34670c0f, "
                    "minus the curated decontamination list. 732 tasks deferred because their recipe needs a "
                    "step the lowering cannot express; one excluded because its own setup segfaults. "
                    "Withdrawn reward-only claim: 1,357 of 1,357 reproduce the native copies at their "
                    "destinations, and 76 of 76 sampled verifiers return a negative verdict on the "
                    "untouched workspace. Superseded by calibforge-v2-rebuilt, whose grader argv reads the "
                    "staged verifier path and whose verifiers write executed-test receipts. The repository "
                    "is private pending release."
                ),
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="calibforge-v2-rebuilt",
                version="2026.12.03.1",
                repo="open-athena/calibforge-v2-rebuilt-taskcompendium-20261203",
                revision="c342859c19d83844dfe1be8b52700f287e76898f",
                expected_rows=1357,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-rebuilt-v2",
                upstream_name="Snowball Smartie CalibForge V2 rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path="Campaign Release",
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "converted", EXCLUDED_TAG),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=7,
                daytona_count_basis=(
                    "production snapshot_identity over the lowered task specs at the pinned revision: "
                    "1,357 specs, seven distinct digest-pinned base identities, zero failures"
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.SKIPPED,
                oversight=OversightEvidence(
                    campaign="RL Data Atlas",
                    recipe_revision="calibforge_rebuild.py @ importer_revision 4 (dq-repair-contract #12730)",
                    verification=(
                        "Verifier execution receipts: the revision-3 release's 76-task sample graded with "
                        "verifier exit 0 and reward 0.0 across all seven bases (the audit's exit-127 "
                        "delivery failure is gone); revision 4's 47-task partial re-run showed the same "
                        "shape (44 negative verdicts, executed-test counts 1-37, verifier exit 0, reward 0.0) "
                        "before being stopped by directive. The receipt wrapper no longer turns a missing or "
                        "unparseable reward file into a graded 0.0 (a crashed verifier stays a "
                        "missing_reward grading failure), and the CTRF executed-test count is read without "
                        "an interpreter so the python-free pinned bases report counts"
                    ),
                    reviewed=1357,
                    admitted=1357,
                    level=OversightLevel.NONE,
                ),
                notes=(
                    "File-delivery repair of calibforge-v1-rebuilt (#12730): the archive's own tests/test.sh "
                    "stages unmodified as test.source.sh, the generated wrapper preserves its exit status, "
                    'writes reward.json {"reward": <number>, "total": <CTRF summary.tests>} beside the '
                    "numeric reward.txt only when that file parses as a JSON number (a crashed verifier "
                    "stays a missing_reward grading failure rather than a graded 0.0, and the CTRF count "
                    "is read without an interpreter so the python-free bases report their counts), and "
                    "the reward contract is JSON_METRICS-first with the NUMBER fallback. "
                    "1,357 tasks over V1's published admission set (the decontamination exclusion list is "
                    "unrecoverable; the complement of the published cohort is the admission set), seven "
                    "digest-pinned bases, importer_revision 4. Upstream: "
                    "smartie-continuation-20261016/calibforge @ 6a6429ccba098e11ea9f6297a70cb43a34670c0f. "
                    "Superseded by calibforge-v3-rebuilt: the v2 lowering never advertised the shell "
                    "capability and graded a text answer, so no rollout could ever touch the workspace "
                    "(#105's control: 0/3,771 rollouts with a tool call, 234 submission failures, four "
                    "tasks crashing the output-capture budget). The repository is private pending release."
                ),
            ),
        ),
        _rebuilt_cohort(
            config=PrebuiltCohort(
                name="calibforge-v3-rebuilt",
                version="2026.12.04.2",
                repo="open-athena/calibforge-v3-rebuilt-taskcompendium-20261204",
                revision="41eb4e300b959ab388d6788619dcb896aa6dd79d",
                expected_rows=1347,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="smartie-calibforge-rebuilt-v3",
                upstream_name="Snowball Smartie CalibForge V3 rebuilt cohort (TaskCompendium)",
                subset=None,
                build_path="Campaign Release",
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", "campaign-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                daytona_snapshot_count=7,
                daytona_count_basis=(
                    "production snapshot_identity over the lowered task specs at the pinned revision: "
                    "1,347 specs, seven distinct digest-pinned base identities, zero failures"
                ),
                daytona_execution_failures=0,
                oracle_validation=OracleValidation.SKIPPED,
                oversight=OversightEvidence(
                    campaign="RL Data Atlas",
                    recipe_revision="calibforge_rebuild.py @ importer_revision 5 (dq-repair-contract #12730)",
                    verification=(
                        "Lowering-shape verification: the shell capability binds (resolve_shell_tool returns "
                        "a tool, so a rollout can act on the workspace), the answer is the machine's final "
                        "workspace state carried to a fresh grading machine through a collect command and "
                        "artifact (no host-side output capture), the generated wrapper replaces the "
                        "grading machine's provisioned workspace with the agent's final one so deletions "
                        "propagate, and the archive's own verifier timeout is honored. Positive control "
                        "passed on both legs: the no-op leg graded 48 of 50 untouched workspaces exactly 0 "
                        "with 491 executed tests recorded through the artifact path and zero tool calls "
                        "(the two holdouts were the verifier timeouts now excluded), and the policy leg "
                        "(pinned Together GLM-5.3-Flash through the same harness) produced graded 1.0s "
                        "with tool calls and byte-diffed workspaces on tasks the no-op leg graded 0"
                    ),
                    reviewed=1347,
                    admitted=1347,
                    level=OversightLevel.NONE,
                ),
                notes=(
                    "Workspace-state lowering of the CalibForge cohort (#12730, repair of "
                    "calibforge-v2-rebuilt): tasks advertise the shell and filesystem capabilities in the "
                    "SWE-importer shape, the answer is the machine's final workspace, and grading receives "
                    "that workspace through a collect command that tars the working directory on the "
                    "agent's machine and a file artifact that carries it into a fresh grading machine, "
                    "whose generated wrapper replaces the provisioned workspace with the agent's before "
                    "running the archive's own verifier unmodified — so agent-side deletions propagate "
                    "too, and the four tasks that crashed v2's 1 MiB-per-file output-capture budget grade "
                    "through the artifact path instead. The wrapper redirects the verifier's own output "
                    "to /logs/verifier/test-stdout.txt (preserving its exit status) and emits its "
                    "trailing 12 KiB after the receipt, so the pytest summary lands inside the grader "
                    "command's 16 KiB head-capture where v2's apt-get noise consumed it (1,455 of 2,901 "
                    "captured stdouts truncated). The archive's own verifier timeout replaces the "
                    "lowering's flat default. Ten defect tasks are excluded: six from #105's control "
                    "whose verifiers execute zero tests in the rebuilt environment (two ship no Python "
                    "interpreter for pytest, two crash at collection, two run tests but write no CTRF "
                    "report so the executed-test count cannot be recorded), one pre-solved task whose "
                    "untouched workspace already grades 1.0, two from the v3 positive control whose "
                    "verifiers run past their own declared 600 s timeout, and one that writes no CTRF "
                    "report even under a working agent. 1,347 tasks, seven digest-pinned bases, "
                    "importer_revision 5. Upstream: "
                    "smartie-continuation-20261016/calibforge @ 6a6429ccba098e11ea9f6297a70cb43a34670c0f. "
                    "The repository is private pending release."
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
    ]
