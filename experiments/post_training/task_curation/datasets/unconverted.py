# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sources retained in the inventory that do not yet have a conversion recipe."""


from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_INPUT, TASKTROVE_RELEASE
from experiments.post_training.task_curation.source import (
    DEPRECATED_TAG,
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)

SCIENCECUA_DATASET = "ScienceCUA"
SCIENCECUA_REPO = "DeepAutonomy-AI/ScienceCUA"
SCIENCECUA_REVISION = "c8ed025e387f314d7fed158a7f88b3674fdccebb"
SCIENCECUA_ENVIRONMENT_REPO = "lidaiqiang/ScienceBoard_Verified_Env"
SCIENCECUA_ENVIRONMENT_REVISION = "3923132089dd5f907101cb84fb65acd782731849"
SCIENCECUA_SOURCE_ID = source_identifier(SourceOrigin.DEEPAUTONOMY, SCIENCECUA_DATASET, None, None)
SCIENCECUA_TREE_URL = f"https://github.com/{SCIENCECUA_REPO}/tree/{SCIENCECUA_REVISION}/ScienceBoard-Verified"
SCIENCECUA_CENSUS_URI = "s3://marin-us-east-02a/marin/scratch/atlas-manager/sciencecua/20261229/census.json"


def _sciencecua_license() -> LicenseReceipt:
    """MIT at the task-definition pin and on the guest-environment card."""
    return LicenseReceipt(
        source_id=SCIENCECUA_SOURCE_ID,
        dataset_id=SCIENCECUA_REPO,
        revision=SCIENCECUA_REVISION,
        resolved_at="2026-12-29T22:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://raw.githubusercontent.com/{SCIENCECUA_REPO}/{SCIENCECUA_REVISION}/LICENSE",
                kind="license_file",
                sha256="460c20a051eaaaedf142324ab1ac7c60450a89361e48fa95fe66c909312eae57",
                license_ids=["mit"],
                quoted_lines=[
                    "MIT License",
                    "Copyright (c) 2026 Daiqiang Li",
                    "Copyright (c) 2026 DeepAutonomy Technology Co., Ltd.",
                ],
            ),
            LicenseEvidence(
                url=(
                    f"https://raw.githubusercontent.com/{SCIENCECUA_REPO}/{SCIENCECUA_REVISION}"
                    "/ScienceBoard-Verified/LICENSE"
                ),
                kind="license_file",
                sha256="cbb1d28b515a39c294963d4bfc24077e669a483fc5ebba9b84a727afd4187426",
                license_ids=["mit"],
                quoted_lines=[
                    "MIT License",
                    "Permission is hereby granted, free of charge, to any person obtaining a copy",
                ],
            ),
            LicenseEvidence(
                url=(
                    f"https://huggingface.co/{SCIENCECUA_ENVIRONMENT_REPO}/raw/"
                    f"{SCIENCECUA_ENVIRONMENT_REVISION}/README.md"
                ),
                kind="readme_license",
                sha256="3e0e15fa0c5cc81675bd69af8eb469d128a725c1a7bfc71f03b7877b7b650567",
                license_ids=["mit"],
                quoted_lines=["---", "license: mit", "---"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def sources() -> list[RlDataSource]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="cyberforge-projects",
                upstream_name="CyberForge Projects",
                subset=None,
                build_path="AmL-hug",
                origin=SourceOrigin.AML_HUG,
                family="vulnerability-repair",
                tags=("agentic", "multi-turn", "security", "language:c", "license:mit"),
                notes=(
                    "One tarball per OSS-Fuzz C/C++ project: 100 project trees holding 7,313 injected "
                    "vulnerabilities in all (25 projects ship none; the card's 1,034 predates the current "
                    "pin), each with the diff that injects it, the sanitizer report and exploit script that "
                    "prove it against real silicon-free builds, a natural-language bug report, and the "
                    "project's own ctest/pytest-style unit tests with an expected passing count. The corpus "
                    "is permissively licensed and verifiable, so the work a conversion needs is the "
                    "lowering, not a decision: it must synthesize a Harbor task per vulnerability over the "
                    "project's OSS-Fuzz image (pinned by digest, one distinct image for almost every "
                    "project), take the reverted injection diff as the oracle, and pair the exploit "
                    "script's pre/post verdicts with the released unit-test counts. Retained in the "
                    "inventory until that lowering exists."
                ),
                dataset=SourceReference(
                    "AmL-hug/cyberforge-projects",
                    "02d0191c28d322bd22db6c97f8cb0688e7b1cdcd",
                    "https://huggingface.co/datasets/AmL-hug/cyberforge-projects/tree/"
                    "02d0191c28d322bd22db6c97f8cb0688e7b1cdcd",
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="skill2env/skill2env",
                upstream_name="skill2env/skill2env",
                subset=None,
                build_path="Harbor Hub",
                origin=SourceOrigin.HARBOR_HUB,
                family="terminal-agent",
                tags=("agentic", "multi-turn"),
                notes=(
                    "Native Harbor training tasks with reference solutions and programmatic component-reward verifiers. "
                    "The paper's private S2EBench is a separate evaluation set. "
                    "Project-owned source is Apache-2.0; third-party skills and assets retain their own terms. "
                    "Snapshot requirement is unassessed: a registry sample found a distinct environment for "
                    "every sampled task, so the cohort is not treated as safe, and a full per-task count "
                    "is pending."
                ),
                task_format=TaskFormat.HARBOR,
                dataset=SourceReference(
                    "skill2env/skill2env",
                    "sha256:bef4f739bde8d865af04c04a2cb1c84ecad83b52dd558f4d582dd46c7933666c",
                    "https://hub.harborframework.com/datasets/skill2env/skill2env",
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="AweAI-Team__CalibForge",
                upstream_name="AweAI-Team/CalibForge",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="terminal-agent",
                tags=("agentic", "multi-turn", "license:cc-by-4.0", DEPRECATED_TAG),
                notes=(
                    "Native Harbor tasks retained with original graders; snapshot-unsafe dependencies "
                    "explicitly accepted. Deprecated: TaskTrove:smartie-calibforge-rebuilt-v1 rebuilds "
                    "these candidates, admitting 1,294 tasks across 17 snapshot identities and recording "
                    "the deferred remainder in its release README."
                ),
                dataset=TASKTROVE_RELEASE,
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="DCAgent__exp_rle_adversarial-v6",
                upstream_name="DCAgent/exp_rle_adversarial-v6",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "The legacy pytest grader performs source-specific Django discovery and loads extra "
                    "plugins. Ten sampled empty and trivial submissions failed, but the source has no "
                    "oracle and needs a custom environment adapter."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=3,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="DCAgent__exp_rpt_nemotron-cpp",
                upstream_name="DCAgent/exp_rpt_nemotron-cpp",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "GoogleTest tasks without shipped oracles. Sampled empty and trivial submissions "
                    "failed, but some tests contain the reference implementation and others require an "
                    "uninstalled doctest dependency."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="DCAgent__inferredbugs-sandboxes-verifier",
                upstream_name="DCAgent/inferredbugs-sandboxes-verifier",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Never compiles or runs; regex on the rewritten method body with guards that accept "
                    "either polarity."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="DCAgent__mix_h4_binary_easy",
                upstream_name="DCAgent/mix_h4_binary_easy",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Mixed verifier shapes: eight of 10 sampled empty and trivial checks timed out, and "
                    "the crosscodeeval slice only checks that an import succeeds."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=5,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="DCAgent__selfinstruct-naive-sandboxes-2-verified-v3",
                upstream_name="DCAgent/selfinstruct-naive-sandboxes-2-verified-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="shell-cmd",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Per-task LLM-written test_state.py with loose file discovery and dead code. Task "
                    "ideas are usable; regenerate verifiers with an oracle/no-op gate."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="GAIR__OpenSWE__openswe_other",
                upstream_name="GAIR/OpenSWE__openswe_other",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe",
                tags=("agentic", "multi-turn", "license:other", "language:unknown"),
                notes=(
                    "Complete canonical openswe_other population with native build/evaluation commands "
                    "and private full-harness grading. Shipped OSS gold remains in a separate solution "
                    "archive; the other configuration ships no oracle. Native failures are retained for "
                    "quality review. Quality review pending at this release. Independent quality review "
                    "is incomplete. All 8,436 archives passed the static audit; native runtime controls "
                    "cover one selected OTHER task. An incorrect control received full native reward "
                    "despite a canonical test failure. The unchanged native result is preserved; this "
                    "does not estimate source-wide prevalence. Check the Atlas for current review status "
                    "before training use."
                ),
                dataset=TASKTROVE_RELEASE,
                daytona_snapshot_count=8436,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned release payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__codeelo-v2",
                upstream_name="laion/codeelo-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="competitive-programming",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Byte-identical generator to codeforces-v3 at 500 rows; merge, do not keep separately.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_bugsinpy-v4",
                upstream_name="laion/exp_rpt_bugsinpy-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "LLM-synthesized tests against a single-file stub, with assert True placeholders. "
                    "Rewrite against the real BugsInPy project suites."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_codenet-python-v4",
                upstream_name="laion/exp_rpt_codenet-python-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="competitive-programming",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Only 3 hidden cases and whitespace-collapsing compare. Oracle present; regenerate "
                    "20+ cases per task."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_crosscodeeval-csharp-v4",
                upstream_name="laion/exp_rpt_crosscodeeval-csharp-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="code-completion",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="0.25 reward for any identifier-shaped output; instruction coaches the hack.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_crosscodeeval-java-v3",
                upstream_name="laion/exp_rpt_crosscodeeval-java-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="code-completion",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Exact string match on a single line completion. Not agentic, no execution.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_crosscodeeval-typescript-v2",
                upstream_name="laion/exp_rpt_crosscodeeval-typescript-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="code-completion",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=("Re-skin of the Python variant with the same free 0.25 tier; metadata still says " "python."),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_ghactions-v3",
                upstream_name="laion/exp_rpt_ghactions-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="ci-workflow",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=("Instruction lists every job and step verbatim; workflow is never executed. " "Transcription."),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_methods2test-large-v4",
                upstream_name="laion/exp_rpt_methods2test-large-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "All 10 sampled shipped Java oracles failed because Maven could not resolve its "
                    "plugins offline. Recovering the source requires rebuilding the Java grading "
                    "environment."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_nemotron-junit-v6",
                upstream_name="laion/exp_rpt_nemotron-junit-v6",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="20% of sampled tasks contain unconditional fail() stubs the verifier restores.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_scaffold-v3",
                upstream_name="laion/exp_rpt_scaffold-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="code-generation",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "LLM-synthesized stub-filling toys (TypeScript formatter shim, Flask hello page). " "Kata-grade."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-cpp-v4",
                upstream_name="laion/exp_rpt_stack-cpp-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Tests are lifted from real repositories with the repository stripped: sampled tasks "
                    "include headers and data files that do not exist in the image, and one pastes the "
                    "reference Solution class inside the test."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-dockerfile-gpt5mini-v7",
                upstream_name="laion/exp_rpt_stack-dockerfile-gpt5mini-v7",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="tool-use",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "587 rows of gpt-5-mini-written per-task test scripts whose instructions describe "
                    "containers that do not exist."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-go-v5",
                upstream_name="laion/exp_rpt_stack-go-v5",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Tests import packages from the original repository (bridgr/internal/..., gosnowflake "
                    "internals) that are not in the task, so most tasks are unsolvable as specified."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-jest-v5",
                upstream_name="laion/exp_rpt_stack-jest-v5",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Spy-call contracts against a 90-package global npm image; 424 rows.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-junit-v6",
                upstream_name="laion/exp_rpt_stack-junit-v6",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "JUnit grading is real but every instruction cites a test path that does not exist "
                    "and scan-class-path counts any test class."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-pytest-large-v3",
                upstream_name="laion/exp_rpt_stack-pytest-large-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Stripped-repository pytest tasks without shipped oracles. Two of 10 sampled empty "
                    "and trivial checks timed out, and sampled tests include truthiness-only assertions "
                    "that weak stubs can satisfy."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__exp_rpt_stack-rspec-v4",
                upstream_name="laion/exp_rpt_stack-rspec-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Real Ruby test files but gems are never installed and some tasks are unsolvable "
                    "offline. Bake gems and drop tasks that fail the oracle gate."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__magicoder-v4",
                upstream_name="laion/magicoder-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="llm-judge-freeform",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Judge-only over a bundle of every file under /app collected by tests/"
                    "collect_submission.py; the judge mode grades one answer file, so the bundle shape "
                    "needs its own converter. Vague refactor prompts, nothing executed."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__mix_h10_reward_proportional-v2",
                upstream_name="laion/mix_h10_reward_proportional-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Four of 10 sampled trivial submissions received full credit because the codereval "
                    "slice tests a local mock rather than the solution."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=4,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__mix_h11_single_skill_only-v2",
                upstream_name="laion/mix_h11_single_skill_only-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Mixed verifier shapes: eight of 10 sampled empty and trivial checks timed out; the "
                    "source also contains content-free crosscodeeval slices and syntactically invalid "
                    "tests."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=4,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__mix_h8_original_tests-v2",
                upstream_name="laion/mix_h8_original_tests-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="unit-test-gen",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "All 10 sampled empty and trivial checks timed out, and prior inspection found import-"
                    "only test files in three of 10 tasks."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=4,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-agentic-function-calling-pivot-v3",
                upstream_name="laion/nemotron-gym-agentic-function-calling-pivot-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="tool-use",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Predict-the-next-call from a frozen transcript with exact key-set match. The only "
                    "tool-call data here; rewrite into executable mock-tool envs built from the "
                    "transcripts."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=2,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-agentic-indirect-prompt-injection-v3",
                upstream_name="laion/nemotron-gym-agentic-indirect-prompt-injection-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="prompt-injection",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Five of five reviewed rows use the same negative-only checker, which rewards a "
                    "generic reply or unrelated action without validating the required safe continuation."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-agentic-swe-pivot-v4",
                upstream_name="laion/nemotron-gym-agentic-swe-pivot-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="tool-use",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="No repo in the container; a 9B judge rates one predicted next action.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-cfbench-v4",
                upstream_name="laion/nemotron-gym-cfbench-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Deterministic gate before the judge uses 31 constraint ids outside the IFEval "
                    "registry (tables, heading depth, numbered lists, unique words, ...); only 328 of "
                    "1,478 tasks are gate-able today. Port the gate checks before converting."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-identity-following-v4",
                upstream_name="laion/nemotron-gym-identity-following-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Persona is NVIDIA's; judge-only. Rewrite with our identity and deterministic name/"
                    "language checks, or skip. The repaired release in "
                    "datasets/tasktrove/identity_following.py (variant repaired-20261123, 21,660 tasks) "
                    "replaces this population's NVIDIA persona and is the source to use instead."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-instruction-following-adversarial-v5",
                upstream_name="laion/nemotron-gym-instruction-following-adversarial-v5",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Asks an LLM judge to count exactly five spelling errors.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-instruction-following-multiturnchat-v4",
                upstream_name="laion/nemotron-gym-instruction-following-multiturnchat-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Required literal format contradicts the demonstrated turns; judge-only.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-inverse-ifeval-v4",
                upstream_name="laion/nemotron-gym-inverse-ifeval-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Gate matches against a deliberately broken synthetic reference; then judge.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-knowledge-web-search-mcqa-v2",
                upstream_name="laion/nemotron-gym-knowledge-web-search-mcqa-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="qa-short-answer",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Promises web search but ships no tool. Worth rewriting as a real search-tool env; "
                    "otherwise it is a 3k duplicate of mcqa."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-litmus-bench-v2",
                upstream_name="laion/nemotron-gym-litmus-bench-v2",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="math-answer",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Instruction asks for ((answer)), verifier greps boxed or last number; SMILES tasks "
                    "with no RDKit. Fix format contract and install cheminformatics."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-qa-abstention-v4",
                upstream_name="laion/nemotron-gym-qa-abstention-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="qa-short-answer",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Abstention is never rewarded so the framing is dead, reference leaks into judge "
                    "text, and it duplicates openqa."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__nemotron-gym-sysbench-v4",
                upstream_name="laion/nemotron-gym-sysbench-v4",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="instruction-following",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Deterministic gate before the judge uses 31 constraint ids outside the IFEval "
                    "registry (tables, heading depth, numbered lists, unique words, ...); only 328 of "
                    "1,478 tasks are gate-able today. Port the gate checks before converting."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__openswe-tasks-patched-v7-oracle-success",
                upstream_name="laion/openswe-tasks-patched-v7-oracle-success",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "No FAIL_TO_PASS ids: the v7 verifier scores whichever tests its custom pytest guard "
                    "plugin saw execute, and the repository is cloned by a root-level setup script at "
                    "agent time. Needs its own converter."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=4,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__r2egym-patched-full-oracle-v3",
                upstream_name="laion/r2egym-patched-full-oracle-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Grades by overlap between test_info.json and expected_output_json rather than by "
                    "pytest node id; not the trusted-paths shape the swe converters handle."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=5,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__swegym-tasks-patched-validated-v5",
                upstream_name="laion/swegym-tasks-patched-validated-v5",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe-repo",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Image ships no repository: the instruction clones it and runs make init at agent "
                    "time, and the old grader pip-installed requirements again at grading time. Sampled "
                    "oracles fail on missing dependencies and the empty check cannot start."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=7,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="laion__tulu3-sft-personas-math-sandboxes-verified-v3",
                upstream_name="laion/tulu3-sft-personas-math-sandboxes-verified-v3",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="math-answer",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes="Easy SFT persona math, gold in plaintext, carries the terminal-bench canary.",
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="R2E-Gym__R2E-Gym-V1",
                upstream_name="R2E-Gym/R2E-Gym-V1",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe",
                tags=("agentic", "multi-turn", "license:apache-2.0", "language:python"),
                notes=(
                    "Complete canonical R2E-Gym population with private native image tests and original "
                    "expected-status grading; oracle patches remain separate."
                ),
                dataset=TASKTROVE_RELEASE,
                daytona_snapshot_count=8101,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned release payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="SankalpKJ__nemotron-code-oracle-filtered",
                upstream_name="SankalpKJ/nemotron-code-oracle-filtered",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="competitive-programming",
                tags=("agentic", "multi-turn", EXCLUDED_TAG),
                notes=(
                    "Only test is the example shown in the prompt. Oracle solutions exist, so generate "
                    "hidden cases by fuzzing inputs through the oracle."
                ),
                dataset=TASKTROVE_INPUT,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned INPUT archive payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="XiaomiMiMo__MiMo-V2.6-RL-oss__code",
                upstream_name="XiaomiMiMo/MiMo-V2.6-RL-oss__code",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="swe",
                tags=("agentic", "multi-turn", "license:apache-2.0", "language:unknown", EXCLUDED_TAG),
                notes=(
                    "Full canonical code population with the complete native setup and grading lifecycle; "
                    "no shipped solutions. Excluded: the converted form of this population is "
                    "FWeindel:validated-tasks/mimo_v1, whose prepared release converts 2,509 of these "
                    "2,698 tasks to Harbor tasks on pinned images and archives the remaining 189 with "
                    "recorded reasons, 96 unavailable images and 4 incomplete package installations "
                    "among them. Use that source. This pointer cannot be converted here: every task "
                    "names its own mutable Docker Hub tag (2,698 distinct snapshot identities), and its "
                    "scalar verifier exits 1 because grading runs through a host plugin package this "
                    "repository does not carry. Canonical no-op and empty-commit controls on one task "
                    "matched separate direct native runs with reward 0, and four synthetic controls "
                    "validated adapter behavior; neither establishes quality across all 2,698 tasks."
                ),
                dataset=TASKTROVE_RELEASE,
                daytona_snapshot_count=2698,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned release payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="XiaomiMiMo__MiMo-V2.6-RL-oss__cyber",
                upstream_name="XiaomiMiMo/MiMo-V2.6-RL-oss__cyber",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="cyber",
                tags=("agentic", "multi-turn", "license:apache-2.0", "language:unknown", EXCLUDED_TAG),
                notes=(
                    "All 1,000 canonical ARVO tasks with the full native SDK, recipes and restricted-user "
                    "runtime. Excluded: FWeindel/validated-tasks archived all 1,000 Cyber tasks in its "
                    "MiMo audit because they require separate operating-system users, and the pinned "
                    "payload's grading lifecycle runs through a host plugin package this repository does "
                    "not carry, so its scalar verifier exits 1. The audit matches every task archive to "
                    "its original input and pinned native packages, covering all 1,000 tasks. A no-op "
                    "control and a control that only wrote a note on canonical task arvo_35858 matched the "
                    "direct native grader at zero without execution errors. Those controls submitted no "
                    "input and executed no target; positive reproduction and independent benchmark-quality "
                    "review are pending. See [pinned runtime provenance](provenance/"
                    "XiaomiMiMo__MiMo-V2.6-RL-oss__cyber/source.json) for runtime revisions and file "
                    "hashes."
                ),
                dataset=TASKTROVE_RELEASE,
                daytona_snapshot_count=1000,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned release payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="XiaomiMiMo__MiMo-V2.6-RL-oss__general",
                upstream_name="XiaomiMiMo/MiMo-V2.6-RL-oss__general",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="general",
                tags=("agentic", "multi-turn", "license:apache-2.0", "language:unknown"),
                notes=(
                    "All 989 canonical general rows; 925 private MCP environments and 64 native-registry-"
                    "unavailable terminal tasks. Quality review pending at this release. The audit "
                    "matches every task archive and immutable asset reference to the original inputs and "
                    "pinned packages, covering all 989 tasks. Both no-delivery controls on one canonical "
                    "MCP task measured zero without errors; a benign GLM-5.3 Low endpoint check passed "
                    "separately. Nonempty task deliveries and independent quality review are pending. The "
                    "pinned native registry cannot execute the 64 terminal_bench rows; all are retained "
                    "with that limitation. See [pinned runtime provenance](provenance/XiaomiMiMo__MiMo-"
                    "V2.6-RL-oss__general/source.json) for runtime revisions and file hashes."
                ),
                dataset=TASKTROVE_RELEASE,
                daytona_snapshot_count=989,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned release payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                upstream_dataset="XiaomiMiMo__MiMo-V2.6-RL-oss__webdev",
                upstream_name="XiaomiMiMo/MiMo-V2.6-RL-oss__webdev",
                subset=None,
                build_path="Task Trove",
                origin=SourceOrigin.TASKTROVE,
                family="webdev",
                tags=("agentic", "multi-turn", "license:apache-2.0", "language:unknown", EXCLUDED_TAG),
                notes=(
                    "All 2,093 canonical webdev tasks with complete native rendering, query and group "
                    "grading sources. Excluded: grading runs webdev's complete group lifecycle - native "
                    "rendering, query grading and group finalization against externally configured vision "
                    "judges - through a host plugin package this repository does not carry, and the "
                    "pinned payload's scalar verifier exits 1, so no TaskSpec conversion reproduces the "
                    "reward. No validated or qc-dropped release covers this config. The audit matches "
                    "every task archive to its original input and pinned native packages, covering all "
                    "2,093 tasks. Canonical-image no-delivery controls measured zero. Four synthetic pages "
                    "completed native rendering, query grading and group finalization using Kimi K3; "
                    "query-fit scores below the upstream threshold of 0.2 produced four measured zeros "
                    "without invalid rows or dropped slices. These controls do not establish benchmark "
                    "quality; independent review is pending. See [pinned runtime provenance](provenance/"
                    "XiaomiMiMo__MiMo-V2.6-RL-oss__webdev/source.json) for runtime revisions and file "
                    "hashes."
                ),
                dataset=TASKTROVE_RELEASE,
                daytona_snapshot_count=1,
                daytona_count_basis=(
                    "production snapshot_identity over the pinned release payloads; task.toml environment config"
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.DEEPAUTONOMY,
                upstream_dataset=SCIENCECUA_DATASET,
                upstream_name="ScienceBoard-Verified",
                build_path="ScienceCUA intake",
                family="computer-use",
                tags=(
                    "agentic",
                    "multi-turn",
                    "eval",
                    "benchmark",
                    "computer-use",
                    "vision",
                    "license:mit",
                ),
                intended_use=IntendedUse.EVAL,
                upstream_url=SCIENCECUA_TREE_URL,
                license_receipt=_sciencecua_license(),
                dataset=SourceReference(SCIENCECUA_REPO, SCIENCECUA_REVISION, SCIENCECUA_TREE_URL),
                notes=(
                    "Pending environment repair, not a licence or data defect. ScienceBoard-Verified is the "
                    "audited computer-use benchmark released with ScienceCUA: its task definitions drive six "
                    "GUI applications (Celestia, ChimeraX, GRASS GIS, KAlgebra, Lean 4 in VS Code, TeXstudio) "
                    "through a GNOME desktop, and its graders read the running application over the guest's "
                    "HTTP server, so the agent's machine and the grader both need the released guest rather "
                    "than a container. The guest is pinned separately at "
                    f"{SCIENCECUA_ENVIRONMENT_REPO}@{SCIENCECUA_ENVIRONMENT_REVISION} as one 22.3 GB VM.zip "
                    "holding the sci_bench and sci_bench_miktex_ready snapshots (LFS sha256 "
                    "4ee1cb7e5fc730959c665d83dff08f6ab07c60dd9cec48e1499c94940d7c673b), run under VMware "
                    "Workstation Pro through vmrun, with the per-application builds of the release's own "
                    "staff manual and the ChimeraX fixture structures (PDB, AlphaFold, UniProt) bundled in "
                    "the repository. Iris serves registry images and the desktop-v1 provider runs an X "
                    "display inside a container, so no Daytona image can host this appliance today; the "
                    "source is declared Pending with this repair instead of being excluded for it. Repair, "
                    "in order: build the guest as OCI images per application family that carry the guest "
                    "server, the application build and the task fixtures; lower tasks/VM/<app>/<id>.json "
                    "into TaskSpecs whose grader runs the released sci/<app>/task.py against that image; "
                    "then measure, sample and admit the population. Census evidence: "
                    f"{SCIENCECUA_CENSUS_URI} (168 tasks over the six applications, 479 repository files at "
                    "the pin)."
                ),
            )
        ),
    ]
