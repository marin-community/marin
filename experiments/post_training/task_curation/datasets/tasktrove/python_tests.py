# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove Python implementation tasks graded by one hidden pytest file.

Each source ships one pytest file and, usually, a ``solution/solution.py`` oracle. Agents write
files under ``/app``. Unitsyn's agent writes the fixed solution file. Each agent environment
replays its archived Dockerfile on its pinned base. Hidden tests run in the source's ``grader``
environment.
"""

from dataclasses import dataclass, field, replace

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt, LicenseSourcePin
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.inputs import ConversionContext, required_grader_environment
from taskcompendium.pipeline.models import Controls, Converter, ImportRejection, IntendedUse, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.environments import (
    CURRICULUM_EASY_GRADER_PACKAGES,
    GRADER_PACKAGES,
)
from experiments.post_training.task_curation.datasets.tasktrove.archives import (
    TASKTROVE_REPO,
    TASKTROVE_REVISION,
    TaskTroveConverter,
    tasktrove_source,
)
from experiments.post_training.task_curation.datasets.tasktrove.code import ANSWERABILITY_CRITERIA
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    archive_requirements,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import (
    SOLUTION_PATHS,
    solve_script,
    tasktrove_archive_task,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.python_unit_tests import (
    convert as convert_unit_tests,
)
from experiments.post_training.task_curation.datasets.tasktrove.source_defects import MULTIFILE_SOURCE_ID
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, process_rows
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

PYTHON_TESTS_CONTROLS = Controls(golden=solve_script)

PUBLIC_FIXTURE_CRITERION = """
Oracle solutions and hidden tests must not be shown to the solver; explicitly public setup tests are part
of the contract.
"""

PYTHON_BASIC_CRITERIA = f"""
Check that the public Python API, output filenames, return values, and exceptions agree with hidden tests.

Flag contradictory examples, unstated behavior, missing fixtures, and unavailable dependencies.
{PUBLIC_FIXTURE_CRITERION}
A passing oracle shows compatibility with tests; assess whether those tests cover the public specification.
"""

PYMETHODS_COMMON_CRITERIA = """
Check parameter meanings and essential transition rules against the tests and oracle; an algorithmic
constraint missing from the public request is a defect even when the oracle passes.

Do not equate a quantity, rate, time limit, and lower bound; identify concrete parameter mismatches.

Flag undefined behavior, missing fixtures, unavailable dependencies, and contradictory examples.

Hidden tests and oracle solutions are review evidence and must not be shown to the solving actor.

A passing oracle shows test compatibility, not specification coverage; cite a concrete defect when rejecting.
"""

CURRICULUM_EASY_RUBRIC = f"""
{PYTHON_BASIC_CRITERIA}
Check the Python entry point and each stated beginner-level rule against test cases, including empty input
and boundaries.
"""

CURRICULUM_MEDIUM_RUBRIC = f"""
For every boolean membership assertion in disclosed setup tests, derive the expected value from its literal
group fixture and the public parsing rule before deciding quality. Including assertions in the contract does
not excuse a contradiction with an explicit prose rule. Cite the fixture membership and contradictory
assertion when one exists.

Public setup tests may specify missing API details, but they do not override an explicit prose rule unless
the task states a precedence rule. A membership fixture that marks a listed member false contradicts a rule
that all listed members are true; cite the literal values.

Check that the public Python API, output filenames, return values, and exceptions agree with hidden tests.

The repair note explicitly exposes setup tests as API evidence; assess the request together with these
fixtures and flag contradictions between them.
{PUBLIC_FIXTURE_CRITERION}
A passing oracle shows compatibility with tests; assess whether those tests cover the public specification.

Check every stated algorithmic rule, mutation requirement, and boundary against the hidden tests; difficulty
alone is not a defect.
"""

E2EGIT_RUBRIC = f"""
{PYTHON_BASIC_CRITERIA}
Check calculator, banking, inventory, and library APIs against tests; inspect exact error messages and
whether filename normalization leaves any unstated behavior.
"""

E2EGIT_LARGE_RUBRIC = f"""
{PYTHON_BASIC_CRITERIA}
Check Calculator arithmetic methods and exact zero-division error messages; repeated calculator tasks need
duplicate review, and missing multiplication tests mean incomplete coverage.
"""

MULTIFILE_RUBRIC = f"""
Check that the public Python API, output filenames, return values, and exceptions agree with hidden tests.

The repair note explicitly exposes setup tests as API evidence; assess the request together with these
fixtures and flag contradictions between them.
{PUBLIC_FIXTURE_CRITERION}
A passing oracle shows compatibility with tests; assess whether those tests cover the public specification.

Check that every required file and import is specified and captured by the grading contract; flag tests that
require unavailable sibling modules.
"""

PYMETHODS_RUBRIC = f"""
For partitioning and scheduling problems, check whether contiguity, order, indivisibility, and coverage
restrictions are explicitly supplied. Construct a better valid solution under the public rules before
accepting a narrower hidden optimum.

Check tests against the stated input domain, including zero values and allowed worker counts. Reject a
contradiction in expected behavior; distinguish explicitly described edge cases from a merely abbreviated
constraints list.

Check method signatures, class context, return values, and exceptions against the hidden tests.
{PYMETHODS_COMMON_CRITERIA}"""

PYMETHODS_LARGE_RUBRIC = f"""
Verify that every function or class name and signature required by hidden imports is present in the public
request or public fixtures. A request to follow a provided signature is incomplete when no signature is
supplied; a conventional name is not a public API contract.

Check class context, method signatures, instance state, and dependency requirements against the hidden tests.
{PYMETHODS_COMMON_CRITERIA}"""

STACK_PYTEST_RUBRIC = """
Check that the adapted Stack Overflow request defines the tested API and supplies all relevant context.

Check that the named modules and package files in the public request are captured by the runtime; a
solution.py-only submission cannot implement a different named package.

Missing oracle controls imply verification uncertainty, not an automatically bad problem.

Flag undefined behavior, missing fixtures, unavailable dependencies, and contradictory examples.

Hidden tests and oracle solutions are review evidence and must not be shown to the solving actor.

A passing oracle shows test compatibility, not specification coverage; cite a concrete defect when rejecting.
"""

UNITSYN_RUBRIC = f"""
{ANSWERABILITY_CRITERIA}
Check that the requested Python API, filenames, return values, and exceptions agree with the hidden tests.

Look for tests that invent unstated behavior, incomplete definitions, missing fixtures, or dependencies.

A passing oracle proves compatibility with the supplied tests, not that the tests cover the specification.

A public example that contradicts the written rule is a defect even if the hidden tests follow the rule. Do
not dismiss incorrect example comments, off-by-one boundaries or required unspecified behavior as minor.
"""

UNITSYN_LARGE_RUBRIC = f"""
Check that the public Python API, filenames, return values, and exception behavior agree with the hidden
tests.
{PYMETHODS_COMMON_CRITERIA}"""


def convert_python_tests(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Capture the implementation and assets under the source workspace."""
    return tasktrove_archive_task(
        row,
        convert=convert_unit_tests,
        environment=archive_requirements(row.data),
        grader_environment=required_grader_environment(context),
        output_paths=("/app",),
    )


def convert_unitsyn(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Capture the fixed solution files, as the source's grader did."""
    return tasktrove_archive_task(
        row,
        convert=convert_unit_tests,
        environment=archive_requirements(row.data),
        grader_environment=required_grader_environment(context),
        output_paths=SOLUTION_PATHS,
    )


@dataclass(frozen=True)
class PythonTestsSource:
    config: str
    convert: Converter
    rubric: str
    info: SourceInfo = field(kw_only=True)
    version: str = "5"
    grader: Environment = GRADER_PACKAGES


SOURCES = {
    "curriculum_easy": PythonTestsSource(
        "DCAgent__exp_rpt_curriculum-easy",
        convert_python_tests,
        CURRICULUM_EASY_RUBRIC,
        grader=CURRICULUM_EASY_GRADER_PACKAGES,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_curriculum-easy",
            upstream_name="DCAgent/exp_rpt_curriculum-easy",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            license_receipt=LicenseReceipt(
                source_id="TaskTrove:DCAgent__exp_rpt_curriculum-easy",
                dataset_id="open-athena/task-trove-curriculum-easy-qc-20261215-v1",
                revision="02b5efb80f2cb814a42a3d1cdb148d1d7ac0657f",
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
                        url="https://huggingface.co/datasets/open-athena/task-trove-curriculum-easy-qc-20261215-v1/resolve/02b5efb80f2cb814a42a3d1cdb148d1d7ac0657f/README.md",
                        kind="wrapper_source",
                        sha256="6a4d51909b86a9ff5bccdc19b84c08cd027f63cd607a93bcded1cb732b9dd78e",
                        license_ids=[],
                        quoted_lines=[
                            "L34: Private pending release; upstream provenance "
                            "`open-thoughts/TaskTrove @ 02923004846e4e73862c20962f823a6d05100e7a`",
                        ],
                    ),
                ),
            ),
            notes=(
                "Self-contained pytest tasks. In a 10-task sample, empty and trivial submissions "
                "failed every task. Kept with the kata tag. This source resolves to the QC release "
                "open-athena/task-trove-curriculum-easy-qc-20261215-v1, whose build is recorded in "
                "CURRICULUM_EASY_QC_RECIPE_REVISION and which repairs the 2026-11-16 retained "
                "release; the 2026-12-04 canonical release belongs to the earlier curation run."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "curriculum_medium": PythonTestsSource(
        "DCAgent__exp_rpt_curriculum-medium-v2",
        convert_python_tests,
        CURRICULUM_MEDIUM_RUBRIC,
        version="6",
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_curriculum-medium-v2",
            upstream_name="DCAgent/exp_rpt_curriculum-medium-v2",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest tasks. In a 10-task sample, empty and trivial submissions "
                "failed every task. Kept with the kata tag."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "e2egit": PythonTestsSource(
        "DCAgent__exp_rpt_e2egit-v2",
        convert_python_tests,
        E2EGIT_RUBRIC,
        version="8",
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_e2egit-v2",
            upstream_name="DCAgent/exp_rpt_e2egit-v2",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python", "language:javascript"),
            notes=(
                "Self-contained pytest tasks. Empty and trivial submissions failed all 10 sampled "
                "tasks; exact instruction dedup handles overlap with the large cut."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "e2egit_large": PythonTestsSource(
        "DCAgent__exp_rpt_e2egit-large",
        convert_python_tests,
        E2EGIT_LARGE_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_e2egit-large",
            upstream_name="DCAgent/exp_rpt_e2egit-large",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest tasks. Empty and trivial submissions failed all 10 sampled "
                "tasks; exact instruction dedup handles repeated katas."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "multifile": PythonTestsSource(
        MULTIFILE_SOURCE_ID,
        convert_python_tests,
        MULTIFILE_RUBRIC,
        version="10",
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_multifile-v3",
            upstream_name="DCAgent/exp_rpt_multifile-v3",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained multi-file pytest tasks. In a 10-task sample, empty and trivial "
                "submissions failed every task. Kept with the kata tag."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "pymethods": PythonTestsSource(
        "DCAgent__exp_rpt_pymethods2test-v3",
        convert_python_tests,
        PYMETHODS_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_pymethods2test-v3",
            upstream_name="DCAgent/exp_rpt_pymethods2test-v3",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest katas with shipped Python oracles. All 10 sampled oracles "
                "passed, while empty and trivial submissions failed."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "pymethods_large": PythonTestsSource(
        "DCAgent__exp_rpt_pymethods2test-large-v2",
        convert_python_tests,
        PYMETHODS_LARGE_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_pymethods2test-large-v2",
            upstream_name="DCAgent/exp_rpt_pymethods2test-large-v2",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest katas with shipped Python oracles. All 10 sampled oracles "
                "passed, while empty and trivial submissions failed."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "unitsyn": PythonTestsSource(
        "DCAgent__exp_rpt_unitsyn-python-v4",
        convert_unitsyn,
        UNITSYN_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_unitsyn-python-v4",
            upstream_name="DCAgent/exp_rpt_unitsyn-python-v4",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest katas with shipped Python oracles. The standardized mode "
                "passed all 10 sampled oracles and rejected all 10 empty submissions."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "unitsyn_large": PythonTestsSource(
        "DCAgent__exp_rpt_unitsyn-python-large-v2",
        convert_python_tests,
        UNITSYN_LARGE_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_unitsyn-python-large-v2",
            upstream_name="DCAgent/exp_rpt_unitsyn-python-large-v2",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest katas with shipped Python oracles. All 10 sampled oracles "
                "passed, while empty and trivial submissions failed."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
    "stack_pytest": PythonTestsSource(
        "DCAgent__exp_rpt_stack-pytest-v2",
        convert_python_tests,
        STACK_PYTEST_RUBRIC,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset="DCAgent__exp_rpt_stack-pytest-v2",
            upstream_name="DCAgent/exp_rpt_stack-pytest-v2",
            subset=None,
            build_path="Task Trove",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python"),
            notes=(
                "Self-contained pytest tasks. In a 10-task sample, empty and trivial submissions "
                "failed every task. Kept with the kata tag."
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
    ),
}


CURRICULUM_EASY_QC_VERSION = "2026.12.15.1"
CURRICULUM_EASY_QC_REPO = "open-athena/task-trove-curriculum-easy-qc-20261215-v1"
CURRICULUM_EASY_QC_REVISION = "02b5efb80f2cb814a42a3d1cdb148d1d7ac0657f"
CURRICULUM_EASY_QC_ROWS = 502
"""The repaired curriculum_easy release: launch27 QC lane, private pending release."""

CURRICULUM_EASY_QC_RECIPE_REVISION = (
    "marin-community/marin-logbooks codex/12695-curriculum-easy-qc @ "
    "643c97856c3b8a33eccdaadf520adea5e9667ae6 "
    "logbooks/12695-curriculum-easy-qc/scripts/build_release.py"
)
"""The campaign scripts that rebuilt and published the release: they repair 22 task specs, exclude
3, and move the verifier environment to the extended curriculum grader lock. The per-task repair
records that the build reads, and the test and reference files themselves, stay in the private
pending release, so this pin records the procedure and not its inputs."""

CURRICULUM_EASY_QC_COHORT = PrebuiltCohort(
    name="tasktrove-curriculum_easy",
    version=CURRICULUM_EASY_QC_VERSION,
    repo=CURRICULUM_EASY_QC_REPO,
    revision=CURRICULUM_EASY_QC_REVISION,
    expected_rows=CURRICULUM_EASY_QC_ROWS,
)

PREBUILT_COHORTS: dict[str, PrebuiltCohort] = {
    "curriculum_easy": CURRICULUM_EASY_QC_COHORT,
}


def _source(name: str, source: PythonTestsSource) -> RlDataSource:
    cohort = PREBUILT_COHORTS.get(name)
    if cohort is not None:
        return RlDataSource(
            pipeline=import_canonical_prebuilt,
            info=replace(
                source.info,
                upstream_url=huggingface_dataset_url(TASKTROVE_REPO, TASKTROVE_REVISION),
                dataset=cohort.dataset,
            ),
            config=cohort,
        )
    return RlDataSource(
        pipeline=process_rows,
        info=source.info,
        config=CurationRecipe(
            name=f"tasktrove-{name}",
            source=tasktrove_source(source.config),
            convert=TaskTroveConverter(source.config, source.convert),
            version=source.version,
            intended_use=IntendedUse.TRAIN,
            rubric=source.rubric,
            controls=PYTHON_TESTS_CONTROLS,
            grader=source.grader,
        ),
    )


def sources() -> list[RlDataSource]:
    return [_source(name, source) for name, source in SOURCES.items()]
