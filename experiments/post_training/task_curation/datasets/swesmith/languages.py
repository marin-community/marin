# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SWE-smith Java and Go repository repairs on the release's own per-repository images.

``SWE-bench/SWE-smith-java`` and ``SWE-bench/SWE-smith-go`` publish one row per bug a synthetic mutation
introduced into a real repository: the mutation patch, the fail-to-pass and pass-to-pass test ids the
source validated, and the image that validated them. Each released image carries the repository with one
branch per instance whose tip removes the tests and whose parent is the bug commit, so setup checks the
instance branch out at its parent and the agent starts on the broken tree with the tests present.

The verifier grades the released ids with verifyit's ``junit`` or ``gotest`` mode in a fresh machine built
from the released image. It restores every tracked test file from the bug commit before it runs the
repository's own suite, so an edited test cannot earn the reward, and both modes grade
``TestIdMatching.NAME_ONLY`` because a release records an id the way its own harness printed it: a Go row
names ``TestAdd`` or a ``TestAdd/case`` subtest, and a Maven-surefire Java row may name only the method,
while a report prefixes both with the package or class. A Go row's list can also carry its package's own
``FAIL`` summary line, which names no test, so the converter drops it. The gold patch is the row's
mutation reversed, which the oracle control applies before grading.
"""

import hashlib
import json
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import TaskResource
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.grader import grader_config
from taskcompendium.importers.harbor.images import registry_reference
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
)
from taskcompendium.pipeline.controls import OracleCommand
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import GotestSpec, JunitSpec, Spec, TestIdMatching, render_spec

from experiments.post_training.task_curation.datasets.environments import VERIFYIT_PACKAGE
from experiments.post_training.task_curation.datasets.harbor_cohorts import image_digest
from experiments.post_training.task_curation.datasets.swesmith.profiles import (
    GO_PROFILES,
    JAVA_PROFILES,
    TestProfile,
    report_glob,
    repository_key,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import TEST_SH_REWARD
from experiments.post_training.task_curation.datasets.tasktrove.conversion.verifyit_build import verifyit_build_context
from experiments.post_training.task_curation.datasets.tasktrove.repository_build import VERIFIER_SPEC, VERIFYIT_SCRIPT
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

JAVA_DATASET = "SWE-smith-java"
JAVA_REPO = "SWE-bench/SWE-smith-java"
JAVA_REVISION = "1172df9919a8232e066562dfdb6e0193156de0c4"
JAVA_CARD_SHA256 = "cc9805121a714a3d2323cb32c096313836ae3807594f20ccb8a03489c1d217b1"
# The row, image and no-issue counts are measurements over the pinned train parquet, counted once per
# repository for the images because the grader machine is built from the row's released image.
JAVA_ROWS = 7470
JAVA_IMAGES = 59
JAVA_WITHOUT_ISSUE = 766
GO_DATASET = "SWE-smith-go"
GO_REPO = "SWE-bench/SWE-smith-go"
GO_REVISION = "d2f6ecc2cf8ae1af00fc790801bbacfa2913e015"
GO_CARD_SHA256 = "6bb7580e3cb6c72507428b530dd8a9bdce18991a35250ad9a40a1cb9a3fe518c"
GO_ROWS = 8212
GO_IMAGES = 87
GO_WITHOUT_ISSUE = 6583
SWESMITH_PROJECT = "SWE-bench/SWE-smith"
SWESMITH_COMMIT = "9b74ac08118a85c39c356802f7961893af73e07f"
SWESMITH_LICENSE_URL = f"https://raw.githubusercontent.com/{SWESMITH_PROJECT}/{SWESMITH_COMMIT}/LICENSE"
SWESMITH_LICENSE_SHA256 = "f5485bde0430fdbecd6efc6b704ab330257f4581e51d90687cc265b92c35202b"
VERSION = "2026.12.29.1"
RESOLVED_AT = "2026-12-26T12:00:00+00:00"
"""When both receipts read the release card and the SWE-smith licence file."""
WORKDIR = "/testbed"
BUG_COMMIT_RECORD = "swesmith-bug-commit"
"""Where setup records the commit the verifier restores the tests from, in the checkout's git directory."""
CONFIG_FILE = "config.json"
VERIFIER_SCRIPT = "test.sh"
FIX_PATCH = "/tmp/swesmith-fix.patch"
"""The released mutation the gold control applies in reverse."""
FIX_LOG = "/tmp/swesmith-fix.log"
"""The apply output the gold control prints when the reverse patch fails."""
SUBSET = "train"
"""The one split both releases publish and every id here names."""
JAVA_TEST_PATH = r"(^|/)(src/(test|it)|test|tests)/|Tests?\.java$"
"""The tracked files the release treats as Java tests, restored before the suite runs."""
GO_TEST_PATH = r"_test\.go$"
"""The tracked files the release treats as Go tests, restored before the suite runs."""
GO_TEST_PREFIXES = ("Test", "Benchmark", "Example", "Fuzz")
"""The only Go functions the toolchain reports as tests, so what a released Go id names."""
MACHINE_CPUS = 4
MACHINE_MEMORY_MB = 8192
MACHINE_STORAGE_MB = 10240
"""Daytona caps one sandbox at 10 GiB of disk, which is also the cohort's normalized shape."""
VERIFIER_TIMEOUT = 7200.0
"""One suite plus the test restore, with room for the slowest released repository."""
FAMILY = "swe-repo"
TAGS = ("agentic", "multi-turn", "swe", FAMILY)
"""The catalog tags every SWE-smith task and source carries, before its language and licence."""
IMAGE_COUNT_BASIS = (
    "distinct released image_name values over the pinned train parquet, counted once per repository: "
    "the grader machine is built from the same released image"
)
PREAMBLE = """\
You are resolving a reported bug in a repository checked out at {workdir}.

Do not search for, open, fetch, view, or copy this task's reference solution or the upstream fix. That
includes the upstream repository, its mirrors and forks, issues, pull requests, commits, branches, tags,
reflogs, release notes, changelogs, CI logs, and pages that summarize the fix. Work from the checked-out
tree, its current-branch history, and the repository's own tests.

The verifier restores the repository's tracked test files from the bug revision before it runs them, so
changes to tests or test fixtures do not count. Fix the source."""
ID_PREVIEW = 40
"""Fail-to-pass ids shown in the instruction; the suite itself lists the rest."""


class Language(StrEnum):
    """The released language a row belongs to, which selects its profiles and grading mode."""

    GO = "go"
    JAVA = "java"


@dataclass(frozen=True)
class ConversionState:
    """The row fields the task, its instruction and its verifier share."""

    language: Language
    repository: str
    instance_id: str
    problem_statement: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    bug_patch: str
    image_name: str
    profile: TestProfile
    report: str
    """The report glob this row's suite writes, which the junit mode reads."""


def _tags(language: Language) -> tuple[str, ...]:
    """The catalog tags for one released language."""
    return (*TAGS, f"language:{language.value}")


def _profile(language: Language, repository: str) -> TestProfile | None:
    """The released suite for this row's repository, or ``None`` when the release lists none."""
    profiles = GO_PROFILES if language is Language.GO else JAVA_PROFILES
    return profiles.get(repository_key(repository))


def _is_package_summary(test_id: str) -> bool:
    """Whether a released Go id is a package's own ``FAIL`` line rather than a test.

    The toolchain reports only functions named ``Test*``, ``Benchmark*``, ``Example*`` or ``Fuzz*``, so
    an id names a test when one of its path segments is such a function, either bare (``TestAdd/case``)
    or behind a package path (``example.com/m/pkg.TestAdd``). The release's log parser also records the
    package's own ``FAIL`` summary line, such as ``gorm.io/gorm/callbacks``, which names no test and is
    not something ``go test -json`` reports as one.
    """
    if "/" not in test_id:
        return False
    names = (segment.rpartition(".")[2] for segment in test_id.split("/"))
    return not any(name.startswith(GO_TEST_PREFIXES) for name in names)


def _released_ids(language: Language, values: Sequence[str]) -> tuple[str, ...]:
    """The row's graded ids: a Go package's summary line is dropped, every test id is kept."""
    ids = tuple(str(value) for value in values)
    return tuple(value for value in ids if not _is_package_summary(value)) if language is Language.GO else ids


def _rejection(data: dict, language: Language) -> str | None:
    """The defect that makes a row ungradeable, or ``None`` when the row is well formed."""
    if not str(data.get("instance_id") or ""):
        return "missing_instance_id"
    if not str(data.get("image_name") or ""):
        return "missing_image_name"
    if not isinstance(data.get("patch"), str) or not data["patch"].strip():
        return "missing_mutation_patch"
    for field in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        ids = data.get(field)
        if not isinstance(ids, list) or not all(isinstance(value, str) and value.strip() for value in ids):
            return f"malformed_{field.lower()}"
    if not _released_ids(language, data["FAIL_TO_PASS"]):
        return "no_fail_to_pass"
    if _profile(language, str(data.get("repo") or "")) is None:
        return "unlisted_repository"
    return None


def conversion_state(data: dict, language: Language) -> ConversionState:
    """Read the fields every later stage of the conversion needs from one released row."""
    repository = str(data["repo"])
    profile = _profile(language, repository)
    assert profile is not None
    return ConversionState(
        language=language,
        repository=repository,
        instance_id=str(data["instance_id"]),
        problem_statement=str(data.get("problem_statement") or ""),
        fail_to_pass=_released_ids(language, data["FAIL_TO_PASS"]),
        pass_to_pass=_released_ids(language, data["PASS_TO_PASS"]),
        bug_patch=str(data["patch"]),
        image_name=str(data["image_name"]),
        profile=profile,
        report=report_glob(repository_key(repository)),
    )


def _instruction(state: ConversionState) -> str:
    lines = [PREAMBLE.format(workdir=WORKDIR), ""]
    statement = state.problem_statement.strip()
    if statement:
        lines += ["The bug report:", "", statement, ""]
    else:
        lines += [
            "The repository's own test suite reports this bug and the failing tests below name it.",
            "",
        ]
    shown = state.fail_to_pass[:ID_PREVIEW]
    lines += ["These tests fail on the current tree and must pass when you are done:"]
    lines += [f"- {value.replace(chr(10), ' ')}" for value in shown]
    if len(state.fail_to_pass) > len(shown):
        lines += [f"- ... and {len(state.fail_to_pass) - len(shown)} more in the suite"]
    lines += ["", f"{len(state.pass_to_pass)} further tests must keep passing."]
    lines += [
        "",
        f"Run the suite from `{WORKDIR}` with the repository's own build; the verifier runs",
        "`" + state.profile.command + "` and grades exactly these test ids.",
    ]
    return "\n".join(lines)


def _record(workdir: str) -> str:
    """The shell expression for the commit record setup leaves in the checkout's git directory."""
    return f'"$(git -C {workdir} rev-parse --absolute-git-dir)/{BUG_COMMIT_RECORD}"'


def checkout_command(instance_id: str, workdir: str = WORKDIR) -> str:
    """Check the instance branch out at its bug commit, which restores the tests the tip removes."""
    branch = shlex.quote(instance_id)
    return "\n".join(
        [
            "set -eu",
            f"cd {workdir}",
            f"git config --global --add safe.directory {workdir} || true",
            # The release's images were cloned before the instance branches were pushed, which is why
            # the source's own harness fetches the branch before it checks the instance out.
            f"if ! git checkout --force --quiet {branch} 2>/dev/null; then",
            f"  git fetch --quiet --no-tags origin {branch}",
            f"  git checkout --force --quiet {branch} 2>/dev/null || git checkout --force --quiet FETCH_HEAD",
            "fi",
            "git checkout --force --quiet HEAD~1",
            f"git rev-parse HEAD > {_record(workdir)}",
        ]
    )


def restore_command(pattern: str, workdir: str = WORKDIR) -> str:
    """Put the tracked test files back the way the bug commit has them before the suite runs."""
    selector = shlex.quote(pattern)
    return "\n".join(
        [
            "set -u",
            f"cd {workdir}",
            f"record={_record(workdir)}",
            'if [ ! -s "$record" ]; then echo "setup did not record the tree to grade" >&2; exit 1; fi',
            'bug="$(cat "$record")"',
            # A pipeline's own exit status is the loop's, which a later loop would overwrite, so hold
            # the file list first and fail the setup when one restore cannot be applied.
            f'tracked="$(git ls-tree -r --name-only "$bug" | grep -E {selector} || true)"',
            'if [ -n "$tracked" ]; then',
            "  printf '%s\\n' \"$tracked\" | while IFS= read -r path; do",
            '    git checkout --force "$bug" -- "$path" || exit 1',
            '  done || { echo "could not restore the released test files" >&2; exit 1; }',
            "fi",
            f'added="$(git ls-files --others --exclude-standard | grep -E {selector} || true)"',
            'if [ -n "$added" ]; then',
            "  printf '%s\\n' \"$added\" | while IFS= read -r path; do",
            '    rm -f -- "$path" || exit 1',
            '  done || { echo "could not drop the added test files" >&2; exit 1; }',
            "fi",
        ]
    )


def _shell_command(command: str) -> str:
    return f"bash -c {shlex.quote(command)}"


def verifier_spec(state: ConversionState) -> Spec:
    """The verifyit mode that grades this language's released ids."""
    if state.language is Language.GO:
        return GotestSpec(
            args=("-v",),
            must_pass=state.fail_to_pass,
            must_not_break=state.pass_to_pass,
            setup=restore_command(GO_TEST_PATH),
            timeout=state.profile.timeout,
            workspace=WORKDIR,
            id_matching=TestIdMatching.NAME_ONLY,
        )
    # A released Java command is graded by its reports: a Gradle line ends in the release's own
    # ``|| true``, and a Maven line exits 1 on a failing suite, which the junit mode accepts.
    return JunitSpec(
        command=_shell_command(state.profile.command),
        report=state.report,
        must_pass=state.fail_to_pass,
        must_not_break=state.pass_to_pass,
        setup=restore_command(JAVA_TEST_PATH),
        timeout=state.profile.timeout,
        workspace=WORKDIR,
        id_matching=TestIdMatching.NAME_ONLY,
    )


def _image(image_name: str) -> str:
    """The released image pinned by digest, as the task and its grader both name it."""
    return f"{registry_reference(image_name)}@{image_digest(image_name)}"


def _grader_environment(image: str) -> EnvironmentRequirements:
    """A fresh machine of the released image with verifyit installed, sized like the agent's."""
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=verifyit_build_context(f"FROM {image}\nWORKDIR {WORKDIR}\n", (), package=VERIFYIT_PACKAGE),
        network=NetworkPolicy.ALLOW,
        cpus=MACHINE_CPUS,
        memory_mb=MACHINE_MEMORY_MB,
        storage_mb=MACHINE_STORAGE_MB,
    )


def _verifier(state: ConversionState) -> tuple[TaskResource, ...]:
    """The verifier specification, its runner script, and the configuration the gold control reads."""
    config = {"workdir": WORKDIR, "bug_patch": state.bug_patch}
    return (
        inline_resource(VERIFIER_SPEC, render_spec(verifier_spec(state)).encode()),
        inline_resource(VERIFIER_SCRIPT, VERIFYIT_SCRIPT).model_copy(update={"mode": "0755"}),
        inline_resource(CONFIG_FILE, json.dumps(config, allow_nan=False, sort_keys=True).encode()),
    )


def _golden_command(bug_patch: str, workdir: str) -> str:
    """Reverse the released mutation, which is the fix the source validated."""
    delimiter = "SWESMITH_FIX_" + hashlib.sha256(bug_patch.encode()).hexdigest()[:16]
    return "\n".join(
        [
            "set -u",
            f"cd {workdir}",
            f"cat > {FIX_PATCH} <<'{delimiter}'",
            bug_patch.rstrip("\n"),
            delimiter,
            "(\n"
            f"  git apply --reverse --verbose {FIX_PATCH} ||\n"
            f"    git apply --reverse --verbose --ignore-space-change --ignore-whitespace {FIX_PATCH} ||\n"
            f"    patch -p1 -R --batch --fuzz=5 -i {FIX_PATCH}\n"
            f") > {FIX_LOG} 2>&1 || {{ cat {FIX_LOG} >&2; exit 1; }}",
        ]
    )


def golden_fix(task: TaskSpec) -> OracleCommand:
    """The fix the source validated: the released mutation patch applied in reverse."""
    config = grader_config(task)
    patch = config.get("bug_patch")
    workdir = config.get("workdir")
    if not isinstance(patch, str) or not patch.strip() or not isinstance(workdir, str):
        raise ValueError("A SWE-smith task carries the mutation patch and workdir its control reverses")
    return OracleCommand(command=_golden_command(patch, workdir))


def convert(row: RawRow, context: ConversionContext, *, language: Language) -> TaskSpec | ImportRejection:
    """Lower one released row onto its own image, graded by its released suite in a fresh machine."""
    del context
    data = dict(row.data)
    defect = _rejection(data, language)
    if defect is not None:
        return source_defect(defect, str(data.get("instance_id") or ""))
    state = conversion_state(data, language)
    image = _image(state.image_name)
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=_instruction(state)),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=image,
            working_directory=WORKDIR,
            setup_commands=(checkout_command(state.instance_id),),
            network=NetworkPolicy.ALLOW,
            capabilities=("shell", "filesystem"),
            cpus=MACHINE_CPUS,
            memory_mb=MACHINE_MEMORY_MB,
            storage_mb=MACHINE_STORAGE_MB,
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", f"/tests/{VERIFIER_SCRIPT}"),
            cwd="/",
            placement=GraderMachine(
                environment=_grader_environment(image),
                artifacts=(VerifierArtifact(source=WORKDIR, target=WORKDIR, kind=ArtifactKind.DIRECTORY),),
            ),
            answer_path=None,
            reward=TEST_SH_REWARD,
            timeout=VERIFIER_TIMEOUT,
        ),
        resources=ResourceGroups(verifier=_verifier(state)),
        tags=_tags(language),
        labels={
            "language": language.value,
            "repository": state.repository,
            "instance": state.instance_id,
            "issue_text": "present" if state.problem_statement else "absent",
        },
    )


def convert_java(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    return convert(row, context, language=Language.JAVA)


def convert_go(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    return convert(row, context, language=Language.GO)


def java_license_receipt() -> LicenseReceipt:
    """The SWE-smith project's MIT licence, which the card omits, at the release's upstream commit."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.SWE_BENCH, JAVA_DATASET, SUBSET, None),
        dataset_id=JAVA_REPO,
        revision=JAVA_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{JAVA_REPO}/blob/{JAVA_REVISION}/README.md",
                kind="readme",
                sha256=JAVA_CARD_SHA256,
                license_ids=[],
                quoted_lines=["dataset_info:"],
            ),
            LicenseEvidence(
                url=SWESMITH_LICENSE_URL,
                kind="licence_file",
                sha256=SWESMITH_LICENSE_SHA256,
                license_ids=["mit"],
                quoted_lines=["MIT License", "Copyright (c) 2025 John Yang"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def go_license_receipt() -> LicenseReceipt:
    """The card's MIT declaration at the pinned revision."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.SWE_BENCH, GO_DATASET, SUBSET, None),
        dataset_id=GO_REPO,
        revision=GO_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{GO_REPO}/blob/{GO_REVISION}/README.md",
                kind="readme_license",
                sha256=GO_CARD_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def _source(
    *,
    dataset: str,
    repo: str,
    revision: str,
    rows: int,
    images: int,
    without_issue: int,
    language: Language,
    receipt: LicenseReceipt,
    convert_row: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection],
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SWE_BENCH,
            upstream_dataset=dataset,
            upstream_name=f"SWE-smith {language.value} repository repairs",
            upstream_url=f"https://huggingface.co/datasets/{repo}/tree/{revision}",
            subset=SUBSET,
            family=FAMILY,
            task_format=TaskFormat.TASKCOMPENDIUM,
            build_path="Per-repository release images with the source's own instance branches and test ids",
            tags=(*_tags(language), "license:mit"),
            license_receipt=receipt,
            daytona_snapshot_count=images,
            daytona_count_basis=IMAGE_COUNT_BASIS,
            notes=(
                f"The release's {rows:,} train rows at the {repo} pin over {images} repositories. Each row "
                "runs in the per-repository image the source validated it in, and a fresh machine of that "
                "image runs the repository's own suite over the released fail-to-pass and pass-to-pass "
                f"ids. {without_issue:,} rows ship no issue text and name their failing tests instead. "
                "Rows whose repository the release's profile tables do not list, or that carry no "
                "fail-to-pass id, are rejected as source defects."
            ),
        ),
        config=CurationRecipe(
            name=f"swesmith-{language.value}",
            version=VERSION,
            source=HfSource(repo, revision, ("data/train-*.parquet",), SourceFormat.PARQUET),
            convert=convert_row,
            intended_use=IntendedUse.TRAIN,
            controls=Controls(golden=golden_fix, memory_mb=MACHINE_MEMORY_MB, storage_mb=MACHINE_STORAGE_MB),
            web_hosts=("auth.docker.io", "registry-1.docker.io"),
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source(
            dataset=JAVA_DATASET,
            repo=JAVA_REPO,
            revision=JAVA_REVISION,
            rows=JAVA_ROWS,
            images=JAVA_IMAGES,
            without_issue=JAVA_WITHOUT_ISSUE,
            language=Language.JAVA,
            receipt=java_license_receipt(),
            convert_row=convert_java,
        ),
        _source(
            dataset=GO_DATASET,
            repo=GO_REPO,
            revision=GO_REVISION,
            rows=GO_ROWS,
            images=GO_IMAGES,
            without_issue=GO_WITHOUT_ISSUE,
            language=Language.GO,
            receipt=go_license_receipt(),
            convert_row=convert_go,
        ),
    ]
