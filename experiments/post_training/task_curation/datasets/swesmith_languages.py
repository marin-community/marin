# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SWE-smith Java and Go repository-repair rows on the release's own per-repository images.

``SWE-bench/SWE-smith-java`` and ``SWE-bench/SWE-smith-go`` publish one row per bug a synthetic mutation
introduced into a real repository: the mutation patch, the fail-to-pass and pass-to-pass test ids the
source validated, and the image it validated them in. Each image carries the repository with one branch
per instance, whose tip removes the tests and whose parent is the bug commit. Setup therefore checks the
instance branch out at its parent, so the agent starts on the broken tree with the tests present.

The verifier runs the repository's own suite inside the same machine and compares the released test ids
against the JUnit XML or ``go test`` output, restoring the tracked test files from the bug commit first so
an edited test cannot earn the reward. The upstream ``swesmith/profiles`` tables name the per-repository
test command and timeout, which ``swesmith_test_profiles.json`` pins at the same release. The gold patch
is the row's mutation reversed, which the oracle control applies before grading.
"""

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.grader import grader_config
from taskcompendium.importers.harbor.images import registry_reference, resolve_image_digest
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.controls import OracleCommand
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
JAVA_DATASET = "SWE-smith-java"
JAVA_REPO = "SWE-bench/SWE-smith-java"
JAVA_REVISION = "1172df9919a8232e066562dfdb6e0193156de0c4"
JAVA_CARD_SHA256 = "cc9805121a714a3d2323cb32c096313836ae3807594f20ccb8a03489c1d217b1"
JAVA_COUNT = 7470
JAVA_IMAGES = 59
JAVA_WITHOUT_ISSUE = 766
GO_DATASET = "SWE-smith-go"
GO_REPO = "SWE-bench/SWE-smith-go"
GO_REVISION = "d2f6ecc2cf8ae1af00fc790801bbacfa2913e015"
GO_CARD_SHA256 = "6bb7580e3cb6c72507428b530dd8a9bdce18991a35250ad9a40a1cb9a3fe518c"
GO_COUNT = 8212
GO_IMAGES = 87
GO_WITHOUT_ISSUE = 6583
SWESMITH_PROJECT = "SWE-bench/SWE-smith"
SWESMITH_COMMIT = "9b74ac08118a85c39c356802f7961893af73e07f"
SWESMITH_LICENSE_URL = f"https://raw.githubusercontent.com/{SWESMITH_PROJECT}/{SWESMITH_COMMIT}/LICENSE"
SWESMITH_LICENSE_SHA256 = "f5485bde0430fdbecd6efc6b704ab330257f4581e51d90687cc265b92c35202b"
VERSION = "2026.12.26.1"
PROFILES = json.loads((HERE / "swesmith_test_profiles.json").read_text(encoding="utf-8"))
"""Each released repository's own test command and timeout, read from the upstream profile tables."""
GRADE_SCRIPT = "swesmith_grade.sh"
NORMALIZE_AWK = "swesmith_normalize.awk"
JUNIT_RECORDS_AWK = "swesmith_junit_records.awk"
GO_RECORDS_AWK = "swesmith_go_records.awk"
REWARD_AWK = "swesmith_reward.awk"
WORKDIR = "/testbed"
BUG_COMMIT_FILE = "/tmp/swesmith-bug-commit"
"""Where setup records the bug commit the verifier restores test files from."""
MACHINE_CPUS = 4
MACHINE_MEMORY_MB = 8192
MACHINE_STORAGE_MB = 10240
"""Daytona caps one sandbox at 10 GiB of disk, which is also the cohort's normalized shape."""
VERIFIER_TIMEOUT = 7200.0
FAMILY = "swe-repo"
IMAGE_COUNT_BASIS = "distinct released image_name values over the pinned train parquet"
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


def _record_file(ids: tuple[str, ...]) -> bytes:
    """Encode ids with a record separator so an id may itself contain newlines."""
    return "".join(f"{value}\x1e" for value in ids).encode()


@dataclass(frozen=True)
class TestProfile:
    """The released repository's test command and the suite timeout the source validated it under."""

    command: str
    timeout: float


@dataclass(frozen=True)
class ConversionState:
    """The row fields the task, its instruction and its verifier share."""

    instance_id: str
    problem_statement: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    bug_patch: str
    image_name: str
    command: str
    timeout: float


def _find_rejection(data: dict, language: str) -> str | None:
    """The defect that makes a row ungradeable, or ``None`` when the row is well formed."""
    instance_id = str(data.get("instance_id") or "")
    if not instance_id:
        return "missing_instance_id"
    if not str(data.get("image_name") or ""):
        return "missing_image_name"
    if not isinstance(data.get("patch"), str):
        return "missing_mutation_patch"
    for field in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        ids = data.get(field)
        if not isinstance(ids, list) or not all(isinstance(value, str) and value.strip() for value in ids):
            return f"malformed_{field.lower()}"
    if not data["FAIL_TO_PASS"]:
        return "no_fail_to_pass"
    return None if _profile(data, language) is not None else "unlisted_repository"


def _profile(data: dict, language: str) -> TestProfile | None:
    """The released test command for this row's repository, or ``None`` when the release lists none."""
    entry = PROFILES.get(language, {}).get(_repository_key(str(data.get("repo") or "")))
    if entry is None:
        return None
    return TestProfile(command=str(entry["command"]), timeout=float(entry["timeout"]))


def _repository_key(repo: str) -> str:
    """``swesmith/Anuken__Mindustry.2ad41a90`` to the profile table's ``anuken/mindustry@2ad41a90``."""
    name = repo.partition("/")[2]
    mirror, _, short = name.rpartition(".")
    owner, _, repository = mirror.partition("__")
    return f"{owner}/{repository}@{short}".lower()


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
    fail_to_pass = state.fail_to_pass
    shown = fail_to_pass[:ID_PREVIEW]
    lines += ["These tests fail on the current tree and must pass when you are done:"]
    lines += [f"- {value.replace(chr(10), ' ')}" for value in shown]
    if len(fail_to_pass) > len(shown):
        lines += [f"- ... and {len(fail_to_pass) - len(shown)} more in the suite"]
    lines += ["", f"{len(state.pass_to_pass)} further tests must keep passing."]
    lines += [
        "",
        f"Run the suite from `{WORKDIR}` with the repository's own build; the verifier runs",
        "`" + state.command + "` and grades exactly these test ids.",
    ]
    return "\n".join(lines)


def _golden_command(bug_patch: str, workdir: str) -> str:
    """Reverse the released mutation, which is the fix the source validated."""
    delimiter = "SWESMITH_FIX_" + hashlib.sha256(bug_patch.encode()).hexdigest()[:16]
    return "\n".join(
        [
            "set -u",
            f"cd {workdir}",
            f"cat > /tmp/swesmith-fix.patch <<'{delimiter}'",
            bug_patch.rstrip("\n"),
            delimiter,
            "(\n"
            "  git apply --reverse --verbose /tmp/swesmith-fix.patch ||\n"
            "    git apply --reverse --verbose --ignore-space-change --ignore-whitespace /tmp/swesmith-fix.patch ||\n"
            "    patch -p1 -R --batch --fuzz=5 -i /tmp/swesmith-fix.patch\n"
            ") > /tmp/swesmith-fix.log 2>&1 || { cat /tmp/swesmith-fix.log >&2; exit 1; }",
        ]
    )


def golden_fix(task: TaskSpec) -> OracleCommand | None:
    """The fix the source validated: its mutation patch applied in reverse."""
    config = grader_config(task)
    patch = config.get("bug_patch")
    workdir = config.get("workdir")
    if not isinstance(patch, str) or not patch.strip() or not isinstance(workdir, str):
        return None
    return OracleCommand(command=_golden_command(patch, workdir))


def _verifier_resources(state: ConversionState) -> tuple:
    return (
        inline_resource(GRADE_SCRIPT, (HERE / GRADE_SCRIPT).read_bytes()),
        inline_resource(NORMALIZE_AWK, (HERE / NORMALIZE_AWK).read_bytes()),
        inline_resource(JUNIT_RECORDS_AWK, (HERE / JUNIT_RECORDS_AWK).read_bytes()),
        inline_resource(GO_RECORDS_AWK, (HERE / GO_RECORDS_AWK).read_bytes()),
        inline_resource(REWARD_AWK, (HERE / REWARD_AWK).read_bytes()),
        inline_resource("fail_to_pass.ids", _record_file(state.fail_to_pass)),
        inline_resource("pass_to_pass.ids", _record_file(state.pass_to_pass)),
        inline_resource(
            "config.json",
            json.dumps(
                {"workdir": WORKDIR, "bug_patch": state.bug_patch},
                allow_nan=False,
                sort_keys=True,
            ).encode(),
        ),
    )


@cache
def _image_digest(reference: str) -> str:
    """Pin one released image to the digest the registry serves, once per process."""
    return resolve_image_digest(reference)


def conversion_state(data: dict, language: str) -> ConversionState:
    """Read the fields every later stage of the conversion needs from one released row."""
    profile = _profile(data, language)
    assert profile is not None
    return ConversionState(
        instance_id=str(data["instance_id"]),
        problem_statement=str(data.get("problem_statement") or ""),
        fail_to_pass=tuple(str(value) for value in data["FAIL_TO_PASS"]),
        pass_to_pass=tuple(str(value) for value in data["PASS_TO_PASS"]),
        bug_patch=str(data["patch"]),
        image_name=str(data["image_name"]),
        command=profile.command,
        timeout=profile.timeout,
    )


def convert(row: RawRow, context: ConversionContext, *, language: str) -> TaskSpec | ImportRejection:
    """Lower one released row onto its own image, graded by the repository's released test command."""
    del context
    data = dict(row.data)
    defect = _find_rejection(data, language)
    if defect is not None:
        return source_defect(defect, str(data.get("instance_id") or ""))
    state = conversion_state(data, language)
    image = registry_reference(state.image_name)
    task = TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=_instruction(state)),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=f"{image}@{_image_digest(state.image_name)}",
            working_directory=WORKDIR,
            setup_commands=(_setup_command(state.instance_id),),
            network=NetworkPolicy.ALLOW,
            capabilities=("shell", "filesystem"),
            cpus=MACHINE_CPUS,
            memory_mb=MACHINE_MEMORY_MB,
            storage_mb=MACHINE_STORAGE_MB,
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=(
                "bash",
                f"/tests/{GRADE_SCRIPT}",
                language,
                state.command,
                str(state.timeout),
                "/tests",
                WORKDIR,
                BUG_COMMIT_FILE,
            ),
            cwd="/",
            placement=AgentMachine(),
            answer_path=None,
            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
            timeout=VERIFIER_TIMEOUT,
        ),
        resources=ResourceGroups(verifier=_verifier_resources(state)),
        tags=("agentic", "multi-turn", "swe", FAMILY, f"language:{language}"),
        labels={
            "language": language,
            "repository": str(data.get("repo") or ""),
            "instance": state.instance_id,
            "issue_text": "present" if state.problem_statement else "absent",
        },
    )
    return task


def _setup_command(instance_id: str) -> str:
    """Check the instance branch out at its bug commit, which restores the tests the tip removes."""
    return "\n".join(
        [
            "set -eu",
            f"cd {WORKDIR}",
            f"git config --global --add safe.directory {WORKDIR} || true",
            # The release's images were cloned before the instance branches were pushed, which is why
            # the source's own harness fetches the branch before it checks the instance out.
            f"if ! git checkout --force --quiet {instance_id} 2>/dev/null; then",
            f"  git fetch --quiet --no-tags origin {instance_id} || git fetch --quiet --no-tags origin",
            f"  git checkout --force --quiet {instance_id} 2>/dev/null || git checkout --force --quiet FETCH_HEAD",
            "fi",
            "git checkout --force --quiet HEAD~1",
            f"git rev-parse HEAD > {BUG_COMMIT_FILE}",
        ]
    )


def convert_java(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    return convert(row, context, language="java")


def convert_go(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    return convert(row, context, language="go")


def java_license_receipt() -> LicenseReceipt:
    """The SWE-smith project's MIT licence, which the card omits, at the release's upstream commit."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.SWE_BENCH, JAVA_DATASET, "train", None),
        dataset_id=JAVA_REPO,
        revision=JAVA_REVISION,
        resolved_at="2026-12-26T12:00:00+00:00",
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
        source_id=source_identifier(SourceOrigin.SWE_BENCH, GO_DATASET, "train", None),
        dataset_id=GO_REPO,
        revision=GO_REVISION,
        resolved_at="2026-12-26T12:00:00+00:00",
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
    count: int,
    language: str,
    receipt: LicenseReceipt,
    convert_row,
    images: int,
    without_issue: int,
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SWE_BENCH,
            upstream_dataset=dataset,
            upstream_name=f"SWE-smith {language} repository repairs",
            upstream_url=f"https://huggingface.co/datasets/{repo}/tree/{revision}",
            subset="train",
            family=FAMILY,
            task_format=TaskFormat.TASKCOMPENDIUM,
            build_path="Per-repository release images with the source's own instance branches and test ids",
            tags=("agentic", "multi-turn", "swe", FAMILY, f"language:{language}", "license:mit"),
            license_receipt=receipt,
            daytona_snapshot_count=images,
            daytona_count_basis=IMAGE_COUNT_BASIS,
            notes=(
                f"The release's {count:,} train rows at the {repo} pin over {images} repositories. Each "
                "row runs in the per-repository image the source validated it in, and the verifier runs "
                "the repository's own test command over the released fail-to-pass and pass-to-pass ids. "
                f"{without_issue:,} rows ship no issue text and name their failing tests instead. Rows "
                "whose repository the release does not list, or that carry no fail-to-pass id, are "
                "rejected as source defects."
            ),
        ),
        config=CurationRecipe(
            name=f"swesmith-{language}",
            version=VERSION,
            source=HfSource(repo, revision, ("data/train-*.parquet",), SourceFormat.PARQUET),
            convert=convert_row,
            intended_use=IntendedUse.TRAIN,
            controls=Controls(
                golden=golden_fix,
                memory_mb=MACHINE_MEMORY_MB,
                storage_mb=MACHINE_STORAGE_MB,
            ),
            web_hosts=("auth.docker.io", "registry-1.docker.io"),
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source(
            dataset=JAVA_DATASET,
            repo=JAVA_REPO,
            revision=JAVA_REVISION,
            count=JAVA_COUNT,
            language="java",
            receipt=java_license_receipt(),
            convert_row=convert_java,
            images=JAVA_IMAGES,
            without_issue=JAVA_WITHOUT_ISSUE,
        ),
        _source(
            dataset=GO_DATASET,
            repo=GO_REPO,
            revision=GO_REVISION,
            count=GO_COUNT,
            language="go",
            receipt=go_license_receipt(),
            convert_row=convert_go,
            images=GO_IMAGES,
            without_issue=GO_WITHOUT_ISSUE,
        ),
    ]
