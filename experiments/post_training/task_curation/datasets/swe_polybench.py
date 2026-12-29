# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SWE-PolyBench JavaScript and TypeScript rows on the release's own per-instance images.

``AmazonScience/SWE-PolyBench`` publishes one row per issue a merged pull request resolved in a real
repository: the issue text, the gold patch, the test patch that adds the failing tests, the
fail-to-pass and pass-to-pass ids those tests report, the Dockerfile that pinned the repository at the
pr's parent commit with its dependencies installed, and the test command the release ran. The release
freezes each row's built image at ``ghcr.io/timesler/swe-polybench.eval.x86_64.<instance>:<tag>``, so a
row runs in the exact environment its ids were measured in.

The verifier restores the test files the test patch touches, applies that patch, runs the row's own
test command and compares the released ids against the runner's structured report. The gold patch is
the control's submission, and the release assigns each repository its own runner, so the id
conventions differ per repository: Mocha's ``fullTitle``, Jest's ``file->fullName`` or ``file->title``,
TAP's numbered lines and Bazel's target summary.

This declaration covers the JavaScript (1,017) and TypeScript (729) rows. The release froze one image
per instance but published only 424 of them, so 213 JavaScript and 211 TypeScript rows have an
environment the registry serves anonymously; the rest are rejected as source defects
(``image_not_published``) rather than rebuilt here, since rebuilding the release's per-language base
images would replace the environments the release measured its ids in.
"""

import hashlib
import json
import re
from ast import literal_eval
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.csv as pacsv
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.grader import grader_config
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
DATASET = "SWE-PolyBench"
REPO = "AmazonScience/SWE-PolyBench"
REVISION = "d56445f9940eae4e9d2974ec66820c2f1d7754e6"
CARD_SHA256 = "3a9ffcfc3328b5d0c433a64747354734c680aabc6e6348476f58e733368e83e2"
"""The pinned dataset card, whose ``license: mit`` declaration the receipt quotes."""
LICENSE = "mit"
RELEASE_IMAGE = "ghcr.io/timesler/swe-polybench.eval.x86_64.{instance}"
IMAGE_TAGS = ("v1.1", "v1.0", "latest")
"""The tags the release published, newest first; the first that resolves is pinned."""
VERSION = "2026.12.26.4"
GRADE_SCRIPT = "swe_polybench_grade.py"
WORKDIR = "/testbed"
BASE_COMMIT_FILE = "/tmp/swe-polybench-base-commit"
MACHINE_CPUS = 4
MACHINE_MEMORY_MB = 8192
MACHINE_STORAGE_MB = 10240
"""Daytona caps one sandbox at 10 GiB of disk, which is also the release's normalized shape."""
TEST_TIMEOUT = 2400.0
"""Twice the release's own 1,200 s cap: its repositories build before they test in a smaller sandbox."""
VERIFIER_TIMEOUT = 7200.0
FAMILY = "swe-repo"
LANGUAGE_TAG = {"JavaScript": "javascript", "TypeScript": "typescript"}
TASK_TAGS = ("eval", "agentic", "multi-turn", "swe", FAMILY, "benchmark")
"""The task-kind tags every row carries; the source adds its language and licence."""
PARSER_BY_REPOSITORY = {
    "sveltejs/svelte": "mocha",
    "prettier/prettier": "jest",
    "serverless/serverless": "mocha",
    "microsoft/vscode": "mocha",
    "angular/angular": "bazel",
    "mui/material-ui": "mocha",
    "tailwindlabs/tailwindcss": "jest",
    "coder/code-server": "jest",
}
"""Each repository's own test runner, which fixes how its released ids spell a test name."""
UNREPORTED_REPOSITORIES = frozenset({"mrdoob/three.js"})
"""Repositories whose released test command reports only failures, so no passing id can be observed.

``mrdoob/three.js`` runs QUnit through ``failonlyreporter``, which prints the plan and the failures but
no ``ok`` line per passing test, so the release's fail-to-pass ids can never be seen as passing."""
PREAMBLE = """\
You are resolving a reported issue in the repository checked out at {workdir}.

Do not search for, open, fetch, view, or copy this task's reference solution or the upstream fix. That
includes the upstream repository, its mirrors and forks, issues, pull requests, commits, branches,
tags, reflogs, release notes, changelogs, CI logs, and pages that summarize the fix. Work from the
checked-out tree and its history.

The verifier restores the repository's own test files to their started state and applies this task's
hidden test patch before it runs the row's test command, so changes to tests or test fixtures do not
count. Fix the source."""
ID_PREVIEW = 40
"""Fail-to-pass ids shown in the instruction; the suite itself lists the rest."""
PATCH_BUDGET_BYTES = 600_000
"""A verifier's resources hold both patches and must stay inside the 1 MB resource budget."""
CSV_BLOCK_BYTES = 1 << 25
"""The release's quoted patches and Dockerfiles are larger than pyarrow's 1 MiB default block."""
WORKDIR_RE = re.compile(r"(?m)^\s*WORKDIR\s+(\S+)")


@dataclass(frozen=True)
class PublishedImage:
    """One instance's released image: the tag it was published under and its manifest digest."""

    tag: str
    digest: str


def _published_images() -> dict[str, PublishedImage]:
    """Read the pinned fixture that [swe_polybench_images](swe_polybench_images.py) resolves in-region."""
    payload = json.loads((HERE / "swe_polybench_images.json").read_text(encoding="utf-8"))
    return {instance: PublishedImage(tag=entry["tag"], digest=entry["digest"]) for instance, entry in payload.items()}


PUBLISHED_IMAGES = _published_images()
"""Instances the release published an image for, keyed by instance id. Unpublished instances are absent."""


@dataclass(frozen=True)
class ConversionState:
    """The row fields the task, its instruction and its verifier share."""

    instance_id: str
    repository: str
    language: str
    problem_statement: str
    base_commit: str
    test_patch: str
    test_command: str
    gold_patch: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    workdir: str
    parser: str


def _ids(value: object, field: str) -> tuple[tuple[str, ...], str | None]:
    """The released ids, which the card describes as a list but stores as a Python literal."""
    parsed = value if isinstance(value, (list, tuple)) else ast_literal(value)
    if not isinstance(parsed, (list, tuple)):
        return (), f"malformed_{field.lower()}"
    ids = tuple(str(item) for item in parsed)
    if any(not item.strip() for item in ids):
        return (), f"malformed_{field.lower()}"
    return ids, None


def ast_literal(value: object) -> object:
    """Read the release's ``['a', 'b']`` id lists, which use Python literal quoting."""
    try:
        return literal_eval(str(value))
    except (ValueError, SyntaxError):
        return None


def _find_rejection(data: dict) -> str | None:
    """The defect that makes a row unrunnable or ungradeable, or ``None`` when the row is well formed."""
    if not str(data.get("instance_id") or ""):
        return "missing_instance_id"
    if not str(data.get("problem_statement") or "").strip():
        return "missing_problem_statement"
    if not str(data.get("patch") or "").strip():
        return "missing_gold_patch"
    if not str(data.get("test_patch") or "").strip():
        return "missing_test_patch"
    if not str(data.get("test_command") or "").strip():
        return "missing_test_command"
    if len(str(data.get("test_patch") or "")) + len(str(data.get("patch") or "")) > PATCH_BUDGET_BYTES:
        return "patch_pair_over_resource_budget"
    if not str(data.get("base_commit") or "").strip():
        return "missing_base_commit"
    repository = str(data.get("repo") or "")
    if repository in UNREPORTED_REPOSITORIES:
        return "suite_report_hides_passes"
    if repository not in PARSER_BY_REPOSITORY:
        return "unlisted_repository"
    fail_to_pass, defect = _ids(data.get("F2P"), "F2P")
    if defect is not None:
        return defect
    if not fail_to_pass:
        return "no_fail_to_pass"
    if _ids(data.get("P2P"), "P2P")[1] is not None:
        return "malformed_p2p"
    return None


def _instruction(state: ConversionState) -> str:
    lines = [PREAMBLE.format(workdir=state.workdir), ""]
    lines += ["The issue:", "", state.problem_statement.strip(), ""]
    shown = state.fail_to_pass[:ID_PREVIEW]
    lines += ["These tests fail on the current tree and must pass when you are done:"]
    lines += [f"- {value.replace(chr(10), ' ')}" for value in shown]
    if len(state.fail_to_pass) > len(shown):
        lines += [f"- ... and {len(state.fail_to_pass) - len(shown)} more in the suite"]
    lines += ["", f"{len(state.pass_to_pass)} further tests must keep passing."]
    lines += [
        "",
        f"Run the suite from `{state.workdir}` with the repository's own build; the verifier runs",
        "`" + state.test_command + "` and grades exactly these test ids.",
    ]
    return "\n".join(lines)


def _golden_command(gold_patch: str, workdir: str) -> str:
    """Apply the released gold patch, which is the fix the source measured its ids against."""
    delimiter = "POLYBENCH_FIX_" + hashlib.sha256(gold_patch.encode()).hexdigest()[:16]
    return "\n".join(
        [
            "set -u",
            f"cd {workdir}",
            f"cat > /tmp/polybench-fix.patch <<'{delimiter}'",
            gold_patch.rstrip("\n"),
            delimiter,
            "(\n"
            "  git apply --verbose /tmp/polybench-fix.patch ||\n"
            "  git apply --verbose --ignore-space-change --ignore-whitespace /tmp/polybench-fix.patch ||\n"
            "  patch -p1 --batch --fuzz=5 -i /tmp/polybench-fix.patch\n"
            ") > /tmp/polybench-fix.log 2>&1 || { cat /tmp/polybench-fix.log >&2; exit 1; }",
        ]
    )


def golden_fix(task: TaskSpec) -> OracleCommand | None:
    """The fix the source measured its fail-to-pass ids against: the pull request's own patch."""
    config = grader_config(task)
    patch = config.get("gold_patch")
    workdir = config.get("workdir")
    if not isinstance(patch, str) or not patch.strip() or not isinstance(workdir, str):
        return None
    return OracleCommand(command=_golden_command(patch, workdir))


def _verifier_resources(state: ConversionState) -> tuple:
    return (
        inline_resource(GRADE_SCRIPT, (HERE / GRADE_SCRIPT).read_bytes()),
        inline_resource(
            "config.json",
            json.dumps(
                {
                    "workdir": state.workdir,
                    "base_commit": state.base_commit,
                    "base_commit_file": BASE_COMMIT_FILE,
                    "test_patch": state.test_patch,
                    "test_command": state.test_command,
                    "timeout_seconds": TEST_TIMEOUT,
                    "parser": state.parser,
                    "fail_to_pass": list(state.fail_to_pass),
                    "pass_to_pass": list(state.pass_to_pass),
                    "gold_patch": state.gold_patch,
                },
                allow_nan=False,
                sort_keys=True,
            ).encode(),
        ),
    )


def conversion_state(data: dict) -> ConversionState:
    """Read the fields every later stage of the conversion needs from one released row."""
    language = LANGUAGE_TAG[str(data["language"])]
    dockerfile = str(data.get("Dockerfile") or "")
    match = WORKDIR_RE.search(dockerfile)
    return ConversionState(
        instance_id=str(data["instance_id"]),
        repository=str(data["repo"]),
        language=language,
        problem_statement=str(data.get("problem_statement") or ""),
        base_commit=str(data["base_commit"]),
        test_patch=str(data["test_patch"]),
        test_command=str(data["test_command"]),
        gold_patch=str(data["patch"]),
        fail_to_pass=_ids(data["F2P"], "F2P")[0],
        pass_to_pass=_ids(data["P2P"], "P2P")[0],
        workdir=match.group(1) if match else WORKDIR,
        parser=PARSER_BY_REPOSITORY[str(data["repo"])],
    )


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one released row onto its own published image, graded by the release's own test command."""
    del context
    data = dict(row.data)
    defect = _find_rejection(data)
    if defect is not None:
        return source_defect(defect, str(data.get("instance_id") or ""))
    image = PUBLISHED_IMAGES.get(str(data["instance_id"]))
    if image is None:
        return source_defect("image_not_published", str(data["instance_id"]))
    state = conversion_state(data)
    task = TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=_instruction(state)),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=f"{RELEASE_IMAGE.format(instance=state.instance_id.lower())}@{image.digest}",
            working_directory=state.workdir,
            setup_commands=(_setup_command(state.workdir, state.base_commit),),
            network=NetworkPolicy.ALLOW,
            capabilities=("shell", "filesystem"),
            cpus=MACHINE_CPUS,
            memory_mb=MACHINE_MEMORY_MB,
            storage_mb=MACHINE_STORAGE_MB,
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("python3", f"/tests/{GRADE_SCRIPT}", "/tests", state.workdir),
            cwd="/",
            placement=AgentMachine(),
            answer_path=None,
            reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
            timeout=VERIFIER_TIMEOUT,
        ),
        resources=ResourceGroups(verifier=_verifier_resources(state)),
        tags=(*TASK_TAGS, f"language:{state.language}"),
        labels={
            "language": state.language,
            "repository": state.repository,
            "instance": state.instance_id,
            "task_category": str(data.get("task_category") or ""),
            "parser": state.parser,
        },
    )
    return task


def _setup_command(workdir: str, base_commit: str) -> str:
    """Check the tree out at the released commit and record it for the verifier.

    The release's images carry their own checkout, so this is normally a no-op; images whose checkout
    sits elsewhere are moved back to the commit the row's test patch and gold patch were measured
    against. Older images ship the repository without its Git directory, so setup records that and the
    verifier applies the hidden tests without restoring the tree.
    """
    return "\n".join(
        [
            "set -u",
            f"cd {workdir}",
            f"git config --global --add safe.directory {workdir} 2>/dev/null || true",
            f"if git cat-file -e {base_commit}^{{commit}} 2>/dev/null; then "
            f"git checkout --force --quiet {base_commit} 2>/dev/null || true; fi",
            f"git rev-parse HEAD > {BASE_COMMIT_FILE} 2>/dev/null || echo missing > {BASE_COMMIT_FILE}",
        ]
    )


def license_receipt(language: str) -> LicenseReceipt:
    """The card's MIT declaration at the pinned revision."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.AMAZON_SCIENCE, DATASET, language, None),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-26T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=CARD_SHA256,
                license_ids=[LICENSE],
                quoted_lines=["license: mit"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def read_release(file: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield the release's rows; its quoted patches and Dockerfiles exceed the standard library's CSV field limit."""
    with file.open("rb") as stream:
        table = pacsv.read_csv(
            stream,
            read_options=pacsv.ReadOptions(block_size=CSV_BLOCK_BYTES),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
        )
    yield from table.to_pylist()


def _select_language(language: str):
    def select(row: dict, _context: ConversionContext) -> bool:
        return str(row.get("language") or "") == language

    return select


def _source(
    language: str, rows: int, repositories: int, published: int, without_pass_to_pass: int
) -> RlDataSource[CurationRecipe]:
    name = LANGUAGE_TAG[language]
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.AMAZON_SCIENCE,
            upstream_dataset=DATASET,
            upstream_name="SWE-PolyBench repository tasks",
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            subset=name,
            family=FAMILY,
            task_format=TaskFormat.TASKCOMPENDIUM,
            build_path="Per-instance release images on GHCR with the release's own test commands",
            daytona_snapshot_count=published,
            daytona_count_basis="instances whose released image the registry serves anonymously, resolved by digest",
            tags=(*TASK_TAGS, f"language:{name}", "license:mit"),
            license_receipt=license_receipt(name),
            notes=(
                f"The release's {rows:,} {language} rows at the {REPO} pin, over {repositories} repositories. "
                f"{published:,} of them have an image the release published at "
                "ghcr.io/timesler/swe-polybench.eval.x86_64; each of those rows runs in its own image, and "
                "its verifier applies the released test patch and runs the row's own test command over "
                f"the released fail-to-pass and pass-to-pass ids. {without_pass_to_pass:,} rows ship no "
                "pass-to-pass ids. The release published no image for the remaining "
                f"{rows - published:,} rows, which have no environment to run in and are rejected as "
                "source defects."
            ),
        ),
        config=CurationRecipe(
            name=f"swe-polybench-{name}",
            version=VERSION,
            source=HfSource(
                REPO,
                REVISION,
                ("test.csv",),
                SourceFormat.CSV,
                select=_select_language(language),
                read=read_release,
            ),
            convert=convert,
            intended_use=IntendedUse.EVAL,
            controls=Controls(
                golden=golden_fix,
                memory_mb=MACHINE_MEMORY_MB,
                storage_mb=MACHINE_STORAGE_MB,
            ),
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source("JavaScript", rows=1017, repositories=4, published=213, without_pass_to_pass=71),
        _source("TypeScript", rows=729, repositories=5, published=211, without_pass_to_pass=5),
    ]
