# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MEnvData-SWE polyglot repository repairs, graded by each row's own evaluation script.

Every row of ``ernie-research/MEnvData-SWE`` names one repository, its ``base_commit``, the pull
request that fixed it, a hidden test patch, and a complete evaluation script that applies that test
patch, builds, runs the repository's tests and exits nonzero unless they pass. The dataset also
publishes one Docker image per row with the repository already cloned at ``/testbed``.

The declaration reconstructs every row from the pinned JSONL file rather than from any converted
copy, holds it to the contributor's candidate cohort, and drops rows whose upstream repository
carries a license the Atlas bans and rows that duplicate a task already declared from SWE-bench,
SWE-bench-Live, SWE-rebench or SWE-Gym.

Grading runs the row's own evaluation script in a fresh machine from the row's image after applying
the agent's collected workspace diff, so a patch that does not apply or a build that does not
compile scores zero instead of an infrastructure error; only a machine that never starts or a
grader that never runs stays an infrastructure failure. The row's hidden test patch is shipped
beside the evaluation script for provenance, and the gold patch is the task's oracle resource.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    ExitCodeReward,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    TaskResource,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, WorkspaceFiles
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.harbor_cohorts import REGISTRY_HOSTS
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPO = "ernie-research/MEnvData-SWE"
REVISION = "edfaa7bf15ada849c3bd63f55a5e3ab9e85359c2"
FILES = ("swe-images.jsonl",)
VERSION = "2026.12.30.2"
README_SHA256 = "3584c4d62169dc362d312105b650f1cc69a14ef1b822055ddc51c4d718e6ffa2"
"""The pinned dataset card, whose front matter declares ``license: apache-2.0``."""

HERE = Path(__file__).resolve().parent
COHORT_FILE = HERE / "menvdata_swe_cohort.json"
IMAGE_LOCK_FILE = HERE / "menvdata_swe_images.json"
EVAL_SCRIPT = HERE / "menvdata_swe_eval.sh"

WORKDIR = "/testbed"
BASE_REF = "refs/taskcompendium/base"
PREEXISTING_UNTRACKED = "/tmp/taskcompendium/preexisting-untracked.txt"
SUBMISSION_PATH = "/tmp/submission/model.patch"
TEST_PATCH = "test_patch.diff"
GOLD_PATCH = "solution/gold.patch"

CPUS = 1
MEMORY_MB = 2048
STORAGE_MB = 2048
"""The measured requirement: on a seeded two-row sample per language, the smallest grid point at
which the row's own evaluation script passes its gold patch and an empty submission fails is the
floor, 1 vCPU / 2 GiB / 2 GiB, in all ten languages. The evidence is
`s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1/profiling/sizing.json`."""

STARTUP_TIMEOUT = 1800.0
TURN_TIMEOUT = 1800.0
GRADER_TIMEOUT = 7200.0
"""A graded command may build and test a repository for two hours; the row's own script sets its
own test timeouts inside that bound."""

RESOURCE_BUDGET_BYTES = 8_000_000
"""Some rows carry multi-megabyte patches, so the default 1 MB budget would defer them."""

RUBRIC = """
The row is one repository repair: its problem statement describes a defect the row's own hidden
test patch detects, and the task is solvable from the statement and the repository at base_commit.

The problem statement stands alone: it names the observable symptom and the code area a solver must
change. A statement that is only a pull-request title, a changelog entry, a stack trace with no
context, or a request to look at an external link is a defect.

The shipped evaluation script is a real check of the same defect: it applies that row's hidden test
patch, builds the repository, and exits nonzero when the tests fail. A script whose commands exit
zero unconditionally, whose build cannot run in the row's image, or which tests an unrelated target
is a defect.

The row's declared submission path and working directory match the script's expectations, and the
script resets the test files it patches so an unrelated change cannot satisfy it.

Judge only what the row itself shows. Uncertain judgment, an unsupported conversion and a duplicate
row are not defects.
"""

LANGUAGE_SLUGS = MappingProxyType(
    {
        "C": "c",
        "C++": "cpp",
        "Go": "go",
        "Java": "java",
        "JavaScript": "javascript",
        "PHP": "php",
        "Python": "python",
        "Ruby": "ruby",
        "Rust": "rust",
        "TypeScript": "typescript",
    }
)

COHORT_DOCUMENT = json.loads(COHORT_FILE.read_text(encoding="utf-8"))
COHORT = frozenset(
    instance for instances in COHORT_DOCUMENT["candidate_instance_ids"].values() for instance in instances
)
"""The contributor's 2,992 candidate instance ids, the only rows this declaration holds itself to."""

BANNED_REPOS: Mapping[str, str] = MappingProxyType(
    {key.rsplit("@", 1)[0]: reason for key, reason in COHORT_DOCUMENT["banned_repositories"].items()}
)
"""Repositories excluded before conversion, each with its license and the reason it is banned.

The cohort records the receipt per repository commit; a repository banned at any audited commit is
banned for every row, because a licence that differs between commits is exactly the doubt the
licence gate bans.
"""

BANNED_INSTANCES = frozenset(COHORT_DOCUMENT["banned_instance_ids"])
"""Cohort rows those repositories own, so a ban is one edit in one file."""

OVERLAP_INSTANCES = frozenset(COHORT_DOCUMENT["overlap_instance_ids"])
"""Cohort rows that duplicate a task another declared SWE source already holds."""

UNAVAILABLE_INSTANCES = frozenset(COHORT_DOCUMENT["unavailable_instance_ids"])
"""Cohort rows whose declared image the registry does not publish, so the row has no environment."""

RETAINED = COHORT - BANNED_INSTANCES - OVERLAP_INSTANCES - UNAVAILABLE_INSTANCES
"""The rows that reach conversion."""

IMAGES: Mapping[str, str] = MappingProxyType(json.loads(IMAGE_LOCK_FILE.read_text(encoding="utf-8"))["images"])
"""Every row image's manifest digest, resolved once on Docker Hub and committed as a lock."""

if not BANNED_INSTANCES <= COHORT or not OVERLAP_INSTANCES <= COHORT or not UNAVAILABLE_INSTANCES <= COHORT:
    raise ValueError(f"{COHORT_FILE.name} excludes an id outside its own cohort")
if len(COHORT) != sum(len(ids) for ids in COHORT_DOCUMENT["candidate_instance_ids"].values()):
    raise ValueError(f"{COHORT_FILE.name} repeats an instance id")


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is empty")
    return value


def _base_commit(value: Any) -> str:
    commit = str(value)
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError(f"base_commit is not a 40-character commit: {commit!r}")
    return commit


def _image_locked(name: str) -> str:
    """The row's image pinned to the manifest digest the committed lock records."""
    reference = name if "/" in name else f"mcatwj/{name}"
    digest = IMAGES.get(reference)
    if digest is None:
        raise ValueError(f"{reference} has no digest in {IMAGE_LOCK_FILE.name}")
    return f"{reference}@{digest}"


def _setup_commands(base_commit: str) -> tuple[str, ...]:
    """Leave the image's tree at the row's base commit and record what it already leaves untracked."""
    return (
        f"cd {WORKDIR}",
        f"git config --global --add safe.directory {WORKDIR}",
        f"git -C {WORKDIR} reset --hard {base_commit}",
        f"mkdir -p {Path(PREEXISTING_UNTRACKED).parent}",
        f"git -C {WORKDIR} ls-files --others --exclude-standard > {PREEXISTING_UNTRACKED}",
        f"git -C {WORKDIR} update-ref {BASE_REF} HEAD",
    )


def _environment(image: str, base_commit: str) -> EnvironmentRequirements:
    """The row's own image, sized from the profiling grid, with the network denied throughout.

    The images ship the repository built at ``base_commit``, so setup needs no network, and a task
    that only passes with network access is a profiling finding rather than an assumption here.
    """
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=image,
        capabilities=("shell", "filesystem", "git_repository"),
        working_directory=WORKDIR,
        network=NetworkPolicy.DENY,
        offline_after_setup=False,
        setup_commands=_setup_commands(base_commit),
        cpus=CPUS,
        memory_mb=MEMORY_MB,
        storage_mb=STORAGE_MB,
    )


def _verifier_files(eval_script: str, test_patch: str) -> tuple[TaskResource, ...]:
    """The row's own evaluation script, its hidden test patch, and the wrapper that applies a patch."""
    return (
        inline_resource("evaluate.sh", EVAL_SCRIPT.read_bytes()),
        inline_resource("row_eval.sh", eval_script.encode()),
        inline_resource(TEST_PATCH, test_patch.encode()),
    )


def _oracle_files(patch: str) -> tuple[TaskResource, ...]:
    return (inline_resource(GOLD_PATCH, patch.encode()),)


COLLECT_PATCH = (
    "set -e\n"
    'mkdir -p "$(dirname "$1")"\n'
    "git add -u\n"
    f"if [ -s {PREEXISTING_UNTRACKED} ]; then\n"
    f"  new=$(git ls-files --others --exclude-standard | grep -vxF -f {PREEXISTING_UNTRACKED} || true)\n"
    "else\n"
    "  new=$(git ls-files --others --exclude-standard)\n"
    "fi\n"
    'if [ -n "$new" ]; then printf "%s\\n" "$new" | git add --pathspec-from-file=-; fi\n'
    'git diff --cached --binary "$2" > "$1"\n'
)
"""Collect tracked changes plus the files the agent created, never the image's own untracked output."""


def _grader(environment: EnvironmentRequirements) -> ScriptGrader:
    """Grade the collected workspace patch in a fresh machine from the row's own image."""
    return ScriptGrader(
        placement=GraderMachine(
            environment=environment,
            collect=(
                VerifierCommand(
                    argv=("sh", "-c", COLLECT_PATCH, "collect-patch", SUBMISSION_PATH, BASE_REF),
                    cwd=WORKDIR,
                ),
            ),
            artifacts=(VerifierArtifact(source=SUBMISSION_PATH, target=SUBMISSION_PATH, kind=ArtifactKind.FILE),),
        ),
        argv=("bash", "/tests/evaluate.sh", SUBMISSION_PATH),
        cwd=WORKDIR,
        answer_path=None,
        reward=ExitCodeReward(),
        timeout=GRADER_TIMEOUT,
    )


def golden_control(task: TaskSpec) -> WorkspaceFiles:
    """The row's own gold patch, submitted where an agent's collected workspace patch lands."""
    patch = next(resource for resource in task.resources.oracle if resource.path == GOLD_PATCH)
    return WorkspaceFiles({SUBMISSION_PATH: resource_bytes(patch)})


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    data: Mapping[str, Any] = row.data
    instance_id = str(data.get("instance_id") or "")
    repo = str(data.get("repo") or "")
    language = str(data.get("language") or "")
    if instance_id not in COHORT:
        return unsupported("outside_candidate_cohort", f"{instance_id} is not a contributor candidate id")
    if repo in BANNED_REPOS:
        return unsupported("license_banned_repo", f"{repo}: {BANNED_REPOS[repo]}")
    if instance_id in BANNED_INSTANCES:
        return unsupported("outside_retained_cohort", f"{instance_id} belongs to a banned repository")
    if instance_id in OVERLAP_INSTANCES:
        return unsupported("cross_source_duplicate", f"{instance_id} is already a task of another SWE source")
    if instance_id in UNAVAILABLE_INSTANCES:
        return source_defect("image_not_published", f"{instance_id}: the registry does not publish its image")
    if language not in LANGUAGE_SLUGS:
        return source_defect("unknown_language", f"{instance_id}: {language!r} is not one of the ten languages")
    try:
        base_commit = _base_commit(data["base_commit"])
        problem_statement = _string(data.get("problem_statement"), "problem_statement")
        test_patch = _string(data.get("test_patch"), "test_patch")
        eval_script = _string(data.get("eval_script"), "eval_script")
        gold_patch = _string(data.get("patch"), "patch")
        image = _image_locked(_string(data.get("image_name"), "image_name"))
    except (KeyError, ValueError) as error:
        return source_defect("malformed_menvdata_row", f"{instance_id}: {error}")

    environment = _environment(image, base_commit)
    return TaskSpec(
        # The pipeline owns the task identity; the row's own instance id rides in the labels.
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=problem_statement),)),
        environment_requirements=environment,
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        output_paths=(SUBMISSION_PATH,),
        grader=_grader(environment),
        resources=ResourceGroups(
            oracle=_oracle_files(gold_patch),
            verifier=_verifier_files(eval_script, test_patch),
        ),
        tags=("agentic", "multi-turn", "swe", "swe-repo", f"language:{LANGUAGE_SLUGS[language]}"),
        labels={
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": base_commit,
            "docker_image": image,
            "language": language,
            "pull_number": str(data.get("pull_number")),
            "startup_timeout": str(int(STARTUP_TIMEOUT)),
            "turn_timeout": str(int(TURN_TIMEOUT)),
            "eval_script_bytes": str(len(eval_script)),
        },
    )


def license_receipt() -> LicenseReceipt:
    """The pinned dataset card's Apache-2.0 data license."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-30T22:10:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


SOURCE_ID = source_identifier(SourceOrigin.MENV_DATA, REPO, None, None)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.MENV_DATA,
                upstream_dataset=REPO,
                upstream_name="MEnvData-SWE",
                subset=None,
                variant=None,
                upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                build_path="Pinned polyglot repository repairs graded by each row's own evaluation script",
                family="swe-repo",
                tags=("agentic", "license:apache-2.0", "multi-turn", "swe", "swe-repo"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                daytona_snapshot_count=len(RETAINED),
                daytona_count_basis=(
                    "one distinct Docker Hub image per retained row, and the committed image lock "
                    "records a separate digest for each row, so the environment count is the retained "
                    "row count; it exceeds the ten-snapshot budget, so the source can only be launched "
                    "quota-aware and in batches"
                ),
                notes=(
                    "Licence receipts: banned repositories keep their licence id, reason, file, SHA-256 "
                    "and quoted line beside this declaration; a retained repository keeps its licence id "
                    "and licence-file name, and the full receipt for every repository commit (URL, "
                    f"SHA-256, quoted line) is the audit artifact at "
                    f"https://huggingface.co/datasets/{REPO} and "
                    "s3://marin-us-east-02a/marin/atlas/menvdata-swe/2026.12.30.1/audit/licenses.json. "
                    f"The {len(RETAINED)} retained rows of {REPO} at the {REVISION} pin, each a "
                    "repository repair in its own Docker Hub image at base_commit, graded by the row's "
                    "own evaluation script: apply the collected workspace patch, run the row's script "
                    "(which applies its hidden test patch, builds and runs the repository's tests), and "
                    "score the exit code. Candidate ids come from the contributor's cohort; row content "
                    "is always reconstructed from the pinned file. Rows whose upstream repository is "
                    "copyleft, source-available, share-alike, non-commercial or unestablished are "
                    f"excluded ({len(BANNED_INSTANCES)} rows in {len(BANNED_REPOS)} repositories), as are "
                    f"rows duplicating an existing SWE-bench, SWE-bench-Live, SWE-rebench or SWE-Gym task "
                    f"({len(OVERLAP_INSTANCES)} rows)."
                ),
            ),
            config=CurationRecipe(
                name="menvdata-swe",
                source=HfSource(REPO, REVISION, FILES, SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(golden=golden_control, memory_mb=MEMORY_MB, storage_mb=STORAGE_MB),
                resource_budget_bytes=RESOURCE_BUDGET_BYTES,
                web_hosts=REGISTRY_HOSTS,
            ),
        )
    ]
