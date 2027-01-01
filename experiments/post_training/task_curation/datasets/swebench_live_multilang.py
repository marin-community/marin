# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SWE-bench-Live MultiLang repository repairs, graded by each repository's own tests.

Every row of ``SWE-bench-Live/MultiLang`` names one Docker image built at its ``base_commit``, a
hidden test patch, the repository's rebuild and test commands, a Python parser for that repository's
test log, and the ``FAIL_TO_PASS``/``PASS_TO_PASS`` ids that decide resolution. This module declares
one source per language split and shares a single converter between them, except ``cpp``:
``swebench_live_cpp`` already declares that split from the cohort it reviewed, so a split's id is
declared once.

A row is kept when its repository's licence at the pinned ``base_commit`` is permissive and its
reference patch changes a source file of the split's own language. The language test rejects the
cross-language rows these splits carry: a ``c`` row whose fix only touches headers is not a C repair.
A row that fails that test is rejected with its reason rather than dropped silently.

Grading follows SWE-bench-Live's own evaluator: apply the hidden test patch, apply the submitted
patch, rebuild, run the row's test command, print the log, and resolve every declared id from the
row's own parser. The submitted patch is the agent's workspace diff, collected from the agent's
machine and applied in a fresh grading machine, so a build tree the agent left behind cannot stand
in for its changes. The grader scores with an exit code, which makes a patch that does not apply and
a build that does not compile score zero rather than an infrastructure error; only a machine that
never starts or a grader that never runs is an infrastructure failure.

Each row's dependencies are installed and each repository is built once during setup, before the
network is cut: the images ship a prebuilt tree, so the graded rebuild is incremental, and the apt,
pip, npm and submodule steps of a row's rebuild command keep the network they need without letting
the graded command reach it.
"""

import functools
import json
import re
import shlex
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import TaskResource
from shellbox.machine import Backend, CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.importers.harbor.images import resolve_image_digest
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

REPO = "SWE-bench-Live/MultiLang"
REVISION = "dd79647e74fd1db6297b636edbed3a528bf0ef05"
VERSION = "2027.01.01.2"
README_SHA256 = "d26b8f48f43064fd1058033ffacec1e803e3d5e1dec8ad6c74268f13a975f9e8"
"""The pinned dataset card, whose front matter declares ``license: mit``."""

HERE = Path(__file__).resolve().parent
COHORT_FILE = HERE / "swebench_live_multilang_cohorts.json"
IMAGE_DIGESTS_FILE = HERE / "swebench_live_multilang_images.json"
GRADE_SCRIPT = HERE / "swebench_live_multilang_grade.py"
EVAL_SCRIPT = HERE / "swebench_live_multilang_eval.sh"

WORKDIR = "/testbed"
BASE_REF = "refs/taskcompendium/base"
PREEXISTING_UNTRACKED = "/tmp/taskcompendium/preexisting-untracked.txt"
"""The paths the image and its warm build leave untracked, so a submission is not their diff."""
SUBMISSION_PATH = "/tmp/submission/model.patch"
"""Where a supplied submission (the golden control's gold patch) lands."""
COLLECTED_PATH = "/tmp/submission/collected.patch"
"""Where the collector writes the agent's workspace diff, so it never overwrites a supplied one."""
TEST_PATCH = "test_patch.diff"
GOLD_PATCH = "solution/gold.patch"
CONTROL_MEMORY_MB = 8192
CONTROL_STORAGE_MB = 10240
"""The largest sandbox one Daytona account allows is 4 CPUs, 8 GiB of memory and 10 GiB of disk."""

COHORT_CPUS = 4
BUILD_JOBS = 2
"""Concurrent compile jobs a row's rebuild may run: the largest sandbox holds 8 GiB, and a C++ test
translation unit of these projects reaches gigabytes, so the row's own 4-8 job request is capped."""
RESOURCE_BUDGET_BYTES = 8_000_000
"""The tail patch reaches 6.2 MB (``duckdb__duckdb-24150`` ships a binary diff), so the default 1 MB
budget would defer four rows before their golden control ran."""

GRADER_TIMEOUT = 9000.0
"""One graded command may build and test a repository for up to 150 minutes, the source's own limit."""


@dataclass(frozen=True)
class SandboxShape:
    """The machine one split's tasks run on.

    ``required_backend`` names the backend the stage may place the task on, and ``storage_mb`` may be
    left unset where the backend sizes its own disk.
    """

    cpus: int
    memory_mb: int
    storage_mb: int | None
    required_backend: Backend | None


DOCUMENT = json.loads(COHORT_FILE.read_text(encoding="utf-8"))

if DOCUMENT["revision"] != REVISION:
    raise ValueError(f"{COHORT_FILE.name} screens repositories at a revision this module does not pin")

IMAGE_DIGESTS: Mapping[str, str] = MappingProxyType(json.loads(IMAGE_DIGESTS_FILE.read_text(encoding="utf-8")))
"""Each retained row image's manifest digest, measured once in region against the registry."""

if not all(re.fullmatch(r"sha256:[0-9a-f]{64}", digest) for digest in IMAGE_DIGESTS.values()):
    raise ValueError(f"{IMAGE_DIGESTS_FILE.name} holds a digest that is not a manifest digest")


@dataclass(frozen=True)
class Language:
    """One split of the dataset, with the licence verdicts and counts its declaration records.

    ``suffixes`` are the source-file suffixes that decide the language test. ``banned_repositories``
    maps each excluded repository to the licence that excludes it, so a ban is one edit in one file.
    The counts are the audit's measurement at the pinned revision; a pin change that moves them
    should be re-audited rather than absorbed silently.
    """

    split: str
    suffixes: tuple[str, ...]
    tag: str
    contributor_candidates: int
    raw_rows: int
    language_rows: int
    retained_rows: int
    bans: tuple[tuple[str, str], ...]
    environment: "SandboxShape" = None  # type: ignore[assignment]
    offline_unrunnable: tuple[tuple[str, str], ...] = ()

    @property
    def banned_repositories(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self.bans))

    @property
    def offline_unrunnable_rows(self) -> Mapping[str, str]:
        """Rows whose reference solution or tests need the network while they are graded.

        Grading runs with the network cut, which is not negotiable, so such a row cannot be graded by
        anyone here. They are named individually, with the measurement that showed it, rather than
        dropped by a rule that would also hide a row that merely needed a warm cache.
        """
        return MappingProxyType(dict(self.offline_unrunnable))

    @property
    def name(self) -> str:
        return f"swebench-live-multilang-{self.split}"

    @property
    def identifier(self) -> str:
        return source_identifier(SourceOrigin.SWE_BENCH_LIVE, REPO, self.split, None)

    @property
    def banned_rows(self) -> int:
        return self.language_rows - self.retained_rows


def _language(document: Mapping[str, Any]) -> Language:
    banned = document["banned_repositories"]
    language = Language(
        split=str(document["split"]),
        suffixes=tuple(document["suffixes"]),
        tag=str(document["tag"]),
        contributor_candidates=int(document["contributor_candidates"]),
        raw_rows=int(document["raw_rows"]),
        language_rows=int(document["language_rows"]),
        retained_rows=int(document["retained_rows"]),
        bans=tuple(sorted(dict(banned).items())),
        environment=SandboxShape(
            cpus=int(document["environment"]["cpus"]),
            memory_mb=int(document["environment"]["memory_mb"]),
            storage_mb=(
                None if document["environment"]["storage_mb"] is None else int(document["environment"]["storage_mb"])
            ),
            required_backend=(
                None
                if document["environment"]["required_backend"] is None
                else Backend(str(document["environment"]["required_backend"]))
            ),
        ),
        offline_unrunnable=tuple(sorted(dict(document.get("offline_unrunnable") or {}).items())),
    )
    if language.language_rows > language.raw_rows or language.retained_rows > language.language_rows:
        raise ValueError(f"{language.split}: declared counts are not ordered raw >= language >= retained")
    if language.banned_rows > 0 and not banned:
        raise ValueError(f"{language.split}: records {language.banned_rows} banned rows but names no banned repository")
    return language


LANGUAGES = tuple(_language(document) for document in DOCUMENT["languages"])
LANGUAGES_BY_SPLIT = MappingProxyType({language.split: language for language in LANGUAGES})

if len(LANGUAGES_BY_SPLIT) != len(LANGUAGES):
    raise ValueError(f"{COHORT_FILE.name} declares a split twice")


def _string_list(value: Any, field: str) -> tuple[str, ...]:
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        raise ValueError(f"{field} is not a list of strings")
    return tuple(decoded)


def _command(value: Any, field: str) -> str:
    """One shell line for a row's command list, which the row runs as one command upstream."""
    return " ; ".join(part.strip() for part in _string_list(value, field) if part.strip())


def _bounded_parallelism(command: str) -> str:
    """Bound a rebuild command's job count, whether it names one or leaves it to the machine.

    Every other argument is left untouched. An unnumbered ``--parallel`` builds at the machine's CPU
    count, and that many concurrent translation units of these projects do not fit the sandbox.
    """
    command = re.sub(
        r"--parallel(\s+)(\d+)",
        lambda match: f"--parallel {min(int(match.group(2)), BUILD_JOBS)}",
        command,
    )
    return re.sub(r"--parallel(?!\s*\d)(\s|$)", lambda match: f"--parallel {BUILD_JOBS}{match.group(1)}", command)


def _patch_paths(patch: str) -> tuple[str, ...]:
    """The destination paths a unified diff writes, in order of appearance."""
    return tuple(match.group(2) for match in re.finditer(r"^diff --git a/(.+) b/(.+)$", patch, re.MULTILINE))


def _in_language(patch: str, suffixes: tuple[str, ...]) -> bool:
    """Whether the reference patch changes a source file of the split's own language."""
    return any(path.endswith(suffixes) for path in _patch_paths(patch))


def _pinned_environment(image: str, setup_commands: tuple[str, ...], shape: SandboxShape) -> EnvironmentRequirements:
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=image,
        capabilities=("shell", "filesystem", "git_repository"),
        working_directory=WORKDIR,
        # Network for setup only: the rebuild replays the repository's own install steps, and the
        # graded command runs with egress cut. A denied network here leaves those steps nothing to
        # install, the build produces no test output, and every row's parser reads an empty log.
        network=NetworkPolicy.ALLOW,
        offline_after_setup=True,
        setup_commands=setup_commands,
        cpus=shape.cpus,
        memory_mb=shape.memory_mb,
        storage_mb=shape.storage_mb,
        required_backend=shape.required_backend,
    )


def _setup_commands(rebuild: str) -> tuple[str, ...]:
    """Prepare the image once and leave the tracked tree at its base commit.

    Every command here runs with the network denied, because that is the only shape the environment
    builder admits and because grading never allows egress. The images ship a prebuilt tree, so the
    replay is incremental where the row needs nothing from the network, and a row that does need it
    fails here rather than producing a task nobody can grade.
    """
    commands = [
        f"cd {WORKDIR}",
        f"git config --global --add safe.directory {WORKDIR}",
        # The graded step needs an interpreter; a failure here is reported by the grader, not ignored.
        "command -v python3 >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq python3) "
        ">/tmp/python-install.log 2>&1 || true",
    ]
    if rebuild:
        # A warm build that cannot finish leaves the graded rebuild to decide, never a half-prepared
        # tree; the images ship a prebuilt tree, so a failing replay is the exception. It stays
        # tolerated because the network is denied here, and a row that needs it must still be graded
        # so its failure is recorded against the row rather than against setup.
        commands.append(f"bash -c {shlex.quote(rebuild)} || true")
    commands.append(f"mkdir -p {Path(PREEXISTING_UNTRACKED).parent}")
    # Not every image ships a repository at the work directory, and setup treats a failed command as
    # fatal, so the bookkeeping that needs one is one guarded line: without it a missing repository
    # would hide whatever the row's own commands report.
    commands.append(
        f"if git -C {WORKDIR} rev-parse --git-dir >/dev/null 2>&1; then "
        f"git -C {WORKDIR} reset --hard HEAD && "
        f"git -C {WORKDIR} ls-files --others --exclude-standard > {PREEXISTING_UNTRACKED} && "
        f"git -C {WORKDIR} update-ref {BASE_REF} HEAD; "
        f"else : > {PREEXISTING_UNTRACKED}; fi"
    )
    return tuple(commands)


def _eval_script(rebuild: str, test: str, print_log: str) -> str:
    template = EVAL_SCRIPT.read_text(encoding="utf-8")
    for marker, value in (
        ("@@REBUILD@@", rebuild),
        ("@@TEST@@", test),
        ("@@PRINT@@", print_log),
        ("@@BUILD_JOBS@@", str(BUILD_JOBS)),
    ):
        template = template.replace(marker, value)
    return template


def _verifier_files(
    row: Mapping[str, Any],
    *,
    fail_to_pass: tuple[str, ...],
    pass_to_pass: tuple[str, ...],
    rebuild: str,
    test: str,
    print_log: str,
) -> tuple[TaskResource, ...]:
    return (
        inline_resource("evaluate.sh", _eval_script(rebuild, test, print_log).encode()),
        inline_resource("grade.py", GRADE_SCRIPT.read_bytes()),
        inline_resource("log_parser.py", str(row["log_parser"]).encode()),
        inline_resource(TEST_PATCH, str(row["test_patch"]).encode()),
        inline_resource(
            "config.json",
            json.dumps(
                {"FAIL_TO_PASS": list(fail_to_pass), "PASS_TO_PASS": list(pass_to_pass)}, sort_keys=True
            ).encode(),
        ),
    )


def _oracle_files(patch: str) -> tuple[TaskResource, ...]:
    return (inline_resource(GOLD_PATCH, patch.encode()),)


TRANSIENT_REGISTRY_ERRORS = (
    "toomanyrequests",
    "too many requests",
    "429",
    "500",
    "502",
    "503",
    "504",
    "timeout",
    "timed out",
    "connection reset",
    "connection refused",
    "no such host",
    "tls handshake",
    "i/o timeout",
    "temporary failure",
)
"""Registry answers that say nothing about the image: a busy or interrupted registry."""

DIGEST_ATTEMPTS = 5
DIGEST_BACKOFF = 15.0


def _transient(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in TRANSIENT_REGISTRY_ERRORS)


@functools.cache
def _image_digest(reference: str) -> str:
    """The digest a tag names, from the pinned table and otherwise from the registry.

    Docker Hub's anonymous allowance covers a few hundred manifest reads per window, which is less
    than this dataset names, so the digests measured for the retained rows are recorded beside the
    declaration and conversion asks a registry only about a row the table does not cover. A registry
    that is rate limiting is retried with backoff, because treating it as a dead image would drop
    hundreds of sound rows; only an answer about the image itself reaches the converter as a verdict.
    """
    recorded = IMAGE_DIGESTS.get(reference)
    if recorded is not None:
        return recorded
    for attempt in range(1, DIGEST_ATTEMPTS + 1):
        try:
            return resolve_image_digest(reference)
        except RuntimeError as error:
            if attempt == DIGEST_ATTEMPTS or not _transient(str(error)):
                raise
            time.sleep(DIGEST_BACKOFF * attempt)
    raise AssertionError("unreachable")


def _pinned_image(reference: str) -> str:
    """Pin the row's image to the manifest digest the registry serves now."""
    if "@sha256:" in reference:
        return reference
    return f"{reference}@{_image_digest(reference)}"


class _RowDefect(Exception):
    """A row that cannot become a task, with the defect the receipt records."""


@dataclass(frozen=True)
class RowFields:
    """The fields one task is built from, after validation."""

    image: str
    base_commit: str
    problem_statement: str
    test_patch: str
    gold_patch: str
    parser: str
    rebuild: str
    test: str
    print_log: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]


def _row_fields(data: Mapping[str, Any]) -> RowFields:
    """The validated row fields; a row the grader could not run raises :class:`_RowDefect`."""
    try:
        base_commit = str(data["base_commit"])
        if len(base_commit) != 40 or any(character not in "0123456789abcdef" for character in base_commit):
            raise ValueError(f"base_commit is not a 40-character commit: {base_commit!r}")
        fields = RowFields(
            image=str(data["docker_image"]),
            base_commit=base_commit,
            problem_statement=str(data["problem_statement"]),
            test_patch=str(data["test_patch"]),
            gold_patch=str(data["patch"]),
            parser=str(data["log_parser"]),
            rebuild=_bounded_parallelism(_command(data.get("rebuild_cmds") or [], "rebuild_cmds")),
            test=_command(data["test_cmds"], "test_cmds"),
            print_log=_command(data["print_cmds"], "print_cmds"),
            fail_to_pass=_string_list(data["FAIL_TO_PASS"], "FAIL_TO_PASS"),
            pass_to_pass=_string_list(data["PASS_TO_PASS"], "PASS_TO_PASS"),
        )
    except (KeyError, ValueError) as error:
        raise _RowDefect(str(error)) from error
    if not fields.test_patch.strip():
        raise _RowDefect("the row carries an empty test patch")
    if not fields.fail_to_pass:
        raise _RowDefect("the row declares no FAIL_TO_PASS id")
    if "def parser(" not in fields.parser:
        raise _RowDefect("the row's log parser does not define parser(log)")
    if not fields.image:
        raise _RowDefect("the row names no docker image")
    return fields


def golden_control(task: TaskSpec) -> WorkspaceFiles:
    """The row's own gold patch, supplied where a graded submission is expected.

    The grader's collector writes the agent's diff to ``COLLECTED_PATH``, so a supplied patch here is
    never overwritten by an empty workspace diff.
    """
    patch = next(resource for resource in task.resources.oracle if resource.path == GOLD_PATCH)
    return WorkspaceFiles({SUBMISSION_PATH: resource_bytes(patch)})


def convert(row: RawRow, _context: ConversionContext, *, language: Language) -> TaskSpec | ImportRejection:
    data: Mapping[str, Any] = row.data
    instance_id = str(data.get("instance_id") or "")
    repo = str(data.get("repo") or "")
    if repo in language.banned_repositories:
        return unsupported("license_banned_repo", f"{repo}: {language.banned_repositories[repo]}")
    try:
        fields = _row_fields(data)
    except _RowDefect as defect:
        return source_defect("malformed_swebench_live_row", f"{instance_id}: {defect}")
    if instance_id in language.offline_unrunnable_rows:
        return source_defect(
            "requires_internet",
            f"{instance_id}: {language.offline_unrunnable_rows[instance_id]}",
        )
    if not _in_language(fields.gold_patch, language.suffixes):
        touched = ", ".join(sorted({Path(path).suffix or path for path in _patch_paths(fields.gold_patch)}))
        return unsupported(
            "outside_language",
            f"{instance_id}: the reference patch changes no {language.split} source file"
            f" (touches {touched or 'nothing'})",
        )

    try:
        image = _pinned_image(fields.image)
    except RuntimeError as error:
        if _transient(str(error)):
            # A busy registry says nothing about this row; failing the stage retries it later instead
            # of writing a split that quietly lost every row behind the allowance.
            raise
        return source_defect("unresolvable_image", f"{instance_id}: {error}")
    environment = _pinned_environment(image, _setup_commands(fields.rebuild), language.environment)
    return TaskSpec(
        # The row's own instance id keeps the task's identity stable across re-conversions; the
        # pipeline's row id is the position in the pinned file.
        id=instance_id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=fields.problem_statement),)),
        environment_requirements=environment,
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        output_paths=(SUBMISSION_PATH,),
        grader=_grader(environment),
        resources=ResourceGroups(
            oracle=_oracle_files(fields.gold_patch),
            verifier=_verifier_files(
                data,
                fail_to_pass=fields.fail_to_pass,
                pass_to_pass=fields.pass_to_pass,
                rebuild=fields.rebuild,
                test=fields.test,
                print_log=fields.print_log,
            ),
        ),
        tags=("agentic", "multi-turn", "swe", "swe-repo", language.tag),
        labels={
            "instance_id": instance_id,
            "repo": repo,
            "base_commit": fields.base_commit,
            "docker_image": image,
            "fail_to_pass": str(len(fields.fail_to_pass)),
            "pass_to_pass": str(len(fields.pass_to_pass)),
        },
    )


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
    """Grade a submission in a fresh machine from the row's own image.

    The collect step runs on the agent's machine and writes the agent's workspace diff beside the
    supplied one; the evaluator grades the supplied patch when there is one and the collected diff
    otherwise.
    """
    return ScriptGrader(
        placement=GraderMachine(
            environment=environment,
            collect=(
                VerifierCommand(
                    argv=("bash", "-c", COLLECT_PATCH, "collect-patch", COLLECTED_PATH, BASE_REF),
                    cwd=WORKDIR,
                ),
            ),
            artifacts=(VerifierArtifact(source=COLLECTED_PATH, target=COLLECTED_PATH, kind=ArtifactKind.FILE),),
        ),
        argv=("bash", "/tests/evaluate.sh", SUBMISSION_PATH),
        cwd=WORKDIR,
        answer_path=None,
        reward=ExitCodeReward(),
        timeout=GRADER_TIMEOUT,
    )


def license_receipt(language: Language) -> LicenseReceipt:
    """The pinned card's MIT data license, and the repository licences that bound what retention embeds.

    The card covers the dataset the splits were published as. Every retained row also carries its
    upstream repository's patch and test code as oracle and verifier resources, so retention rests on
    repository-level terms too; the audit's ``banned_repositories`` drops each repository whose
    licence excludes it, and those bans are what make the embedded code admissible.
    """
    return LicenseReceipt(
        source_id=language.identifier,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-30T22:20:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _notes(language: Language) -> str:
    banned = ", ".join(sorted(language.banned_repositories))
    return (
        f"The {language.retained_rows} retained {language.split} rows of {REPO} at the {REVISION} pin, each a "
        "repository repair in its own SWE-bench image at base_commit. A row is graded by applying the hidden "
        "test patch, applying the collected workspace patch, rebuilding, running the row's test command and "
        "resolving its FAIL_TO_PASS/PASS_TO_PASS ids with the row's own log parser. Of the "
        f"{language.raw_rows} rows in the split, {language.language_rows} change a {language.split} source file "
        f"and {language.banned_rows} of those are dropped with their repository. Excluded repositories: {banned}. "
        f"{len(language.offline_unrunnable)} further rows are dropped because their reference solution or tests "
        "need the network while they are graded, which grading never allows."
    )


def _source(language: Language) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SWE_BENCH_LIVE,
            upstream_dataset=REPO,
            upstream_name="SWE-bench-Live MultiLang",
            subset=language.split,
            variant=None,
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            build_path=f"Pinned {language.split} repository repairs graded by each repository's own test command",
            family="swe-repo",
            tags=("agentic", "multi-turn", language.tag, "license:mit", "swe"),
            task_format=TaskFormat.TASKCOMPENDIUM,
            license_receipt=license_receipt(language),
            daytona_snapshot_count=None,
            daytona_count_basis=(
                "one distinct digest-pinned sweb.eval image per retained row; the count is measured "
                "on the conversion ledger rather than taken from the upstream image name list"
            ),
            notes=_notes(language),
        ),
        config=CurationRecipe(
            name=language.name,
            source=HfSource(REPO, REVISION, (f"data/{language.split}-*.parquet",), SourceFormat.PARQUET),
            convert=functools.partial(convert, language=language),
            version=VERSION,
            intended_use=IntendedUse.TRAIN,
            # The control trial runs a machine of the same shape as the task. A disk request here
            # would put back the quota a local-backend split deliberately leaves unset, and the
            # backend refuses the machine before the control ever starts.
            controls=Controls(
                golden=golden_control,
                memory_mb=language.environment.memory_mb,
                storage_mb=language.environment.storage_mb,
            ),
            resource_budget_bytes=RESOURCE_BUDGET_BYTES,
            web_hosts=REGISTRY_HOSTS,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [_source(language) for language in LANGUAGES]
