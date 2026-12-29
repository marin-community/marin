# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tankoha's Pascal-dialect tasks, graded with Free Pascal against the row's printed output.

``Tankoha/pascal-dialects-sft-v1`` publishes 5,055 synthetic Object Pascal tasks over five dialects
(``objfpc``, ``fpc-delphi``, ``delphi``, ``unleashed``, ``oxygene``). Every row carries a prompt, a
reference answer whose program compiled and printed the stored ``expected_stdout``, the dialect and
the task type (write, extend, fix, convert, unit). The answer is prose plus one or more fenced
Pascal sources; ``unit`` rows ship a unit and the test program that exercises it.

The task asks for the program and grades it exactly as the source verified it: every fenced block
is a source file, the last ``program`` block is compiled with the dialect's Free Pascal mode, and
the reply scores 1 only when the program runs and prints the stored stdout. Free Pascal is the only
compiler available to the catalog, so rows in ``unleashed`` (the Unleashed Pascal fork), ``oxygene``
(RemObjects' .NET compiler) and ``delphi`` are rejected as unsupported. The ``delphi`` rows are the
ones the release records under its Free Pascal approximation, and 904 of the 910 train rows use the
Delphi-namespaced RTL, which Free Pascal cannot resolve; a guard also rejects any remaining row
whose program references such a unit. A correct answer to those rows would fail a compiler the
catalog carries.

The release's ``train`` split is a training population and its ``valid`` split is held out for
evaluation; the two splits are separate sources so evaluation rows never enter the training set.
"""

import re
from pathlib import Path

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import grader_config
from taskcompendium.models import EnvironmentRequirements, StatedFormat, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    Converter,
    ImportRejection,
    IntendedUse,
    NormalizationChange,
    NormalizedTask,
    RawRow,
    Reply,
    TaskSpec,
)
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.pascal_dialects_grade import CODE_BLOCK
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "Tankoha/pascal-dialects-sft-v1"
REVISION = "b3628a1a4b9ee630581154002a87e62d6d3f4d11"
UPSTREAM_DATASET = "pascal-dialects-sft-v1"
README_SHA256 = "751e3c5dd0e7fb2a6441ffeddb590d860d220db57e7a1985e831145f5fa9f982"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
VERSION = "2026.12.29.1"
DIALECT_MODES = {"objfpc": "objfpc", "fpc-delphi": "delphi"}
"""Rows whose dialect Free Pascal compiles, and the mode its compiler validated them under."""
UNSUPPORTED_DIALECTS = {
    "delphi": (
        "the release approximated these rows with Free Pascal, and 904 of the 910 train rows name the "
        "Delphi RTL, which Free Pascal cannot resolve"
    ),
    "unleashed": "the rows need the Unleashed Pascal fork, which the catalog does not carry",
    "oxygene": "the rows need RemObjects Oxygene on .NET, which the catalog does not carry",
}
"""Dialects Free Pascal cannot build, with the measured reason each is rejected."""
DELPHI_NAMESPACES = frozenset({"System", "Vcl", "FMX", "Winapi", "Data", "Datasnap", "Soap", "Xml", "Bde"})
"""Unit namespaces Delphi resolves and Free Pascal does not: the Delphi compiler's own RTL, VCL and FMX."""
USES = re.compile(r"^[ \t]*uses\s+(.*?);", re.MULTILINE | re.IGNORECASE | re.DOTALL)
GRADE_SCRIPT = "pascal_dialects_grade.py"
GRADER_TIMEOUT = 600.0
GRADER_MEMORY_MB = 4096
GRADER_STORAGE_MB = 10240
FORMAT_INSTRUCTION = (
    "\n\nReturn the complete program in a single ```pascal fenced block. When the task asks for more "
    "than one source file, put each one in its own ```pascal fenced block."
)
DOCKERFILE = (HERE / "pascal_dialects.Dockerfile").read_text()
GRADER_BUILD = DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),))
"""The grader image: Debian's Free Pascal, the compiler the release validated the rows with."""
GRADER_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    docker_build=GRADER_BUILD,
    memory_mb=GRADER_MEMORY_MB,
    storage_mb=GRADER_STORAGE_MB,
)
"""A fresh grading machine builds the image once per sandbox size and reuses the snapshot."""
TRAIN_NOTES = (
    "The release's v1.2 train split: 4,800 rows generated over five Pascal dialects and verified by "
    "compiling, running and comparing the printed output. The task is the row's prompt verbatim, plus a "
    "recorded fenced-source format instruction; the reply's fenced blocks are written as source files and "
    "the last program block is compiled with Free Pascal in the row's dialect mode (objfpc -> -Mobjfpc; "
    "fpc-delphi -> -Mdelphi, the mode the release compiled its Delphi approximation with) and run "
    "with no input. Reward 1 when the program exits zero and prints the stored expected stdout, with line "
    "endings and a trailing newline normalized. 1,863 of the 4,800 rows convert: every objfpc and fpc-delphi "
    "row. The 910 delphi, 981 unleashed and 1,046 oxygene rows are rejected as unsupported because the "
    "catalog carries neither the Delphi compiler, the Unleashed fork nor RemObjects Oxygene. A guard also "
    "rejects any remaining row whose program references a Delphi-namespaced unit Free Pascal does not "
    "provide; no objfpc or fpc-delphi row in this split does. Rows whose sample does not record the "
    "source's acceptance, carry no expected output, or carry no fenced source are rejected as source "
    "defects; this split has none. The reference answer is the golden control."
)
VALID_NOTES = (
    "The release's v1.2 validation split, held out of the training population: 255 rows under the same "
    "contract as the train split. 96 of the 255 rows convert: every objfpc and fpc-delphi row. The 48 "
    "delphi, 57 unleashed and 54 oxygene rows are rejected as unsupported because Free Pascal cannot build "
    "those dialects, and no row in this split carries a source defect. The validation split is a synthetic "
    "held-out panel, not an independently collected benchmark. The reference answer is the golden control."
)


def _delphi_unit(blocks: list[str]) -> str | None:
    """The first Delphi-namespaced unit a program uses, which Free Pascal cannot resolve."""
    for block in blocks:
        for clause in USES.findall(block):
            for unit in clause.split(","):
                name = unit.split()[0] if unit.split() else ""
                if name.partition(".")[0] in DELPHI_NAMESPACES:
                    return name
    return None


def _defect(data: dict) -> ImportRejection | None:
    """The rejection for an ungradeable row, or ``None`` when the row converts."""
    dialect = data.get("dialect")
    if dialect in UNSUPPORTED_DIALECTS:
        return unsupported("dialect_compiler_unavailable", f"{dialect}: {UNSUPPORTED_DIALECTS[dialect]}")
    if dialect not in DIALECT_MODES:
        return source_defect("unknown_dialect", f"dialect {dialect!r} is not one of the release's five")
    identifier = data.get("id")
    if not isinstance(identifier, str) or not identifier.strip():
        return source_defect("missing_id", "The row carries no sample id")
    for field in ("prompt", "answer", "expected_stdout"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            return source_defect(f"missing_{field}", f"{identifier} carries no {field}")
    if data.get("verify") != "accepted":
        return source_defect("unverified_row", f"{identifier} does not record the source's acceptance")
    blocks = CODE_BLOCK.findall(data["answer"])
    if not blocks:
        return source_defect("reference_without_program", f"{identifier} carries no fenced Pascal source")
    delphi_unit = _delphi_unit(blocks)
    if delphi_unit is not None:
        return unsupported(
            "delphi_unit_unavailable",
            f"{identifier} uses {delphi_unit}, a Delphi-namespaced unit Free Pascal does not provide",
        )
    return None


def _lower(row: RawRow, use: str) -> NormalizedTask | ImportRejection:
    """Lower one dialect task onto Free Pascal in the mode the source validated it under."""
    data = dict(row.data)
    defect = _defect(data)
    if defect is not None:
        return defect
    dialect = data["dialect"]
    config = {
        "id": data["id"],
        "dialect": dialect,
        "mode": DIALECT_MODES[dialect],
        "expected_stdout": data["expected_stdout"],
        "reference_answer": data["answer"],
    }
    package = script_package(
        grade_script(HERE / GRADE_SCRIPT),
        config,
        environment=GRADER_ENVIRONMENT,
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    events = (TextMessage(role="user", content=data["prompt"].strip() + FORMAT_INSTRUCTION),)
    task = conversation_task(row, events=events, package=package, answer_format=StatedFormat()).model_copy(
        update={
            "tags": (use, "code", "test-runner", "pascal", "delphi"),
            "labels": {
                "dialect": dialect,
                "pascal_class": str(data.get("class") or ""),
                "task_type": str(data.get("task_type") or ""),
                "language": str(data.get("language") or ""),
                "topic": str(data.get("topic") or ""),
            },
        }
    )
    change = NormalizationChange(
        field="context.events",
        reason="Append the fenced-source instruction to the source prompt; the prompt text stays verbatim.",
        original="The native prompt asks for a program without fixing a reply format.",
        replacement="The task asks for the program in ```pascal fenced blocks so the grader can extract it.",
    )
    return NormalizedTask(task, (change,))


def convert_train(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Lower a training-split row; the task carries the train use tag."""
    return _lower(row, IntendedUse.TRAIN.value)


def convert_valid(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Lower a held-out validation row; the task carries the eval use tag."""
    return _lower(row, IntendedUse.EVAL.value)


def reference_answer(task: TaskSpec) -> Reply | None:
    """The release's own answer, whose program printed the stored stdout."""
    answer = grader_config(task).get("reference_answer")
    return answer_reply(task, answer) if isinstance(answer, str) else None


def license_receipt(subset: str | None) -> LicenseReceipt:
    """The card's Apache-2.0 declaration beside the repository's Apache License 2.0 file."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.TANKOHA, UPSTREAM_DATASET, subset, None),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-26T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSE",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def _source(
    subset: str,
    filename: str,
    intended_use: IntendedUse,
    convert: Converter,
    notes: str,
) -> RlDataSource:
    """One release split as its own source population under its declared use."""
    tags = (
        intended_use.value,
        "single-turn",
        "code",
        "pascal",
        "test-runner",
        "license:apache-2.0",
    )
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.TANKOHA,
            upstream_dataset=UPSTREAM_DATASET,
            upstream_name="Pascal dialect programs",
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            subset=subset,
            family="code",
            build_path=VERSION,
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            tags=tags,
            license_receipt=license_receipt(subset),
            notes=notes,
        ),
        config=CurationRecipe(
            name=f"pascal-dialects-{subset}",
            version=VERSION,
            source=HfSource(REPO, REVISION, (filename,), SourceFormat.JSONL),
            convert=convert,
            intended_use=intended_use,
            controls=Controls(golden=reference_answer, memory_mb=GRADER_MEMORY_MB, storage_mb=GRADER_STORAGE_MB),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource]:
    return [
        _source("train", "data/v1.2/train.jsonl", IntendedUse.TRAIN, convert_train, TRAIN_NOTES),
        _source("valid", "data/v1.2/valid.jsonl", IntendedUse.EVAL, convert_valid, VALID_NOTES),
    ]
