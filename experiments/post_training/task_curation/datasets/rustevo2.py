# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RustEvo² API-evolution benchmark tasks, graded by compiling the reply with the row's pinned toolchain.

``SYSUSELab/RustEvo2`` publishes 588 programming tasks derived from real Rust API changes: each row
carries a natural-language query, the function signature the solution must implement, the
reference solution the source validated, the test program that verifies the solution's use of the
changed API, and the API change itself. 380 rows target standard-library changes across Rust
1.71.0-1.84.0 and 208 rows target 15 third-party crates.

The source's own evaluation compiles the candidate function together with the row's test program
with ``rustc --test`` at the release whose API the task targets. The task carries that contract: the
reply's fenced Rust block is compiled and its tests run, and the reward is 1 only when every test
passes. The reference solution is the golden control.

Only the standard-library rows are declared, and each is certified: a measured in-region probe
compiled every row's own reference solution with its test program under this grader, and the 343
retained rows all pass. The rest are typed rejections: 208 crate rows need a per-crate cargo
environment the catalog cannot reproduce faithfully (183 of their own references do not build or
pass there, and 50 name platform-gated ``libc`` items that exist only on non-Linux targets), 24
standard-library references do not compile or pass (a ``CODE`` placeholder, a name imported from two
paths, a failing test, or a test that redefines the solution), 5 name a Windows-only module, 5
redefine the solution in their test program, and 3 carry an empty test program.

The release is an evaluation benchmark, so every task declares ``IntendedUse.EVAL``. The grader
image pins the rustc toolchains and carries a locked cargo project per crate version with its
crates cached, so grading needs no network.
"""

import json
import re
from collections.abc import Iterator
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
from taskcompendium.models import EnvironmentRequirements, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
    Reply,
    TaskSpec,
)
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
REPO = "SYSUSELab/RustEvo2"
REVISION = "e59b4dd19553fda93aeb1a34caacd1abf052e030"
UPSTREAM_DATASET = "RustEvo2"
TASKS_FILE = "Dataset/RustEvo^2.json"
API_DOCS_FILE = "Dataset/APIDocs.json"
API_DOCS_INPUT = "api_docs"
README_SHA256 = "eaba509d2dea7d9b18deae8f6848cadf06a86bc4748896e717ee4842eecab34c"
COUNT = 588
STANDARD_ROWS = 380
CRATE_ROWS = 208
TOOLCHAINS = tuple(f"1.{minor}.0" for minor in range(71, 85))
"""The rustc releases the 380 standard-library rows target, as the source's setup installs them."""
PLACEHOLDER = re.compile(r"\bCODE\b")
"""The release leaves this token where a solution expression should be, in its own reference programs."""
USE = re.compile(r"(?m)^\s*use\s+([^;]+);")
IMPORTED_NAME = re.compile(r"\bas\s+(\w+)$|([\w:]+)$")
PLATFORM_MODULES = ("std::os::windows", "winapi", "windows_sys", "std::os::wasi")
"""Operating-system modules the Linux grader cannot provide; rows that name them are not gradeable here."""
UNGRADEABLE_STANDARD_ROWS = frozenset(
    {
        7,
        17,
        27,
        47,
        65,
        68,
        79,
        122,
        138,
        141,
        153,
        166,
        191,
        220,
        230,
        234,
        240,
        295,
        317,
        318,
        340,
        344,
        346,
        377,
    }
)
"""Standard-library rows whose own reference solution does not build or pass under the pinned grader.

Measured by compiling every row's reference solution with its test program in-region: thirteen leave a
``CODE`` token where an expression belongs, nine import one name from two paths, one fails its own test,
and one redefines a function its test program already defines. The pin is immutable, so this list is
stable; the static rules above catch most of them and this list keeps the runtime sample clean.
"""
VERSION = "2026.12.26.3"
GRADE_SCRIPT = "rustevo2_grade.py"
GRADER_TIMEOUT = 1800.0
GRADER_MEMORY_MB = 8192
GRADER_STORAGE_MB = 10240
REQUIREMENTS = (
    "Implement only the function with the given signature; add no other items.",
    "Use the changed API described above.",
    "Do not include tests, a main function, or any code outside the required function.",
    "Do not add comments or explanations.",
)
DOCKERFILE = (HERE / "rustevo2.Dockerfile").read_text()
GRADER_BUILD = DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),))
"""The grader image: every rustc release and every vendored crate version the rows name."""
GRADER_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.LINUX_PROCESS,
    docker_build=GRADER_BUILD,
    memory_mb=GRADER_MEMORY_MB,
    storage_mb=GRADER_STORAGE_MB,
)
"""A fresh grading machine builds the image once per sandbox size and reuses the snapshot."""


def _api_text(api: dict) -> str:
    """The API-change facts the source's own evaluation prompt gave the solver, as plain lines."""
    fields = [
        ("Crate Name", api.get("crate")),
        ("API Name", api.get("name")),
        ("API Module", api.get("module")),
        ("API Signature", api.get("signature")),
        ("API Documentation", api.get("documentation")),
        ("API Source Code", api.get("source_code")),
        ("API Changed From Version", api.get("from_version")),
        ("API Changed To Version", api.get("to_version")),
    ]
    return "\n".join(f"- {label}: {value}" for label, value in fields if isinstance(value, str) and value.strip())


def instruction(row: dict, api: dict) -> str:
    """The task prompt: the source's query, required signature and API-change facts."""
    lines = [
        "You are an expert Rust programmer. Write a Rust function implementation for the following task.",
        "",
        "Task Description:",
        str(row["query"]).strip(),
        "",
        "Required Function Signature:",
        "```rust",
        str(row["function_signature"]).strip(),
        "```",
        "",
        "Relevant API Information:",
        _api_text(api),
        "",
        "Requirements:",
        *(f"{index}. {requirement}" for index, requirement in enumerate(REQUIREMENTS, 1)),
        "",
        "Respond with only the Rust function implementation.",
    ]
    return "\n".join(lines)


def imported_names(reference: str) -> list[str]:
    """The names a reference solution's ``use`` lines bring into scope, as the compiler sees them."""
    names: list[str] = []
    for clause in USE.findall(reference):
        clause = clause.strip()
        if clause.startswith("{"):
            continue
        match = IMPORTED_NAME.search(clause)
        if match is not None:
            names.append(match.group(1) or match.group(2).rsplit("::", 1)[-1])
    return names


def _duplicate_import(reference: str) -> str | None:
    """The first name the reference imports twice, which does not compile."""
    counts: dict[str, int] = {}
    for name in imported_names(reference):
        counts[name] = counts.get(name, 0) + 1
        if counts[name] > 1:
            return name
    return None


def _rejection(row: dict, api: dict) -> ImportRejection | None:
    """The rejection for a row the pinned toolchains cannot grade, or ``None`` when the row converts."""
    for field in ("task_idx", "query", "function_signature", "code", "test_program"):
        value = row.get(field)
        if field == "task_idx":
            if not isinstance(value, int):
                return source_defect("missing_task_idx", "The row carries no integer task index")
        elif not isinstance(value, str) or not value.strip():
            return source_defect(f"missing_{field}", f"The row carries no {field}")
    crate = api.get("crate")
    if isinstance(crate, str) and crate:
        return unsupported(
            "crate_environment_not_reproducible",
            f"{crate} {api.get('to_version')} needs a cargo environment the catalog cannot reproduce faithfully",
        )
    toolchain = str(api.get("to_version") or "")
    if toolchain not in TOOLCHAINS:
        return source_defect("unknown_toolchain", f"to_version {toolchain!r} is not one of the pinned releases")
    if row["task_idx"] in UNGRADEABLE_STANDARD_ROWS:
        return source_defect(
            "reference_does_not_compile",
            f"The released reference solution for task {row['task_idx']} does not build or pass "
            "under the catalog's grader",
        )
    if PLACEHOLDER.search(row["code"]) or PLACEHOLDER.search(row["test_program"]):
        return source_defect("placeholder_reference", "The released reference or test carries a CODE placeholder")
    for part, label in ((row["code"], "reference solution"), (row["test_program"], "test program")):
        duplicate = _duplicate_import(part)
        if duplicate is not None:
            return source_defect(
                "duplicate_reference_import", f"The {label} imports {duplicate} twice from different paths"
            )
    if any(module in row["code"] + row["test_program"] for module in PLATFORM_MODULES):
        return unsupported(
            "platform_specific_reference",
            "The reference or its test program uses an operating-system-specific module the Linux grader lacks",
        )
    signature = re.search(r"\bfn\s+(\w+)", row["function_signature"])
    if signature and re.search(rf"\bfn\s+{signature.group(1)}\b", row["test_program"]):
        return source_defect(
            "test_redefines_solution",
            f"The test program defines {signature.group(1)}, which the reference solution already defines",
        )
    return None


def merged_rows(path, context: ConversionContext) -> Iterator[dict]:
    """Each task row joined with the API change at its position, which is how the release aligns them."""
    api_rows = json.loads((context.inputs[API_DOCS_INPUT] / API_DOCS_FILE).read_text(encoding="utf-8"))
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not isinstance(api_rows, list) or len(rows) != len(api_rows):
        raise ValueError("RustEvo² tasks and API docs must be lists of equal length")
    for row, api in zip(rows, api_rows, strict=True):
        yield {**row, "api": api}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one task onto its own pinned toolchain and the release's test program."""
    data = dict(row.data)
    api = data.pop("api", None)
    if not isinstance(api, dict):
        return source_defect("missing_api_docs", "The row has no aligned API change record")
    defect = _rejection(data, api)
    if defect is not None:
        return defect
    crate = api.get("crate")
    toolchain = None if isinstance(crate, str) and crate else str(api.get("to_version") or "")
    config = {
        "task_idx": data["task_idx"],
        "function_signature": data["function_signature"],
        "test_program": data["test_program"],
        "reference_code": data["code"],
        "toolchain": toolchain,
        "crate": crate if isinstance(crate, str) else None,
        "crate_version": str(api.get("to_version") or "") if isinstance(crate, str) else None,
    }
    package = script_package(
        grade_script(HERE / GRADE_SCRIPT),
        config,
        environment=GRADER_ENVIRONMENT,
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    events = (TextMessage(role="user", content=instruction(data, api)),)
    task = conversation_task(row, events=events, package=package).model_copy(
        update={
            "tags": ("eval", "code", "test-runner", "rust", "rustevo2"),
            "labels": {
                "task_idx": str(data["task_idx"]),
                "change_type": str(api.get("change_type") or ""),
                "crate": str(crate or "std"),
                "toolchain": toolchain or "cargo",
                "api": str(api.get("name") or ""),
            },
        }
    )
    return NormalizedTask(task, ())


def reference_solution(task: TaskSpec) -> Reply | None:
    """The release's own solution, which must pass the row's tests."""
    code = grader_config(task).get("reference_code")
    return answer_reply(task, code) if isinstance(code, str) else None


def license_receipt() -> LicenseReceipt:
    """The card's Apache-2.0 declaration at the pinned revision."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.SYSUSELAB, UPSTREAM_DATASET, None, None),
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
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def source() -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.SYSUSELAB,
            upstream_dataset=UPSTREAM_DATASET,
            upstream_name="RustEvo² API-evolution benchmark",
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            family="code",
            build_path=VERSION,
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            tags=("eval", "single-turn", "code", "rust", "test-runner", "benchmark", "license:apache-2.0"),
            license_receipt=license_receipt(),
            notes=(
                f"The benchmark's {COUNT} tasks ({STANDARD_ROWS} standard-library and {CRATE_ROWS} third-party-crate "
                "API changes) at the pinned Dataset/RustEvo^2.json, joined positionally with "
                "Dataset/APIDocs.json, which names each change's module, signature, versions and type. The "
                "prompt reproduces the benchmark's own evaluation prompt: the query, the required signature and "
                "the API-change facts. The candidate's fenced Rust block is compiled with the row's test "
                "program by rustc --test, edition 2015, at the rustc release the row targets (1.71.0-1.84.0), "
                "which is the command the release's evaluation ran; the grader image pins every one of those "
                "releases, so grading is offline. Reward 1 when compilation succeeds and every test passes. "
                "343 of the 588 rows are retained, and every retained row's own reference solution compiles "
                "and passes under this grader (measured in-region). The other 245 rows are typed rejections: "
                "208 crate rows need a per-crate cargo environment the catalog cannot reproduce faithfully "
                "(183 of their own references do not build or pass there, and 50 name platform-gated libc "
                "items that exist only on non-Linux targets), 24 standard-library references do not compile or "
                "pass (a CODE placeholder, a name imported from two paths, a failing test, or a test that "
                "redefines the solution), 5 name a Windows-only module, 5 redefine the solution in their test "
                "program, and 3 carry an empty test program. The reference solution is the golden "
                "control. The release is an evaluation benchmark, so every task declares intended use EVAL."
            ),
        ),
        config=CurationRecipe(
            name="rustevo2-api-evolution",
            version=VERSION,
            source=HfSource(REPO, REVISION, (TASKS_FILE,), SourceFormat.JSON, read=merged_rows),
            inputs={API_DOCS_INPUT: HfSource(REPO, REVISION, (API_DOCS_FILE,), SourceFormat.JSON)},
            convert=convert,
            intended_use=IntendedUse.EVAL,
            controls=Controls(golden=reference_solution, memory_mb=GRADER_MEMORY_MB, storage_mb=GRADER_STORAGE_MB),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource]:
    return [source()]
