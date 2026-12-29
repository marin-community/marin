# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MultiPL-E and McEval: HumanEval/MBPP problems translated into thin-coverage languages.

Both sources ship a program prefix, a hidden test harness that the prefix's own
toolchain runs, and — for McEval — the authors' reference completion. A task asks
for the lines that continue the prefix; the shipped grade script splices the reply
between the source's prefix and test text and runs the language's compiler or
interpreter in a digest-pinned grader image. Nothing is rewritten into another
language, so a passing reply is a program that language runs.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import GraderPackage, grader_config
from taskcompendium.models import GraderMachine, PlainText, ScriptGrader, StdoutReward, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import (
    Controls,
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

from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).parent
GRADE_SCRIPT = HERE / "grade.sh"

MULTIPL_E_REPO = "nuprl/MultiPL-E"
MULTIPL_E_REVISION = "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2"
MULTIPL_E_README_SHA256 = "f78a40128ed3f92cf6115e5b1e2dd4e70517069c57ffb8898b1a1843dd656a57"
MULTIPL_E_LICENSE_IDS = ("mit",)
MULTIPL_E_LICENSE_LINES = ("license:", "- mit")

MCEVAL_REPO = "Multilingual-Multimodal-NLP/McEval"
MCEVAL_REVISION = "c4767fec950de7decd487a40a4dab2795df4a094"
MCEVAL_README_SHA256 = "95b70a5725cd5b6660e8f2daa18a08db8808a23235f78eda356ffb9dae7b2198"
MCEVAL_LICENSE_IDS = ("cc-by-sa-4.0",)
MCEVAL_LICENSE_LINES = ("license: cc-by-sa-4.0",)

MEASURED_ROWS = {
    ("multipl-e", "Perl"): 557,
    ("multipl-e", "R"): 558,
    ("multipl-e", "Julia"): 549,
    ("multipl-e", "Go"): 528,
    ("multipl-e", "Rust"): 510,
    ("multipl-e", "Swift"): 554,
    ("mceval", "Perl"): 50,
    ("mceval", "R"): 50,
    ("mceval", "Julia"): 50,
    ("mceval", "Go"): 50,
    ("mceval", "Rust"): 53,
    ("mceval", "Swift"): 50,
    ("mceval", "Fortran"): 50,
    ("mceval", "Visual Basic"): 50,
}
"""Rows at the pin that convert without a rejection, measured in-region over every pinned file."""

RESOLVED_AT = "2026-12-26T18:00:00+00:00"
RECIPE_VERSION = "1"
GRADER_TIMEOUT = 600.0
"""One compile-and-run, with room for a first `dotnet build` in a fresh sandbox."""
CONTROL_MEMORY_MB = 4096
CONTROL_STORAGE_MB = 10240

# The images below are pinned by digest and carry the toolchains the grade script
# runs. A language's image is part of its grader identity: changing one changes the
# source's grader digest and re-opens its downstream stages.
PERL_IMAGE = "docker.io/library/perl@sha256:b4d45eeb88baa3e4f9d59bee90f2e6e88950cd5595f993ea93a68362fe3316d7"
R_IMAGE = "docker.io/library/r-base@sha256:fa1972f31def171b83e0911e947ab8b57db143f0fc8a67af4c0d5ac329041646"
JULIA_IMAGE = "docker.io/library/julia@sha256:4594fded2b95069e815000aad7fe5038287627d9be0bd977bc275483cdece643"
GO_IMAGE = "docker.io/library/golang@sha256:1a6d4452c65dea36aac2e2d606b01b4a029ec90cc1ae53890540ce6173ea77ac"
RUST_IMAGE = "docker.io/library/rust@sha256:e51d0265072d2d9d5d320f6a44dde6b9ef13653b035098febd68cce8fa7c0bc4"
SWIFT_IMAGE = "docker.io/library/swift@sha256:e5c743bd011ff5a374ce97373ce212acf11703e25f2840879e2619a15500b3d3"
FORTRAN_IMAGE = "docker.io/library/gcc@sha256:5e927c284bf55a7dc796262e311a0703344f62f41f5621eb56843111b1d37e15"
VISUAL_BASIC_IMAGE = (
    "mcr.microsoft.com/dotnet/sdk@sha256:1b955f179b02df4f0eb5fadedaa898cbe44d620a64aab52eec72c8e91d1355b5"
)

RUBRIC = """
Check the given program prefix, the hidden test harness and the stated behaviour against each other. A correct reply
continues the prefix so that every shipped assertion passes; it must not need a different signature, different test
expectations, or a rewritten harness. Flag prefixes whose docstring contradicts their own tests, harnesses that cannot
compile against the prefix, and problems whose expected result is underdetermined. Hidden tests stay hidden from the
solver.
"""


@dataclass(frozen=True)
class Target:
    """One target the sources ship problems for: its Atlas subset, test-run command and grader image."""

    label: str
    subset: str
    toolchain: str
    image: str
    multipl_e: str | None = None
    mceval: str | None = None

    @property
    def language_tag(self) -> str:
        return f"language:{self.subset.lower()}"


TARGETS: tuple[Target, ...] = (
    Target("Perl", "Perl", "perl", PERL_IMAGE, multipl_e="pl", mceval="Perl"),
    Target("R", "R", "r", R_IMAGE, multipl_e="r", mceval="R"),
    Target("Julia", "Julia", "julia", JULIA_IMAGE, multipl_e="jl", mceval="Julia"),
    Target("Go", "Go", "go", GO_IMAGE, multipl_e="go", mceval="Go"),
    # McEval's Rust harness is a `#[cfg(test)]` module, so it needs `rustc --test`.
    Target("Rust", "Rust", "rust", RUST_IMAGE, multipl_e="rs"),
    Target("Rust", "Rust", "rust-test", RUST_IMAGE, mceval="Rust"),
    Target("Swift", "Swift", "swift", SWIFT_IMAGE, multipl_e="swift", mceval="Swift"),
    Target("Fortran", "Fortran", "fortran", FORTRAN_IMAGE, mceval="Fortran"),
    # McEval's Visual Basic harness asserts in a Debug build and prints "pass".
    Target("Visual Basic", "VisualBasic", "vb", VISUAL_BASIC_IMAGE, mceval="Visual Basic"),
)

# McEval's Rust prefixes import crates the tests never use and the grader image
# has no registry; the conversion drops those lines and records the change.
MCEVAL_RUST_UNUSED_IMPORTS = ("rand", "regex", "md5")
PERL_DEEP_EQUALITY = (("use Test::Deep;", "use Test::More;"), ("eq_deeply(", "is_deeply("))


def completion_instruction(target: Target) -> str:
    """The reply contract appended to a source's program prefix."""
    return (
        f"\n\nComplete this {target.label} program. Reply with only the lines that continue it, from the current "
        "position to the end of the function or program the hidden tests expect. Do not repeat the given lines, do "
        "not explain, and do not wrap the reply in a code fence."
    )


def polyglot_package(
    target: Target, context: ConversionContext, *, pre: str, post: str, config: Mapping[str, Any]
) -> GraderPackage:
    """The shell grader with this task's prefix, tests, toolchain and reference completion.

    The toolchain images (perl, r-base, julia, golang, rust, swift, gcc, dotnet) carry no Python, so the
    grader is a POSIX shell script rather than the catalog's usual ``python3 /tests/grade.py``.
    """
    files = (
        inline_resource("grade.sh", GRADE_SCRIPT.read_bytes()),
        inline_resource("pre.txt", pre.encode()),
        inline_resource("post.txt", post.encode()),
        inline_resource("lang.txt", target.toolchain.encode()),
        inline_resource("config.json", json.dumps(dict(config), sort_keys=True, allow_nan=False).encode()),
    )
    grader = ScriptGrader(
        argv=("sh", "/tests/grade.sh"),
        cwd="/",
        env={"ANSWER": DEFAULT_OUTPUT},
        placement=GraderMachine(environment=required_grader_environment(context)),
        answer_path=DEFAULT_OUTPUT,
        reward=StdoutReward(),
        timeout=GRADER_TIMEOUT,
    )
    return GraderPackage(grader, files)


def convert_multipl_e(
    row: RawRow, context: ConversionContext, *, target: Target
) -> TaskSpec | NormalizedTask | ImportRejection:
    """A MultiPL-E prefix whose hidden harness the reply must complete."""
    data = row.data
    prompt, tests = data.get("prompt"), data.get("tests")
    language, name = data.get("language"), data.get("name")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(tests, str) or not tests.strip():
        return source_defect("missing_prefix_or_tests", "prompt and tests must be nonempty strings")
    if not isinstance(language, str) or not isinstance(name, str) or not name.strip():
        return source_defect("missing_language_or_name", "language and name must be nonempty strings")
    if target.multipl_e is None or not language.startswith(target.multipl_e):
        return source_defect("language_mismatch", f"expected {target.multipl_e!r}, found {language!r}")
    post, changes = tests, []
    if target.multipl_e == "pl":
        post = _rewrite_perl_harness(tests)
        changes.append(
            NormalizationChange(
                field="grader.harness",
                reason=(
                    "MultiPL-E's Perl harness compares with Test::Deep's eq_deeply; Perl core ships Test::More's "
                    "is_deeply, which performs the same deep comparison and fails by dying."
                ),
                original="use Test::Deep; ... if(eq_deeply($candidate->(args), expected)) { ... }",
                replacement="use Test::More; ... if(is_deeply($candidate->(args), expected)) { ... }",
            )
        )
    package = polyglot_package(
        target, context, pre=prompt, post=post, config={"language": target.label, "toolchain": target.toolchain}
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=prompt + completion_instruction(target)),),
        package=package,
        answer_format=PlainText(),
        evidence={
            "native_name": name,
            "native_language": language,
            "prompt_terminology": data.get("prompt_terminology"),
            "stop_tokens": data.get("stop_tokens"),
        },
    )
    task = task.model_copy(
        update={
            "tags": ("eval", "code", target.subset.lower(), "multipl-e"),
            "labels": {"native_name": name, "native_language": language},
        }
    )
    return NormalizedTask(task, tuple(changes)) if changes else task


def convert_mceval(
    row: RawRow, context: ConversionContext, *, target: Target
) -> TaskSpec | NormalizedTask | ImportRejection:
    """An McEval generation problem whose hidden harness the reply must complete."""
    data = row.data
    needed = ("task_id", "prompt", "test", "canonical_solution")
    if any(not isinstance(data.get(field), str) or not data[field].strip() for field in needed):
        return source_defect("incomplete_mceval_row", f"expected nonempty {', '.join(needed)}")
    task_id, prompt, tests, solution = (data[field] for field in needed)
    if target.mceval is None or not task_id.startswith(f"{target.mceval}/"):
        return source_defect("language_mismatch", f"expected task_id prefix {target.mceval!r}, found {task_id!r}")
    if data.get("entry_point") is not None and not isinstance(data.get("entry_point"), str):
        return source_defect("invalid_entry_point", "entry_point must be a string when present")
    shown, changes = prompt, []
    if target.mceval == "Rust":
        stripped = _strip_unused_rust_imports(prompt)
        if stripped != prompt:
            shown = stripped
            changes.append(
                NormalizationChange(
                    field="context.events",
                    reason=(
                        "McEval's Rust prefixes import rand, regex and md5 without using them, and the grading image "
                        "has no crate registry."
                    ),
                    original="use rand::Rng;\nuse regex::Regex;\nuse md5;",
                    replacement=(
                        "The unused external `use` lines are dropped; the program and its tests are otherwise verbatim."
                    ),
                )
            )
    # McEval's Fortran test is the whole program, with the function under its
    # `contains` clause; every other harness is appended after the completed prefix.
    pre, post = (f"{tests.rstrip()}\n\n{shown}", "") if target.mceval == "Fortran" else (shown, tests)
    package = polyglot_package(
        target,
        context,
        pre=pre,
        post=post,
        config={"language": target.label, "toolchain": target.toolchain, "reference_reply": solution},
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=f"{shown.rstrip()}{completion_instruction(target)}"),),
        package=package,
        answer_format=PlainText(),
        evidence={
            "native_task_id": task_id,
            "entry_point": data.get("entry_point"),
            "signature": data.get("signature"),
            "level": data.get("level"),
        },
    )
    task = task.model_copy(
        update={
            "tags": ("eval", "code", target.subset.lower(), "mceval"),
            "labels": {"native_task_id": task_id},
        }
    )
    return NormalizedTask(task, tuple(changes)) if changes else task


def _rewrite_perl_harness(tests: str) -> str:
    rewritten = tests
    for original, replacement in PERL_DEEP_EQUALITY:
        rewritten = rewritten.replace(original, replacement)
    # Test::More fails the process at its END block once any test failed; without a plan it
    # instead reports "no plan was declared" and exits nonzero even when every check passed.
    return rewritten.rstrip() + "\n\ndone_testing();\n"


def _strip_unused_rust_imports(prompt: str) -> str:
    kept = [
        line
        for line in prompt.splitlines()
        if not (
            line.strip().startswith("use ")
            and any(line.strip().startswith(f"use {crate}") for crate in MCEVAL_RUST_UNUSED_IMPORTS)
        )
    ]
    return "\n".join(kept)


def mceval_reference(task: TaskSpec) -> Reply | None:
    """McEval publishes the authors' completion; it is the golden control's reply."""
    reply = grader_config(task).get("reference_reply")
    return answer_reply(task, reply) if isinstance(reply, str) else None


CONTROLS = Controls(golden=mceval_reference, memory_mb=CONTROL_MEMORY_MB, storage_mb=CONTROL_STORAGE_MB)
BOOTSTRAP_CONTROLS = Controls(memory_mb=CONTROL_MEMORY_MB, storage_mb=CONTROL_STORAGE_MB)


def _license_receipt(
    source_id: str, repo: str, revision: str, sha256: str, license_ids: tuple[str, ...], lines: tuple[str, ...]
) -> LicenseReceipt:
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
                kind="readme_license",
                sha256=sha256,
                license_ids=list(license_ids),
                quoted_lines=list(lines),
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def multipl_e_source(target: Target) -> RlDataSource[CurationRecipe]:
    """One MultiPL-E language: its HumanEval and MBPP translated problems."""
    assert target.multipl_e is not None
    source_id = source_identifier(SourceOrigin.NUPRL, "MultiPL-E", target.subset, None)
    files = tuple(f"{split}-{target.multipl_e}/test-00000-of-00001.parquet" for split in ("humaneval", "mbpp"))
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.NUPRL,
            upstream_dataset="MultiPL-E",
            upstream_name=MULTIPL_E_REPO,
            subset=target.subset,
            build_path="Atlas v2 language-gap intake",
            family="code",
            data_restriction=DataRestriction.OPEN,
            tags=("eval", "benchmark", "single-turn", "code", target.language_tag, "license:mit"),
            license_receipt=_license_receipt(
                source_id,
                MULTIPL_E_REPO,
                MULTIPL_E_REVISION,
                MULTIPL_E_README_SHA256,
                MULTIPL_E_LICENSE_IDS,
                MULTIPL_E_LICENSE_LINES,
            ),
            upstream_url=f"https://huggingface.co/datasets/{MULTIPL_E_REPO}",
            notes=(
                "HumanEval and MBPP translated into one language; each row is a program prefix plus a runnable test "
                "harness whose reply must continue the prefix. The source publishes no reference completion, so the "
                f"grader is verified by no-op controls only. Machine-translated per the card's annotations_creators. "
                f"The pinned files hold {MEASURED_ROWS[('multipl-e', target.label)]} rows, all of which convert."
            ),
        ),
        config=CurationRecipe(
            name=f"multipl-e-{target.subset.lower()}",
            source=HfSource(MULTIPL_E_REPO, MULTIPL_E_REVISION, files, SourceFormat.PARQUET),
            convert=partial(convert_multipl_e, target=target),
            version=RECIPE_VERSION,
            intended_use=IntendedUse.EVAL,
            rubric=RUBRIC,
            controls=BOOTSTRAP_CONTROLS,
            grader=Environment(image=target.image),
        ),
        pipeline=process_rows,
    )


def mceval_source(target: Target) -> RlDataSource[CurationRecipe]:
    """One McEval language's generation problems, with the authors' completions as the oracle."""
    assert target.mceval is not None
    source_id = source_identifier(SourceOrigin.MULTILINGUAL_MULTIMODAL_NLP, "McEval", target.subset, None)
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.MULTILINGUAL_MULTIMODAL_NLP,
            upstream_dataset="McEval",
            upstream_name=MCEVAL_REPO,
            subset=target.subset,
            build_path="Atlas v2 language-gap intake",
            family="code",
            data_restriction=DataRestriction.OPEN,
            tags=("eval", "benchmark", "single-turn", "code", target.language_tag, "license:cc-by-sa-4.0"),
            license_receipt=_license_receipt(
                source_id,
                MCEVAL_REPO,
                MCEVAL_REVISION,
                MCEVAL_README_SHA256,
                MCEVAL_LICENSE_IDS,
                MCEVAL_LICENSE_LINES,
            ),
            upstream_url=f"https://huggingface.co/datasets/{MCEVAL_REPO}",
            notes=(
                "McEval generation problems for one language. Only the pinned generation/*.jsonl file is ingested; the "
                "repository's completion and explanation splits are SFT-shaped and its vendored test libraries are not "
                "consumed. The shipped completion is the golden control. "
                f"The pinned file holds {MEASURED_ROWS[('mceval', target.label)]} rows, all of which convert."
            ),
        ),
        config=CurationRecipe(
            name=f"mceval-{target.subset.lower()}",
            source=HfSource(MCEVAL_REPO, MCEVAL_REVISION, (f"generation/{target.mceval}.jsonl",), SourceFormat.JSONL),
            convert=partial(convert_mceval, target=target),
            version=RECIPE_VERSION,
            intended_use=IntendedUse.EVAL,
            rubric=RUBRIC,
            controls=CONTROLS,
            grader=Environment(image=target.image),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [multipl_e_source(target) for target in TARGETS if target.multipl_e is not None] + [
        mceval_source(target) for target in TARGETS if target.mceval is not None
    ]
