# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NTU-NLP xCodeEval derived-code splits: C repair and C program synthesis.

``apr/test/C.jsonl`` publishes a buggy GNU C11 program per row over a problem the shared
``problem_descriptions.jsonl`` states; ``program_synthesis/test/prog_syn_test.jsonl`` names the
problems a solver must write a program for. Both join ``unittest_db.json``, which holds every
problem's hidden stdin cases and the outputs the problem accepts, keyed by ``src_uid``.

Rows are evaluation tasks: the APR and program-synthesis test splits are the benchmark's held-out
problems, so both sources declare ``IntendedUse.EVAL``. The reply is a complete C program, which
``xcodeeval_grade.py`` compiles with gcc and runs over the hidden cases, accepting a case only when
the reply's stdout matches one of the outputs the problem accepts under verifyit's exact policy.
"""

import json
from functools import cache
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.models import PlainText, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import COMPILER_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.skyrl.code import reference_solution
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

HERE = Path(__file__).parent
REPO = "NTU-NLP-sg/xCodeEval"
REVISION = "aa09386604075a3e80bcdb315dd68bcc117dedc0"
README_SHA256 = "8e2d272bc5a553eee5c371399de9ff17e5c88b1cf4f0e00523eb49dec11adb25"
README_QUOTE = "- cc-by-4.0"
DESCRIPTIONS = "problem_descriptions.jsonl"
UNITTESTS = "unittest_db.json"
DESCRIPTIONS_INPUT = "descriptions"
UNITTESTS_INPUT = "unittests"
APR_FILE = "apr/test/C.jsonl"
APR_DATASET = "xCodeEval/apr/test/C"
APR_ROWS = 1_957
SYNTHESIS_FILE = "program_synthesis/test/prog_syn_test.jsonl"
SYNTHESIS_DATASET = "xCodeEval/program_synthesis/test"
SYNTHESIS_ROWS = 952
VERSION = "2026.12.26.1"
GRADER_TIMEOUT = 900.0
PER_CASE_TIMEOUT = 2.0
LANGUAGE = "C"
GRADE = grade_script(HERE / "xcodeeval_grade.py")
CODE_INSTRUCTION = (
    "\nWrite a complete C program that reads standard input and writes standard output. "
    "Return it as one ```c code block."
)
REPAIR_INSTRUCTION = (
    "\nThe program below does not solve the problem. Repair it so it passes the problem's hidden tests. "
    "Return the complete corrected C program as one ```c code block."
)

XCODEEVAL_RUBRIC = """
Check the statement, its input and output specification, the constraints and the public example against
the hidden cases the shared unittest database stores.

Exact stdout comparison grades a problem whose output is one text; a problem that states a numeric
tolerance or several valid answers cannot be graded that way, and a task that stores one is a defect.

The APR task ships a program that fails the hidden tests. Its repair must pass every case, not merely
compile. Missing oracle controls imply verification uncertainty, not an automatically bad problem.
"""


@cache
def _descriptions(path: str) -> dict[str, dict[str, Any]]:
    problems: dict[str, dict[str, Any]] = {}
    with StoragePath(path).open("rb") as handle:
        for line in handle:
            row = json.loads(line)
            problems[str(row["src_uid"])] = row
    return problems


@cache
def _unittests(path: str) -> dict[str, list[dict[str, Any]]]:
    return json.loads(StoragePath(path).read_text())


def _hidden_tests(context: ConversionContext) -> dict[str, list[dict[str, Any]]]:
    """The shared unittest database the source declares as an auxiliary input."""
    return _unittests(str(context.inputs[UNITTESTS_INPUT] / UNITTESTS))


def _descriptions_and_tests(
    context: ConversionContext,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    descriptions = _descriptions(str(context.inputs[DESCRIPTIONS_INPUT] / DESCRIPTIONS))
    return descriptions, _hidden_tests(context)


def statement(problem: dict[str, Any]) -> str:
    """The public problem text the benchmark's own prompt template publishes."""
    parts = [str(problem.get(field) or "").strip() for field in ("description", "input_spec", "output_spec")]
    samples_in = problem.get("sample_inputs") or []
    samples_out = problem.get("sample_outputs") or []
    for index, sample in enumerate(samples_in):
        expected = samples_out[index] if index < len(samples_out) else ""
        parts.append(f"Sample input:\n{sample}\n\nSample output:\n{expected}")
    limits = [
        f"{name}: {problem[name]}"
        for name in ("input_from", "output_to", "time_limit", "memory_limit")
        if problem.get(name)
    ]
    return "\n\n".join([part for part in parts if part] + (["\n".join(limits)] if limits else []))


def cases(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The hidden cases of one problem, with every output the problem accepts."""
    return [{"input": str(case["input"]), "output": [str(value) for value in case["output"]]} for case in tests]


def _problem_task(
    row: RawRow,
    context: ConversionContext,
    *,
    instruction: str,
    cases: list[dict[str, Any]],
    evidence: dict[str, Any],
    reference: str | None,
) -> TaskSpec:
    package = script_package(
        GRADE,
        {"test_cases": cases, "per_case_timeout": PER_CASE_TIMEOUT, "reference_reply": reference},
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    return conversation_task(
        row,
        events=(TextMessage(role="user", content=instruction),),
        package=package,
        answer_format=PlainText(),
        evidence=evidence,
    )


def convert_repair(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    buggy = str(data.get("bug_source_code") or "")
    problem_id = str(data.get("src_uid") or "")
    if not buggy.strip() or not problem_id:
        return source_defect("missing_buggy_program", "bug_source_code and src_uid are required")
    descriptions, tests = _descriptions_and_tests(context)
    problem = descriptions.get(problem_id)
    if problem is None:
        return source_defect("missing_problem_statement", f"{problem_id}: no shared problem description")
    problem_tests = tests.get(problem_id)
    if not problem_tests:
        return source_defect("missing_hidden_tests", f"{problem_id}: no hidden case in the unittest database")
    instruction = f"{statement(problem)}\n\nThe program to repair:\n```c\n{buggy}\n```{REPAIR_INSTRUCTION}"
    return _problem_task(
        row,
        context,
        instruction=instruction,
        cases=cases(problem_tests),
        evidence={
            key: data[key] for key in ("apr_id", "bug_code_uid", "difficulty", "tags", "bug_exec_outcome") if key in data
        },
        reference=f"```c\n{data['fixed_source_code']}\n```" if data.get("fixed_source_code") else None,
    )


def convert_synthesis(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    problem_id = str(data.get("src_uid") or "")
    if not problem_id:
        return source_defect("missing_problem_id", "the row names no src_uid")
    if not str(data.get("description") or "").strip():
        return source_defect("missing_problem_statement", f"{problem_id}: no problem description")
    problem_tests = _hidden_tests(context).get(problem_id)
    if not problem_tests:
        return source_defect("missing_hidden_tests", f"{problem_id}: no hidden case in the unittest database")
    return _problem_task(
        row,
        context,
        instruction=statement(data) + CODE_INSTRUCTION,
        cases=cases(problem_tests),
        evidence={key: data[key] for key in ("difficulty", "tags", "time_limit", "memory_limit") if key in data},
        reference=None,
    )


def license_receipt(dataset: str) -> LicenseReceipt:
    """The card's CC-BY-4.0 declaration at the pinned revision; the repository ships no licence file."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.NTU_NLP, dataset, None, None),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-26T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=[README_QUOTE],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _source(
    *,
    dataset: str,
    file: str,
    name: str,
    version: str,
    convert,
    rows: int,
    notes: str,
    inputs: dict[str, HfSource],
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NTU_NLP,
            upstream_dataset=dataset,
            upstream_name=f"NTU-NLP {dataset}",
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            subset=None,
            family="competitive-programming",
            build_path="Hidden cases from the shared unittest database, compiled and run with gcc",
            tags=("eval", "rlvr", "single-turn", "benchmark", "license:cc-by-4.0", "gym/lcb"),
            license_receipt=license_receipt(dataset),
            notes=notes.format(rows=rows),
        ),
        config=CurationRecipe(
            name=name,
            source=HfSource(REPO, REVISION, (file,), SourceFormat.JSONL),
            convert=convert,
            version=version,
            intended_use=IntendedUse.EVAL,
            rubric=XCODEEVAL_RUBRIC,
            controls=Controls(golden=reference_solution),
            grader=COMPILER_GRADER_PACKAGES,
            inputs=inputs,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source(
            dataset=APR_DATASET,
            file=APR_FILE,
            name="xcodeeval-apr-c",
            version=VERSION,
            convert=convert_repair,
            rows=APR_ROWS,
            inputs={
                DESCRIPTIONS_INPUT: HfSource(REPO, REVISION, (DESCRIPTIONS,), SourceFormat.JSONL),
                UNITTESTS_INPUT: HfSource(REPO, REVISION, (UNITTESTS,), SourceFormat.JSONL),
            },
            notes=(
                "The xCodeEval automatic-program-repair test split for GNU C11: {rows:,} rows, each a "
                "buggy program over a problem the shared description file states. The release publishes "
                "the program to repair; the hidden cases come from its shared unittest database."
            ),
        ),
        _source(
            dataset=SYNTHESIS_DATASET,
            file=SYNTHESIS_FILE,
            name="xcodeeval-program-synthesis",
            version=VERSION,
            convert=convert_synthesis,
            rows=SYNTHESIS_ROWS,
            inputs={UNITTESTS_INPUT: HfSource(REPO, REVISION, (UNITTESTS,), SourceFormat.JSONL)},
            notes=(
                "The xCodeEval program-synthesis test split over the problems its shared unittest "
                "database holds hidden cases for: {rows:,} problems, each a statement the solver "
                "answers with one complete C program."
            ),
        ),
    ]
