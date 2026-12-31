# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ByteDance-Seed Code-Contests-Plus ``1x`` competitive-programming problems.

Each of the 11,690 problems carries the contest statement, the input/output cases the release's
generator-validator agent system produced, and the release's own testlib output checker. A row
becomes a task when the problem's accepted output is a single text the exact stdout comparison can
grade: a checker that allows a numeric tolerance or several valid answers is a special judge, and
that problem is rejected here instead of being graded by a comparison its own checker contradicts.

The reply is Python 3 and the hidden cases are sampled evenly from the release's ``1x`` set, scored
by verifyit's LiveCodeBench stdio mode. The release labels
its verified submissions ``cpp``, ``java``, ``py3`` and ``py2``, and only ``py3`` answers run under
python3, so a problem with no verified ``py3`` submission is rejected: that release program is the
golden control, and it must pass every case the task grades.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import pyarrow.parquet as pq
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from verifyit.modes.livecodebench import STDIN_TEST_TYPE

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.skyrl.code import (
    CODE_INSTRUCTION,
    lcb_package,
    scored_task,
)
from experiments.post_training.task_curation.datasets.skyrl.code import (
    CONTROLS as LCB_CONTROLS,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

DATASET = "Code-Contests-Plus"
REPO = "ByteDance-Seed/Code-Contests-Plus"
REVISION = "96c850540fade31d384a25766461e0da6b08f5fc"
SUBSET = "1x"
FILES = ("ccplus_1x/part-*.parquet",)
EXPECTED_ROWS = 11_690
VERSION = "2026.12.26.1"
SOURCE_ID = source_identifier(SourceOrigin.BYTEDANCE_SEED, DATASET, SUBSET, None)
README_SHA256 = "e07e6fa07aa5752824a95d92f3c962ea8ac6904289bbb4e882b9b4a01a96377f"
LICENSE_SHA256 = "f5b745ef98087f531e719ee8ca6a96809444573ecc7173c6fa68eaad39b3cc3f"
README_QUOTE = "license: cc-by-4.0"
MAX_CASES = 6
"""Cases kept per task, spaced evenly through the release's order.

The release averages 25 generated cases per problem and some are megabytes wide, so a task that
kept all of them would carry tens of gigabytes for the catalog. Six evenly spaced cases keep the
release's own diversity while bounding what one task ships.
"""
ROW_BATCH = 16
"""Rows read per Parquet batch: one problem carries its submissions and cases, so a batch stays bounded."""
PROBLEM_COLUMNS = (
    "id",
    "source",
    "title",
    "description",
    "checker",
    "generator_cmd",
    "test_cases",
    "correct_submissions",
    "true_positive_rate",
    "true_negative_rate",
)
"""The columns conversion reads. ``incorrect_submissions`` alone is most of the release's bytes."""
PYTHON_ANSWER_LANGUAGES = ("py3", "python3", "python", "pypy3")
"""The release's labels for a Python 3 submission it verified; ``py2`` answers do not run under python3."""
FLOAT_MARKERS = ("eps", "1e-", "setprecision", "stod(", "stold(", "atof(", "relative", "absolute")
"""Checker text that names a numeric tolerance, which exact stdout comparison cannot honour."""
MULTI_ANSWER_MARKERS = ("any", "quitp")
"""Checker text that means the release's own judge accepts more than one output.

The release ships a generated testlib checker for every problem. Its comments and code name a numeric
tolerance or a set of accepted answers whenever the problem has them, which exact stdout comparison
cannot honour, so those problems are rejected rather than graded by the wrong contract.
"""

CODE_CONTESTS_PLUS_RUBRIC = """
Check the statement, constraints, stdin/stdout format and public examples against the hidden cases.

A problem whose checker accepts a numeric tolerance or several valid answers cannot be graded by exact
comparison; report it rather than judging the reply against one stored output.

Missing oracle controls imply verification uncertainty, not an automatically bad problem.
"""


def read_problems(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Stream one ``1x`` Parquet shard in bounded batches, over the columns conversion reads."""
    with path.open("rb") as handle:
        for batch in pq.ParquetFile(handle).iter_batches(batch_size=ROW_BATCH, columns=list(PROBLEM_COLUMNS)):
            yield from batch.to_pylist()


def accepted_outputs_exactly(checker: str) -> bool:
    """Whether the release's checker compares one exact token stream.

    A checker that reads a float tolerance, a relative or absolute error, or a set of accepted answers
    judges outputs exact comparison rejects. An empty checker leaves the stored output as the whole
    contract.
    """
    lowered = checker.lower()
    if any(marker in lowered for marker in FLOAT_MARKERS + MULTI_ANSWER_MARKERS):
        return False
    return True


def python_reference(submissions: Iterable[Mapping[str, object]] | None) -> str | None:
    """The source code of the first correct Python 3 submission the release verified."""
    for submission in submissions or ():
        language = str(submission.get("language") or "").lower()
        code = str(submission.get("code") or "")
        if code.strip() and language in PYTHON_ANSWER_LANGUAGES:
            return code
    return None


def case_list(cases: Iterable[Mapping[str, object]] | None) -> list[dict[str, str]]:
    """At most ``MAX_CASES`` of the release's cases, evenly spaced, in the evaluator's stdin layout."""
    release = list(cases or ())
    step = max(1, -(-len(release) // MAX_CASES))
    return [
        {"input": str(case["input"]), "output": str(case["output"]), "testtype": STDIN_TEST_TYPE}
        for case in release[::step][:MAX_CASES]
    ]


def convert_problem(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    problem_id = str(data.get("id") or "")
    description = str(data.get("description") or "").strip()
    if not problem_id or not description:
        return source_defect("missing_problem", f"{problem_id or '<no id>'}: id and description are required")
    if not accepted_outputs_exactly(str(data.get("checker") or "")):
        return source_defect("needs_checker", f"{problem_id}: the release's checker accepts more than one output")
    cases = case_list(data.get("test_cases"))
    if not cases:
        return source_defect("missing_test_cases", f"{problem_id}: the release ships no 1x case")
    if any(not case["output"].strip() for case in cases):
        return source_defect("empty_expected_output", f"{problem_id}: a stored case has no expected output")
    reference = python_reference(data.get("correct_submissions"))
    if reference is None:
        return source_defect("no_python_reference", f"{problem_id}: the release verifies no Python 3 submission")
    title = str(data.get("title") or "").strip()
    instruction = f"{title}\n\n{description}".strip()
    return scored_task(
        row,
        events=(TextMessage(role="user", content=instruction),),
        instruction=CODE_INSTRUCTION,
        package=lcb_package(
            {"test_cases": cases, "reference_reply": f"```python\n{reference}\n```"},
            context,
        ),
        evidence={
            key: data[key]
            for key in ("source", "true_positive_rate", "true_negative_rate", "generator_cmd")
            if key in data
        },
    )


def license_receipt() -> LicenseReceipt:
    """The release's CC-BY-4.0 licence file and card declaration at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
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
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSE",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=["Attribution 4.0 International"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BYTEDANCE_SEED,
                upstream_dataset=DATASET,
                upstream_name="ByteDance-Seed Code-Contests-Plus",
                upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                subset=SUBSET,
                family="competitive-programming",
                build_path="Generated-and-validated cases with the release's own output checkers",
                tags=("rlvr", "single-turn", "license:cc-by-4.0", "gym/lcb"),
                license_receipt=license_receipt(),
                notes=(
                    f"The release's {EXPECTED_ROWS:,} problems at the {REPO} pin with its 1x case set, "
                    f"sampled to at most {MAX_CASES} evenly spaced cases per problem (the release averages "
                    "25). The release generated and validated those cases and ships a testlib checker per "
                    "problem; problems whose checker accepts a numeric "
                    "tolerance or several valid answers are rejected, because exact stdout comparison "
                    "cannot grade them, and so is a problem the release verifies no Python 3 submission "
                    "for. The reply is Python 3, scored by verifyit's LiveCodeBench mode, and that "
                    "verified release submission is each task's golden control."
                ),
            ),
            config=CurationRecipe(
                name="code-contests-plus",
                source=HfSource(REPO, REVISION, FILES, SourceFormat.PARQUET, read=read_problems),
                convert=convert_problem,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=CODE_CONTESTS_PLUS_RUBRIC,
                controls=LCB_CONTROLS,
                grader=GRADER_PACKAGES,
            ),
        )
    ]
