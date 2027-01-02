# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired task wrapper and judge grader for nvidia/Nemotron-Math-Proofs-v3-RL.

The upstream release embeds a NeMo Gym prover prompt that asks for an exceptionally
comprehensive solution plus a detailed self-evaluation and boxed self-score. Its own
grader strips the self-evaluation, caps the solution at 40,000 characters and the
self-evaluation at 20,000 characters, and sends the problem and solution to a
reference-free 0/0.5/1 proof-verifier judge.

The #155 conversion kept the upstream boilerplate as the solver prompt and copied
only the first 3,000 characters into the judge question. The boilerplate alone is
4,279 characters, so the judge never saw the problem statement. This module binds a
concise proof-only prompt and a checklist judge question containing the whole
problem, with enough judge completion budget for proof grading.

The pinned file also carries 58 problems that cannot be trained on as written: 35
statements are false, ill-defined, under-specified, or open, and 23 restate a statement
the module keeps. ``UNUSABLE_ROW_ORDINALS`` and ``DUPLICATE_ROW_ORDINALS`` name them by their row
ordinal in the pinned file, and conversion rejects those rows with a typed reason.
"""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.grader import verifyit_package
from taskcompendium.models import TaskSpec, VerifyitGrader
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.pipeline.sources import row_locator
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Nemotron-Math-Proofs-v3-RL"
REPO = "nvidia/Nemotron-Math-Proofs-v3-RL"
REVISION = "b42e1606f73a60afc1f53352ec1d2545ba8b492b"
ROWS = "data/train.jsonl"
README_SHA256 = "29245db44a4aa50dfae4b23cd02116232ae8d927c94165698e5d4fabbbf35300"
LICENSE_QUOTE = ("license:", "- cc-by-4.0")
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, None, None)
VERSION = "2026.12.31.1"
RESOLVED_AT = "2026-12-25T17:30:00+00:00"
NOTES = (
    "TRAIN proof tasks from the pinned nvidia/Nemotron-Math-Proofs-v3-RL card: the row's own problem "
    "statement replaces the upstream NeMo Gym boilerplate, so the solver prompt asks for one concise proof "
    "and the checklist judge reads the whole problem instead of the #155 pool's first 3,000 characters. "
    "No upstream self-evaluation or self-score is reproduced and no source answer is exposed. Conversion "
    "rejects the 58 pinned problems the #155 review found false, ill-defined or open as written (35) or "
    "near-duplicate of a kept statement (23)."
)

PROBLEM_SEPARATOR = "## Problem\n"
CONCISE_PROOF_INSTRUCTION = (
    "Give a rigorous, concise proof. Choose one promising approach and present the complete proof "
    "in the final answer."
)
PROOF_CRITERION = (
    "The response gives a mathematically valid, complete proof of the problem as stated, addressing "
    "every part of the problem without fatal errors or severe logical gaps."
)
JUDGE_MAX_COMPLETION_TOKENS = 16384
JUDGE_INCOMPLETE_RETRY_TOKENS = 32768


class ProblemDefect(StrEnum):
    """Why one pinned problem cannot be a training task."""

    # The statement is false, ill-defined, under-specified, or open as written.
    FALSE_ILL_DEFINED_OR_OPEN = "false_ill_defined_or_open_statement"
    # The statement repeats a kept one, up to notation and wording.
    DUPLICATE_STATEMENT = "duplicate_near_identical_statement"


UNUSABLE_ROW_ORDINALS: frozenset[int] = frozenset(
    {
        3,
        557,
        1444,
        1523,
        1723,
        2748,
        2973,
        3136,
        3476,
        3556,
        3596,
        3625,
        3710,
        3825,
        4084,
        4156,
        4594,
        4700,
        4933,
        4980,
        5402,
        5582,
        5780,
        5880,
        6469,
        6952,
        7248,
        7617,
        7714,
        7926,
        8017,
        8539,
        8612,
        9220,
        9308,
    }
)
"""Row ordinals in ``ROWS`` whose problem is false, ill-defined, under-specified, or open."""

DUPLICATE_ROW_ORDINALS: Mapping[int, int] = MappingProxyType(
    {
        54: 4186,
        363: 3224,
        3260: 2367,
        4929: 4461,
        5731: 4420,
        6126: 3109,
        6443: 3109,
        7027: 6992,
        7152: 1238,
        7280: 3617,
        7355: 1482,
        7423: 6428,
        7960: 2163,
        8310: 7782,
        8550: 5799,
        8605: 8576,
        8610: 1370,
        8672: 5042,
        8895: 2321,
        9197: 6035,
        9411: 1975,
        9445: 3109,
        9532: 7987,
    }
)
"""Row ordinal of each dropped near-duplicate, mapped to the statement it repeats."""

UNUSABLE_ROW_LOCATORS: frozenset[str] = frozenset(row_locator(ROWS, ordinal) for ordinal in UNUSABLE_ROW_ORDINALS)
"""The unusable ordinals as the row locators a ``RawRow`` carries."""

DUPLICATE_KEPT_LOCATORS: Mapping[str, str] = MappingProxyType(
    {row_locator(ROWS, dropped): row_locator(ROWS, kept) for dropped, kept in DUPLICATE_ROW_ORDINALS.items()}
)
"""Each dropped near-duplicate's locator, mapped to the locator of the statement it repeats."""


def dropped_row_rejection(row: RawRow) -> ImportRejection | None:
    """The typed rejection for a pinned row that cannot be trained on, or None."""
    locator = row.source.row
    if locator in UNUSABLE_ROW_LOCATORS:
        return source_defect(
            ProblemDefect.FALSE_ILL_DEFINED_OR_OPEN.value,
            f"The problem at {locator} is not true or well defined as written",
        )
    kept = DUPLICATE_KEPT_LOCATORS.get(locator)
    if kept is not None:
        return source_defect(
            ProblemDefect.DUPLICATE_STATEMENT.value,
            f"{locator} repeats the kept statement at {kept}",
        )
    return None


def extract_math_proof_problem(task: str) -> str:
    """Return the complete problem statement from an upstream prover prompt."""
    _, separator, problem = task.rpartition(PROBLEM_SEPARATOR)
    problem = problem.strip()
    if not separator or not problem:
        raise ValueError(f"Math-proof task has no nonempty {PROBLEM_SEPARATOR!r} statement")
    return problem


def math_proof_prompt_from_problem(problem: str) -> str:
    """Build the concise proof-only prompt around a problem statement."""
    return f"{CONCISE_PROOF_INSTRUCTION}\n\n{PROBLEM_SEPARATOR}{problem}"


def math_proof_prompt(task: str) -> str:
    """Build the concise proof-only prompt for an upstream task."""
    return math_proof_prompt_from_problem(extract_math_proof_problem(task))


def math_proof_judge(prompt: str) -> JudgeSpec:
    """The standard judge's checklist proof verdict over the whole prompt and problem."""
    return standard_judge(
        criteria=(PROOF_CRITERION,),
        question=prompt,
        max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=JUDGE_INCOMPLETE_RETRY_TOKENS,
    )


def math_proof_grader(prompt: str) -> VerifyitGrader:
    """The packaged proof judge, as a seed-task pool row's grader column carries it."""
    return verifyit_package(math_proof_judge(prompt)).grader


def repair_math_proof_task(task: str) -> tuple[str, VerifyitGrader]:
    """Return the repaired solver prompt and judge grader for an upstream task."""
    prompt = math_proof_prompt(task)
    return prompt, math_proof_grader(prompt)


def repair_math_proof_row(row: Mapping[str, str]) -> dict[str, str]:
    """Repair the TASK and GRADER columns of one seed-task pool row."""
    prompt, grader = repair_math_proof_task(row["TASK"])
    return {**row, "TASK": prompt, "GRADER": grader.model_dump_json()}


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    dropped = dropped_row_rejection(row)
    if dropped is not None:
        return dropped
    native = row.data
    problem = native.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        return source_defect("missing_problem", "The pinned row has no nonempty problem statement")
    prompt = math_proof_prompt_from_problem(problem.strip())
    task = answer_task(row, prompt=prompt, spec=math_proof_judge(prompt), evidence={"source_row": native})
    return task.model_copy(
        update={
            "tags": ("train", "math", "proof", "judge", "checklist"),
            "labels": {"source_id": SOURCE_ID, "uuid": str(native.get("uuid", ""))},
        }
    )


def license_receipt() -> LicenseReceipt:
    """The pinned upstream card's CC BY 4.0 data license."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=list(LICENSE_QUOTE),
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            origin=SourceOrigin.NVIDIA,
            upstream_dataset=DATASET,
            upstream_name=DATASET,
            build_path=VERSION,
            data_restriction=DataRestriction.OPEN,
            family="math-proof",
            task_format=TaskFormat.TASKCOMPENDIUM,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            license_receipt=license_receipt(),
            notes=NOTES,
        ),
        config=CurationRecipe(
            name="nemotron-math-proofs-v3-rl",
            source=HfSource(REPO, REVISION, (ROWS,), SourceFormat.JSONL),
            convert=convert,
            version=VERSION,
            intended_use=IntendedUse.TRAIN,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
