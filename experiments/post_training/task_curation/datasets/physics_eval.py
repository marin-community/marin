# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""IUTVanguard/PhysicsEval physics problems, graded by the standard reference judge.

PhysicsEval holds 19,609 physics problems (17,647 train / 1,962 test) crawled from 20 university
physics textbooks and verified educational sites. Each row carries the original problem, a
simplified paraphrase, an elaborated worked solution, per-step metadata and a list of final
answers in brief. The pinned card declares ``license: cc-by-sa-4.0``.

The train split is the declared RL training population; the held-out test split is not read, so
evaluation on PhysicsEval's own test split stays clean. The grader is the standard judge's
reference rubric over the problem and every nonempty brief answer, without the exact gate because
the answers are free-text sentences; its golden control submits the row's first brief answer.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.models import TaskSpec, verifyit_spec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ControlSubmission, Controls, ImportRejection, IntendedUse, RawRow
from verifyit.spec import RUBRIC_REFERENCE, JudgeSamplingParams, JudgeSpec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

DATASET = "PhysicsEval"
REPO = "IUTVanguard/PhysicsEval"
REVISION = "de38cf20db6c4c4c6476497a3de3d8f39efe13ad"
TRAIN_FILE = "train.json"
TEST_FILE = "test.json"
SOURCE_ID = source_identifier(SourceOrigin.IUT_VANGUARD, DATASET, None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "cf43791ede2f43ccabe7bea45fbc686417c1d80108a311820eff80e9a48c3b1b"
README_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
RESOLVED_AT = "2027-01-01T15:30:00+00:00"
REFERENCE_JUDGE_COMPLETION_TOKENS = 8192
REFERENCE_JUDGE_RETRY_TOKENS = 16384

NOTES = (
    "TRAIN split of IUTVanguard/PhysicsEval: 17,647 physics problems with the original statement, "
    "category, difficulty and final_answers_in_brief list; the 1,962-row held-out test split is not "
    "read. Card declares cc-by-sa-4.0. The standard reference judge compares the reply with the row's "
    "brief answers without the exact gate; its golden control submits the first brief answer."
)

RUBRIC = """
Preserve the public physics problem, its units and the requested answer form; the brief final answers
are the reference, not a preferred phrasing. A reference that names a value in words or symbols is
still one answer; check that it answers what was asked.

Difficulty is not a defect. A reference that contradicts the question is a concrete mismatch.
"""


def license_receipt() -> LicenseReceipt:
    """The pinned card's CC BY-SA 4.0 data license."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=README_URL,
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-sa-4.0"],
                quoted_lines=["license: cc-by-sa-4.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def brief_answers(value: Any) -> tuple[str, ...]:
    """The row's nonempty brief answers, in source order."""
    if not isinstance(value, list):
        return ()
    return tuple(answer.strip() for answer in value if isinstance(answer, str) and answer.strip())


def reference_judge(problem: str, references: Sequence[str]) -> JudgeSpec:
    """The standard judge's reference verdict over the problem and all of its brief answers."""
    combined = "\n".join(str(reference).strip() for reference in references if str(reference).strip())
    return standard_judge(
        rubric=RUBRIC_REFERENCE,
        question=problem,
        references=(combined,),
        exact_gate=False,
        sampling=JudgeSamplingParams(temperature=0.0),
        max_completion_tokens=REFERENCE_JUDGE_COMPLETION_TOKENS,
        incomplete_retry_tokens=REFERENCE_JUDGE_RETRY_TOKENS,
    )


def golden_control(task: TaskSpec) -> ControlSubmission | None:
    """Submit every stored brief answer so multi-part golden controls are complete."""
    spec = verifyit_spec(task.grader)
    if isinstance(spec, JudgeSpec) and spec.references:
        return answer_reply(task, "\n".join(spec.references))
    return None


def negative_control(task: TaskSpec) -> ControlSubmission | None:
    """A plainly wrong answer the reference judge must score zero."""
    return answer_reply(task, "The answer is purple elephants.")


CONTROLS = Controls(golden=golden_control, negative=negative_control)


def _evidence(data: Mapping[str, Any]) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    for field in ("Problem_ID", "category", "problem_difficulty", "steps", "source", "soft_labels"):
        value = data.get(field)
        if isinstance(value, str | int | float | bool | list):
            evidence[field] = value
    return evidence


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Grade the row's brief answers against the reply to its original problem statement."""
    problem = row.data.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        return source_defect("missing_problem", "problem must be a nonempty string")
    answers = brief_answers(row.data.get("final_answers_in_brief"))
    if not answers:
        return source_defect("missing_reference", "final_answers_in_brief must hold a nonempty string answer")
    problem = problem.strip()
    task = answer_task(
        row,
        prompt=problem,
        spec=reference_judge(problem, answers),
        evidence=_evidence(row.data),
    )
    return task.model_copy(
        update={
            "tags": ("train", "science", "physics", "judge"),
            "labels": {"source_id": SOURCE_ID, "Problem_ID": str(row.data.get("Problem_ID") or "")},
        }
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.IUT_VANGUARD,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path=VERSION,
                family="physics-qa",
                tags=("rlvr", "single-turn", "science", "physics", "judge", "license:cc-by-sa-4.0"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="physics-eval-judge",
                source=HfSource(REPO, REVISION, (TRAIN_FILE,), SourceFormat.JSON),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
            ),
        )
    ]
