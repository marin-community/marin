# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""lm-provers/FineProofs-RL olympiad proof problems, graded by the standard checklist judge.

The release holds 5,227 olympiad problems (3,794 from AoPS, 1,433 from Olympiads) each with a
Gemini-3-Pro-authored marking rubric totalling 7 points and Qwen3-4B-Thinking rollout rewards kept
only as difficulty evidence. The pinned card body declares the Apache 2.0 license; the header
carries no license key, so the receipt quotes the pinned README's license section. Rubrics and
solutions are model-generated, which the receipt records.

The solver receives the problem and is asked for a complete proof. The private per-row rubric is
bound into the judge question; the standard checklist judge answers one full-credit criterion over
the whole rubric, giving a binary reward in place of the source's continuous 0-7 score. No
reference proof is shipped, so the source has no golden control, like the other judge-only
sources.
"""

from collections.abc import Mapping
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ControlSubmission, Controls, ImportRejection, IntendedUse, RawRow
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

DATASET = "FineProofs-RL"
REPO = "lm-provers/FineProofs-RL"
REVISION = "61c9ade2e04ab4ee7e257434e0826cb9b737f63e"
PARQUET_FILE = "data/train-00000-of-00001.parquet"
SOURCE_ID = source_identifier(SourceOrigin.LM_PROVERS, DATASET, None, None)
VERSION = "2027.01.01.1"
README_SHA256 = "992b83b8817b75f632a3e6e9e2f8dd71238b20e037ee5148e987ccdcef1607cf"
README_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
RESOLVED_AT = "2027-01-01T15:30:00+00:00"
JUDGE_MAX_COMPLETION_TOKENS = 16384
JUDGE_INCOMPLETE_RETRY_TOKENS = 32768

PROOF_INSTRUCTION = (
    "Give a rigorous, complete proof of the following problem. Present the complete proof in your final answer."
)
FULL_CREDIT_CRITERION = (
    "The candidate response gives a mathematically valid, complete proof of the problem as stated and earns "
    "the full credit of the source grading rubric above, with no zero-credit item and no unresolved deduction."
)

NOTES = (
    "TRAIN 5,227 olympiad proof problems from lm-provers/FineProofs-RL, each with its private 7-point "
    "marking rubric. The card body declares Apache 2.0 (the YAML header carries no license key); rubrics "
    "and solutions are model-generated (Gemini-3-Pro and DeepSeek-Math-V2), which the receipt records. "
    "The standard checklist judge scores one full-credit criterion over the problem and its rubric, so "
    "the source's continuous 0-7 rubric score becomes a binary reward and no reference proof or golden "
    "control exists. The Harbor repackaging in FineEnvs:fineproof-envs-train defers its rows on a host "
    "judge credential; this source grades the upstream RL release directly."
)

RUBRIC = """
Preserve the complete public problem statement. The marking rubric is the private grading contract;
the Qwen3-4B rollout scores and rewards are difficulty evidence, not answers.

Check that the rubric actually grades the stated problem and that the reference material does not
contradict the problem. Difficulty alone is not a quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """The pinned README's body Apache-2.0 release statement, with its model-generated outputs."""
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
                license_ids=["apache-2.0"],
                quoted_lines=["This dataset is released under the **Apache 2.0** license."],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def solver_prompt(problem: str) -> str:
    return f"{PROOF_INSTRUCTION}\n\n## Problem\n{problem}"


def judge_question(problem: str, rubrics: str) -> str:
    return f"## Problem\n{problem}\n\n## Source grading rubric\n{rubrics}"


def fineproof_judge(problem: str, rubrics: str) -> JudgeSpec:
    """The standard judge's full-credit checklist criterion over the problem and its rubric."""
    return standard_judge(
        rubric=RUBRIC_CHECKLIST,
        criteria=(FULL_CREDIT_CRITERION,),
        question=judge_question(problem, rubrics),
        max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=JUDGE_INCOMPLETE_RETRY_TOKENS,
        parse_attempts=2,
    )


def _evidence(data: Mapping[str, Any], source: str) -> dict[str, Any]:
    evidence: dict[str, Any] = {"source": source}
    for field in ("num_rewards", "reward_mean", "reward_std"):
        value = data.get(field)
        if isinstance(value, int | float) and not isinstance(value, bool):
            evidence[field] = value
    return evidence


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Bind the problem prompt and its private rubric judge as one proof task."""
    problem = row.data.get("problem")
    rubrics = row.data.get("rubrics")
    if not isinstance(problem, str) or not problem.strip():
        return source_defect("missing_problem", "problem must be a nonempty string")
    if not isinstance(rubrics, str) or not rubrics.strip():
        return source_defect("missing_rubric", "rubrics must be a nonempty string")
    problem = problem.strip()
    source = row.data.get("source")
    source_name = source if isinstance(source, str) else ""
    task = answer_task(
        row,
        prompt=solver_prompt(problem),
        spec=fineproof_judge(problem, rubrics.strip()),
        evidence=_evidence(row.data, source_name),
    )
    return task.model_copy(
        update={
            "tags": ("train", "math", "proof", "judge", "checklist"),
            "labels": {"source_id": SOURCE_ID, "source": source_name},
        }
    )


def negative_control(task: TaskSpec) -> ControlSubmission | None:
    """A plainly non-proof submission the checklist judge must score zero."""
    return answer_reply(task, "No proof is provided.")


CONTROLS = Controls(negative=negative_control)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.LM_PROVERS,
                upstream_dataset=DATASET,
                upstream_name=REPO,
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path=VERSION,
                family="math-proof",
                tags=("rlvr", "single-turn", "math", "proof", "judge", "license:apache-2.0"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="fineproofs-rl-judge",
                source=HfSource(REPO, REVISION, (PARQUET_FILE,), SourceFormat.PARQUET),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
            ),
        )
    ]
