# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""nvidia/Nemotron-Science-v1: synthetic science MCQA and chemistry reasoning tasks.

The pinned release holds 226,334 synthetic science rows in two JSONL files: 174,155 MCQA rows
(``data/MCQ.jsonl``, questions with labeled options and a reference answer letter in the
assistant message) and 52,179 chemistry RQA rows (``data/RQA.jsonl``, problems whose assistant
reference ends in a ``\\boxed{...}`` answer). Both subsets share the pinned card's CC-BY-4.0 grant.

MCQA rows are graded by verifyit's option-letter comparator; RQA rows by the standard reference
judge over the extracted boxed answer. The generated assistant reasoning traces are private
reference material and never enter the public solver context.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, mcq_task, source_defect
from taskcompendium.models import TaskSpec, verifyit_spec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ControlSubmission, ImportRejection, IntendedUse, RawRow
from verifyit.modes.extract import extract_boxed
from verifyit.spec import RUBRIC_REFERENCE, JudgeSamplingParams, JudgeSpec, McqSpec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Nemotron-Science-v1"
REPO = "nvidia/Nemotron-Science-v1"
REVISION = "8c656d058a5646c5a9af8c1902e645d0fc087eef"
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, None, None)
VERSION = "2027.01.02.1"
README_SHA256 = "90873909968f328f17283957ac74b6e5dee7cd680150e505c4b57f228a2a960b"
README_URL = huggingface_dataset_url(REPO, REVISION)
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
MCQ_FILE = "data/MCQ.jsonl"
RQA_FILE = "data/RQA.jsonl"
JUDGE_MAX_COMPLETION_TOKENS = 4096
JUDGE_INCOMPLETE_RETRY_TOKENS = 8192

OPTION_LABEL = re.compile(r"(?m)^\s*([A-Z])[.)]\s")
FINAL_LINE_LETTER = re.compile(r"^[\s*_$(\[]*([A-Za-z])[\s*_$)\].]*$")
MARKUP = r"(?:\s|\*|_|\u202f)*"
LETTER = r"[\(\[]*([A-Z])[\)\]]*"
ANSWER_PATTERNS = (
    re.compile(rf"The Best Answer is{MARKUP}{LETTER}", re.IGNORECASE),
    re.compile(rf"Best Answer\s*(?:is|:){MARKUP}{LETTER}", re.IGNORECASE),
    re.compile(rf"(?:The\s+)?Final Answer\s*(?:is|:){MARKUP}{LETTER}", re.IGNORECASE),
    re.compile(rf"(?:The\s+)?(?:Correct\s+)?Answer\s*(?:is|:){MARKUP}{LETTER}", re.IGNORECASE),
    re.compile(rf"Correct\s+(?:Answer|Option|Choice)\s*(?:is|:){MARKUP}{LETTER}", re.IGNORECASE),
    re.compile(rf"\bOption\s+{MARKUP}{LETTER}", re.IGNORECASE),
)

NOTES = (
    "TRAIN Nemotron-Science-v1 at 8c656d058a56: 174,155 synthetic MCQA rows (data/MCQ.jsonl) and "
    "52,179 synthetic chemistry RQA rows (data/RQA.jsonl). Each row's public user prompt is kept; "
    "generated assistant reasoning stays private. MCQA rows use verifyit's option-letter comparator "
    "on the reference letter; RQA rows use the standard reference judge over the reference's last "
    "boxed answer. Card declares cc-by-4.0."
)

RUBRIC = """
Preserve the public science question and its options or boxed-answer request; the assistant reference
and its reasoning are private grading material and never shown to the solver.

Check that the public question is self-contained and the reference answer matches it. Difficulty
alone is not a quality defect.
"""


def license_receipt() -> LicenseReceipt:
    """CC-BY-4.0 on the pinned card."""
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
                quoted_lines=["license: cc-by-4.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def option_count(prompt: str) -> int:
    """Number of contiguous labeled options (A, B, C, ...) in the public prompt, or zero."""
    labels = sorted(set(OPTION_LABEL.findall(prompt)))
    if not labels:
        return 0
    expected = list(string.ascii_uppercase[: len(labels)])
    return len(labels) if labels == expected else 0


def mcq_reference_letter(assistant: str) -> str | None:
    """The reference option letter in an assistant message, or None when none is stated."""
    boxed = extract_boxed(assistant)
    if boxed:
        match = re.search(r"\b([A-Z])\b", boxed.upper())
        if match:
            return match.group(1)
    for pattern in ANSWER_PATTERNS:
        matches = pattern.findall(assistant)
        if matches:
            letter = matches[-1].upper()
            if len(letter) == 1 and "A" <= letter <= "Z":
                return letter
    for line in reversed(assistant.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        match = FINAL_LINE_LETTER.fullmatch(stripped)
        if match:
            letter = match.group(1).upper()
            if "A" <= letter <= "J":
                return letter
        break
    return None


def _events(data: Mapping[str, Any]) -> tuple[str, str] | None:
    messages = data.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    user, assistant = messages[0], messages[-1]
    if not isinstance(user, dict) or not isinstance(assistant, dict):
        return None
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        return None
    prompt, reply = user.get("content"), assistant.get("content")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(reply, str) or not reply.strip():
        return None
    return prompt, reply


def _evidence(data: Mapping[str, Any], split: str) -> dict[str, Any]:
    evidence: dict[str, Any] = {"split": split}
    for field in ("uuid", "license", "used_in"):
        value = data.get(field)
        if isinstance(value, str | list):
            evidence[field] = value
    return evidence


def _row_split(row: RawRow, prompt: str, assistant: str) -> str:
    """Name the subset for a row; Atlas v2 rows carry only an integer locator, so infer from content."""
    source_file = row.source.row.split(":", 1)[0]
    if source_file == MCQ_FILE:
        return "MCQ"
    if source_file == RQA_FILE:
        return "RQA"
    if option_count(prompt) > 0 or mcq_reference_letter(assistant) is not None:
        return "MCQ"
    return "RQA"


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Convert one MCQA or RQA row into a single-turn science task."""
    events = _events(row.data)
    if events is None:
        return source_defect("invalid_messages", "Expected one user message and one assistant message with text")
    prompt, assistant = events
    uuid = str(row.data.get("uuid") or "")
    split = _row_split(row, prompt, assistant)
    if split == "MCQ":
        options = option_count(prompt)
        letter = mcq_reference_letter(assistant)
        if options == 0:
            return source_defect("missing_options", "MCQA prompt has no contiguous labeled options")
        if letter is None:
            return source_defect("missing_reference", "MCQA assistant message states no reference option letter")
        task = mcq_task(row, prompt=prompt, answer=letter, options=options, evidence=_evidence(row.data, "MCQ"))
        if isinstance(task, ImportRejection):
            return task
        return task.model_copy(
            update={
                "tags": ("rlvr", "single-turn", "science", "mcqa", "license:cc-by-4.0"),
                "labels": {"source_id": SOURCE_ID, "split": "MCQ", "uuid": uuid},
            }
        )
    boxed = extract_boxed(assistant)
    if boxed is None or not boxed.strip():
        return source_defect("missing_boxed_answer", "RQA assistant reference has no boxed answer")
    spec = standard_judge(
        rubric=RUBRIC_REFERENCE,
        question=prompt,
        references=(boxed.strip(),),
        exact_gate=False,
        sampling=JudgeSamplingParams(temperature=0.0),
        max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=JUDGE_INCOMPLETE_RETRY_TOKENS,
    )
    task = answer_task(row, prompt=prompt, spec=spec, evidence=_evidence(row.data, "RQA"))
    return task.model_copy(
        update={
            "tags": ("rlvr", "single-turn", "science", "chemistry", "judge", "license:cc-by-4.0"),
            "labels": {"source_id": SOURCE_ID, "split": "RQA", "uuid": uuid},
        }
    )


def golden_control(task: TaskSpec) -> ControlSubmission | None:
    """Submit the reference letter for MCQA or the boxed reference answer for RQA."""
    spec = verifyit_spec(task.grader)
    if isinstance(spec, McqSpec):
        return answer_reply(task, spec.expected)
    if isinstance(spec, JudgeSpec) and spec.references:
        return answer_reply(task, spec.references[0])
    return None


def negative_control(task: TaskSpec) -> ControlSubmission | None:
    """A non-answer that both the option comparator and the reference judge must score zero."""
    return answer_reply(task, "This response intentionally does not answer the question.")


CONTROLS = Controls(golden=golden_control, negative=negative_control)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset=DATASET,
                upstream_name="nvidia/Nemotron-Science-v1",
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path="Synthetic science MCQA and chemistry RQA JSONL",
                family="science",
                task_format=TaskFormat.TASKCOMPENDIUM,
                tags=("rlvr", "single-turn", "science", "mcqa", "chemistry", "judge", "license:cc-by-4.0"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="nemotron-science-v1",
                source=HfSource(REPO, REVISION, (MCQ_FILE, RQA_FILE), SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
            ),
        )
    ]
