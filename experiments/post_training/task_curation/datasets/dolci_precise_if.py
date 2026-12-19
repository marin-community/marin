# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read Dolci Precise IF prompts with the versioned Together reply judge.

The SFT export supplies no native scorer or executable constraint metadata. The
prompt-only MEDIUM contract was introduced in 645f5781a5. Its MiniMax model was
unavailable during qualification, so this version substitutes GLM while
preserving the rubric and candidate processing. GLM cannot disable reasoning, so
the contract declares the bounded ``high`` effort GLM met the score format under
and a larger completion budget with a truncated-reply retry; verifyit adds one
format-recovery request before the grade fails closed. Scores need an agreement
check before comparison with the original judge.
"""

import json

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSamplingParams, JudgeSpec, StripReasoningBlocks

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET_NAME = "Dolci-Think-SFT-Clean-v2"
REPO = f"allenai/{DATASET_NAME}"
REVISION = "b83abf4073b66569ba788ba25f4a092f9ad2a116"
VERSION = "dolci-precise-if-together-glm-2026.12.19.1"
NATIVE_SUBSET = "Dolci Think Precise IF"
ORIGINAL_JUDGE_MODEL = "MiniMaxAI/MiniMax-M3-MXFP8"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
CONVERSATION_FILE = "conversation.json"
_SOURCE_INFO = SourceInfo(
    origin=SourceOrigin.ALLENAI,
    upstream_dataset=DATASET_NAME,
    upstream_name=DATASET_NAME,
    subset="precise-if",
    build_path=VERSION,
    data_restriction=DataRestriction.OPEN,
    task_format=TaskFormat.TASKCOMPENDIUM,
    family="instruction-following",
    notes=(
        f"Prompt-only MEDIUM judge: Together {JUDGE_MODEL} substitutes for {ORIGINAL_JUDGE_MODEL}. "
        f"GLM cannot disable reasoning, so the judge declares reasoning_effort=high, an 8,192-token budget "
        "with a 16,384-token truncation retry and two parse attempts. SFT replies remain private provenance. "
        "Original-judge comparisons require an agreement check."
    ),
)


def reply_judge_spec() -> JudgeSpec:
    """Construct the released reply contract with the qualified model substitution."""
    return JudgeSpec(
        rubric=RUBRIC_CHECKLIST,
        criteria=(
            "The candidate answers the user's complete request substantively and accurately and satisfies every "
            "explicit content, language, formatting and counting constraint in the original user message. "
            "Do not infer missing requirements or relax conflicting instructions. If any required condition "
            "is unmet, score zero. Evaluate only the candidate's final answer.",
        ),
        context=CONVERSATION_FILE,
        question="Evaluate the candidate as the next assistant response to the original user message.",
        model=JUDGE_MODEL,
        exact_gate=False,
        sampling=JudgeSamplingParams(temperature=0.7),
        max_completion_tokens=8192,
        incomplete_retry_tokens=16384,
        reasoning_effort="high",
        chat_template_kwargs={"thinking_mode": "adaptive"},
        request_timeout=300,
        transport_attempts=6,
        transport_budget=1800,
        parse_attempts=2,
        label_scan="whole",
        strip_reasoning_blocks=True,
        candidate_steps=(StripReasoningBlocks(),),
    )


def selected(row: dict, _context: ConversionContext) -> bool:
    return row.get("source") == NATIVE_SUBSET


def convert_precise_if(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    native = dict(row.data)
    messages = native.get("messages")
    if (
        native.get("source") != NATIVE_SUBSET
        or not isinstance(native.get("id"), str)
        or not isinstance(messages, list)
        or len(messages) != 2
        or any(not isinstance(message, dict) for message in messages)
        or [message.get("role") for message in messages] != ["user", "assistant"]
        or any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages)
    ):
        return source_defect(
            "invalid_precise_if_conversation", "Expected a Precise IF user/assistant pair with native ID"
        )
    events = (TextMessage(role="user", content=messages[0]["content"]),)
    spec = reply_judge_spec()
    substitution = {
        "identity": VERSION,
        "original_model": ORIGINAL_JUDGE_MODEL,
        "substitute_model": spec.model,
        "reason": "Together returned model_not_available for the original model during 2026-12-12 qualification.",
        "comparability": "Comparison with original-judge scores requires an agreement check.",
    }
    package = verifyit_package(
        spec,
        (inline_resource(CONVERSATION_FILE, json.dumps([event.model_dump(mode="json") for event in events]).encode()),),
    )
    task = conversation_task(
        row,
        events=events,
        package=package,
        evidence={"source_row": native, "judge_substitution": substitution},
    )
    return task.model_copy(
        update={
            "tags": ("train", _SOURCE_INFO.family, "prompt-only-judge"),
            "labels": {"source_id": _SOURCE_INFO.id, "native_id": native["id"], "judge_identity": VERSION},
        }
    )


def source(files: tuple[str, ...]) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=_SOURCE_INFO,
        config=CurationRecipe(
            name="dolci-precise-if",
            source=HfSource(REPO, REVISION, files, SourceFormat.PARQUET, select=selected),
            convert=convert_precise_if,
            version=VERSION,
            intended_use=IntendedUse.TRAIN,
        ),
        pipeline=process_rows,
    )
