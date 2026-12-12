# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read Dolci Precise IF prompts with the versioned Together reply judge.

The SFT export supplies no native scorer or executable constraint metadata. The
prompt-only MEDIUM contract was introduced in 645f5781a5. Its MiniMax model was
unavailable during qualification, so this version substitutes GLM while
preserving the rubric, candidate processing, sampling and request limits.
Scores need an agreement check before comparison with the original judge.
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

REPO = "allenai/Dolci-Think-SFT-Clean-v2"
REVISION = "b83abf4073b66569ba788ba25f4a092f9ad2a116"
SOURCE_ID = "AllenAI:Dolci-Think-SFT-Clean-v2/precise-if"
VERSION = "dolci-precise-if-together-glm-2026.12.12.1"
NATIVE_SUBSET = "Dolci Think Precise IF"
ORIGINAL_JUDGE_MODEL = "MiniMaxAI/MiniMax-M3-MXFP8"

JUDGE_SPEC = JudgeSpec(
    rubric=RUBRIC_CHECKLIST,
    criteria=(
        "The candidate answers the user's complete request substantively and accurately and satisfies every "
        "explicit content, language, formatting and counting constraint in the original user message. "
        "Do not infer missing requirements or relax conflicting instructions. If any required condition "
        "is unmet, score zero. Evaluate only the candidate's final answer.",
    ),
    context="conversation.json",
    question="Evaluate the candidate as the next assistant response to the original user message.",
    model="zai-org/GLM-5.3-Flash",
    exact_gate=False,
    sampling=JudgeSamplingParams(temperature=0.7),
    max_completion_tokens=2048,
    chat_template_kwargs={"thinking_mode": "adaptive"},
    request_timeout=300,
    transport_attempts=6,
    transport_budget=1800,
    parse_attempts=1,
    label_scan="whole",
    strip_reasoning_blocks=True,
    candidate_steps=(StripReasoningBlocks(),),
)


def selected(row: dict, context: ConversionContext) -> bool:
    return row.get("source") == NATIVE_SUBSET


def convert_precise_if(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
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
    substitution = {
        "identity": VERSION,
        "original_model": ORIGINAL_JUDGE_MODEL,
        "substitute_model": JUDGE_SPEC.model,
        "reason": "Together returned model_not_available for the original model during 2026-12-12 qualification.",
        "comparability": "Comparison with original-judge scores requires an agreement check.",
    }
    package = verifyit_package(
        JUDGE_SPEC,
        (
            inline_resource(
                "conversation.json", json.dumps([event.model_dump(mode="json") for event in events]).encode()
            ),
            inline_resource("source-row.json", json.dumps(native, ensure_ascii=False).encode()),
            inline_resource("judge-substitution.json", json.dumps(substitution).encode()),
        ),
    )
    task = conversation_task(row, events=events, package=package)
    return task.model_copy(
        update={
            "tags": ("train", "instruction-following", "prompt-only-judge"),
            "labels": {"source_id": SOURCE_ID, "native_id": native["id"], "judge_identity": VERSION},
        }
    )


def source(files: tuple[str, ...]) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.ALLENAI,
            upstream_dataset="Dolci-Think-SFT-Clean-v2",
            upstream_name="Dolci-Think-SFT-Clean-v2",
            subset="precise-if",
            build_path=VERSION,
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            family="instruction-following",
            notes=(
                f"Prompt-only MEDIUM judge: Together {JUDGE_SPEC.model} substitutes for {ORIGINAL_JUDGE_MODEL}. "
                "SFT replies remain private provenance. Original-judge comparisons require an agreement check."
            ),
        ),
        config=CurationRecipe(
            name="dolci-precise-if",
            source=HfSource(REPO, REVISION, files, SourceFormat.PARQUET, select=selected),
            convert=convert_precise_if,
            version=VERSION,
            intended_use=IntendedUse.TRAIN,
        ),
        pipeline=process_rows,
    )
