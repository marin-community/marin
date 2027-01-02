# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1: native single-step SWE next-action trajectories.

The pinned NeMo Gym release holds 6,436 single-step action rows refactored from SWE-Gym and
R2E-Gym into ``responses_create_params`` and ``agent_ref`` records. Each row carries one
OpenHands-style conversation prefix with its advertised tools; the private ``expected_action`` is
the recorded teacher action for provenance. The native agent is
``single_step_tool_use_with_argument_comparison_swe``.

Each public conversation becomes a native-action task whose reply must be one advertised tool
call. A semantic judge grades that action against the public conversation and function schemas,
matching the existing SWE-pivot semantic action contract; the hidden legacy expected action is not
packaged as private grading state so equivalent valid next actions are not rejected by exact
argument matching.
"""

from __future__ import annotations

import json

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.convert.nemotron_ultra import blend_request, blend_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AnswerType, FinalAction, GraderMachine, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizedTask, RawRow
from verifyit.spec import RUBRIC_LABELS, JudgeSpec, StripReasoningBlocks

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import (
    STANDARD_JUDGE_MODEL,
    SWE_REPO_RUBRIC,
)
from experiments.post_training.task_curation.datasets.nemotron_ultra.graders import (
    TOOL_ACTION_CONTROLS,
    TOOL_ACTION_JUDGE_PROMPT,
    TOOL_ACTION_JUDGE_REASONING_EFFORT,
    TOOL_ACTION_JUDGE_RETRY_TOKENS,
    TOOL_ACTION_JUDGE_SYSTEM,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Nemotron-RL-Agentic-SWE-Pivot-v1"
REPO = "nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1"
REVISION = "c08303acb41ec81431cac9a6672782025324917f"
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, None, None)
VERSION = "2027.01.02.1"
README_SHA256 = "79351c12bf4b17e24b04de3d50c42aba5358a258e0344170fa32ff6c0d0e564a"
README_URL = huggingface_dataset_url(REPO, REVISION)
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
TRAIN_FILE = "train.jsonl"
AGENT = "single_step_tool_use_with_argument_comparison_swe"
JUDGE_REQUEST_TIMEOUT = 120.0

NOTES = (
    "TRAIN 6,436 native NeMo Gym single-step SWE next-action trajectories at c08303ac8a56, refactored "
    "from SWE-Gym and R2E-Gym. Each row keeps its public OpenHands conversation prefix and advertised "
    "tools; the reply is graded as one native assistant action by the semantic SWE-pivot judge over "
    "the public conversation and function schemas (the private expected_action remains provenance, not "
    "the grader's exact target). Card declares cc-by-4.0."
)


def license_receipt() -> LicenseReceipt:
    """CC-BY-4.0 on the pinned card for the SWE-Gym/R2E-Gym-derived trajectories."""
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
        bundled_third_party=True,
        model_generated_outputs=True,
    )


def semantic_action_judge(reference: str) -> JudgeSpec:
    """The semantic next-action judge over one public conversation and its tools."""
    return JudgeSpec(
        references=(reference,),
        rubric=RUBRIC_LABELS,
        transport_attempts=1,
        parse_attempts=1,
        system_prompt=TOOL_ACTION_JUDGE_SYSTEM,
        prompt_template=TOOL_ACTION_JUDGE_PROMPT,
        label_scores={"PASS": 1.0, "FAIL": 0.0},
        strip_reasoning_blocks=True,
        candidate_steps=(StripReasoningBlocks(),),
        label_scan="lines",
        reasoning_effort=TOOL_ACTION_JUDGE_REASONING_EFFORT,
        incomplete_retry_tokens=TOOL_ACTION_JUDGE_RETRY_TOKENS,
        request_timeout=JUDGE_REQUEST_TIMEOUT,
        model=STANDARD_JUDGE_MODEL,
    )


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    """Turn one native SWE-pivot row into a single native next-action task."""
    request = blend_request(row.data)
    if isinstance(request, ImportRejection):
        return request
    if request.agent != AGENT:
        return unsupported("unsupported_agent", f"Expected {AGENT}, got {request.agent}")
    if not request.tools:
        return unsupported("missing_tool_schema", "A native SWE-pivot row must advertise its function schemas")
    reference = json.dumps(
        {
            "conversation": [event.model_dump(mode="json") for event in request.context.events],
            "functions": [tool.model_dump(mode="json", exclude_none=True) for tool in request.tools],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    package = verifyit_package(
        semantic_action_judge(reference),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    normalized = blend_task(row, request, package, AnswerType.NATIVE_ACTION)
    instance_id = str((row.data.get("metadata") or {}).get("instance_id") or "")
    task = normalized.task.model_copy(
        update={
            "answer_format": FinalAction(max_calls=1),
            "tags": ("rlvr", "agentic", "multi-turn", "tool-use", "judge", "swe", "license:cc-by-4.0"),
            "labels": {
                **normalized.task.labels,
                "source_id": SOURCE_ID,
                "nemo_agent": AGENT,
                "instance_id": instance_id,
            },
        }
    )
    return NormalizedTask(task, normalized.changes)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset=DATASET,
                upstream_name="nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1",
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path="Native NeMo Gym single-step SWE action trajectories",
                family="swe-repo",
                task_format=TaskFormat.TASKCOMPENDIUM,
                tags=("rlvr", "agentic", "multi-turn", "tool-use", "judge", "swe", "license:cc-by-4.0"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="nemotron-agentic-swe-pivot-v1",
                source=HfSource(REPO, REVISION, (TRAIN_FILE,), SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=SWE_REPO_RUBRIC,
                controls=TOOL_ACTION_CONTROLS,
                grader=GRADER_PACKAGES,
            ),
        )
    ]
