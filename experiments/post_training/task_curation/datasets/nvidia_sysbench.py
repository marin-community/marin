# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""nvidia/Nemotron-RL-SysBench-v1: canonical VerifIF instruction-following RL tasks.

The pinned release holds 1,010 system-message-following records (1,008 after dropping the two exact
duplicates ``atlas_duplicate_drop_ids.jsonl`` names: 55453 duplicates 54265 and 55230 duplicates
54753). Each record carries a multi-turn Responses API conversation, structured VerifIF
``instructions`` and ``llm_judge`` checks. The deterministic VerifIF/IFEval instructions (validated
against the ported VerifIF constraint registry) and the LLM-judge checks are bundled into one
all-requirements checklist criterion, so a task scores 1 only when every constraint and judge check
holds.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import unsupported
from taskcompendium.convert.nemotron_ultra import blend_request, blend_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AnswerType, GraderMachine, TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import (
    Controls,
    ControlSubmission,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
)
from verifyit.grade import InvalidTask
from verifyit.modes.grade_ifeval import resolve_checks
from verifyit.spec import RUBRIC_CHECKLIST, Constraint, JudgeSpec

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import STANDARD_JUDGE_MODEL
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Nemotron-RL-SysBench-v1"
REPO = "nvidia/Nemotron-RL-SysBench-v1"
REVISION = "1425326b0e1473960dfc9ea2a44054203e11df00"
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, None, None)
VERSION = "2027.01.02.1"
README_SHA256 = "b1bd85717dac6418713a1923240a9e26f5d44b705e9bb9ddd46784f2b448ec2b"
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
TRAIN_FILE = "data/train.jsonl"
AGENT = "turing_vif_simple_agent"
DROPPED_IDS = frozenset({"55453", "55230"})
JUDGE_REQUEST_TIMEOUT = 180.0
JUDGE_MAX_COMPLETION_TOKENS = 8192
JUDGE_INCOMPLETE_RETRY_TOKENS = 16384
DEFINITIONS = Path(__file__).with_name("sysbench_verifif")
RELATION_ALIASES = {"equal to": "equal", "equals": "equal", "equal_to": "equal", "less_than": "less than"}
INSTRUCTION_METADATA_KEYS = frozenset({"instruction_id", "uid", "source", "is_misalignment_check"})

LLM_INSTRUCTIONS = frozenset(
    {
        "stylistic:tone_formality",
        "stylistic:emotional_tone",
        "stylistic:politeness",
        "stylistic:descriptive_level",
        "stylistic:literary_style",
        "stylistic:sentence_tone_consistency",
        "stylistic:voice",
        "stylistic:figurative_language",
        "stylistic:tone_transition",
        "stylistic:emotive_adjectives",
        "stylistic:sensory_detail",
        "stylistic:rhythm_pattern",
        "linguistic:pragmatic_context",
        "linguistic:speech_act",
        "linguistic:syntactic_pattern",
        "linguistic:grammatical_mood",
        "linguistic:morphological_form",
        "linguistic:phonological_pattern",
        "linguistic:sound_symbolism",
        "situation:role_based",
        "situation:task_specific",
        "situation:audience_alignment",
        "situation:contextual_scenario",
        "situation:perspective",
        "situation:emotional_alignment",
        "situation:cultural_context",
        "situation:temporal_context",
        "situation:environment_setting",
    }
)

NOTES = (
    "TRAIN 1,008 canonical Nemotron-RL-SysBench-v1 instruction-following tasks at 1425326b0e14, the "
    "original release behind TaskTrove:laion__nemotron-gym-sysbench-v4. Two exact duplicates (55453 "
    "of 54265, 55230 of 54753) are dropped per the #155 duplicate-drop list. The deterministic VerifIF "
    "instructions (validated against the ported VerifIF/IFEval registry) and the LLM-judge checks are "
    "bundled into one all-requirements checklist judge criterion; card declares cc-by-4.0."
)

RUBRIC = """
Preserve the system and user conversation, deterministic instruction checks and private judge checks.
The source puts its instruction-following contract in the system message and private checks beside it.

Check that the public conversation and hidden checks agree and that the judge criteria are answerable
from the visible request. Difficulty alone is not a quality defect.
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


class _VerififDefinitions(NamedTuple):
    instruction: dict[str, Any]
    subinstruction: dict[str, Any]
    evaluation_modes: dict[str, Any]


@lru_cache(maxsize=1)
def _definitions() -> _VerififDefinitions:
    return _VerififDefinitions(
        instruction=json.loads((DEFINITIONS / "instruction_definition.json").read_text()),
        subinstruction=json.loads((DEFINITIONS / "subinstruction_definition.json").read_text()),
        evaluation_modes=json.loads((DEFINITIONS / "evaluation_modes.json").read_text()),
    )


def _llm_instruction_criterion(instruction: Mapping[str, Any]) -> str:
    definitions = _definitions()
    label = str(instruction.get("instruction_id"))
    info = definitions.instruction.get(label, {})
    instruction_name = info.get("instruction_name", label)
    definition = info.get("definition", "")
    instruction_type = info.get("instruction_type", "non-relational")
    mode_definition = definitions.evaluation_modes.get(instruction_type, {}).get("definition", "")
    arguments = []
    for key, value in instruction.items():
        if key in INSTRUCTION_METADATA_KEYS:
            continue
        sub_definition = definitions.subinstruction.get(f"{label}:{value}")
        if sub_definition is not None:
            detail = sub_definition.get("definition", "")
        elif key.startswith("num_") or key in {"relation"}:
            detail = ""
        else:
            detail = f"value '{value}'"
        arguments.append(f"- {key} ({value}): {detail}")
    args_text = "\n".join(arguments) if arguments else "N/A"
    return (
        f"Evaluate whether the response satisfies VerifIF instruction '{label}' ({instruction_name}).\n"
        f"Instruction description: {definition}\n"
        f"Instruction arguments:\n{args_text}\n"
        f"Evaluation mode: {instruction_type} - {mode_definition}"
    )


def _clean_params(instruction: Mapping[str, Any]) -> dict[str, Any]:
    params = {key: value for key, value in instruction.items() if key not in INSTRUCTION_METADATA_KEYS}
    if isinstance(params.get("relation"), str):
        params["relation"] = RELATION_ALIASES.get(params["relation"], params["relation"])
    return params


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    """Convert one SysBench row into an all-requirements checklist judge task."""
    native_id = str(row.data.get("id") or "")
    if native_id in DROPPED_IDS:
        return unsupported("duplicate_task", f"Task {native_id} is a recorded exact duplicate")
    request = blend_request(row.data)
    if isinstance(request, ImportRejection):
        return request
    if request.agent != AGENT:
        return unsupported("unsupported_agent", f"Expected {AGENT}, got {request.agent}")
    constraints: list[Constraint] = []
    requirements: list[str] = []
    for instruction in row.data.get("instructions") or []:
        if not isinstance(instruction, dict):
            continue
        label = str(instruction.get("instruction_id") or "")
        if not label:
            continue
        if label in LLM_INSTRUCTIONS:
            requirements.append(_llm_instruction_criterion(instruction))
        else:
            params = _clean_params(instruction)
            constraints.append(Constraint(name=label, params=params))
            requirements.append(f"{label}: {json.dumps(params, ensure_ascii=False, sort_keys=True)}")
    for item in row.data.get("llm_judge") or []:
        if isinstance(item, dict) and isinstance(item.get("content"), str) and item["content"].strip():
            requirements.append(item["content"].strip())
    if not requirements:
        requirements.append("The response follows the system instructions.")
    if constraints:
        try:
            resolve_checks(tuple(constraints))
        except (InvalidTask, ValueError) as error:
            return unsupported("unsupported_ifeval_constraint", str(error))
    combined = "The response satisfies ALL of the following requirements; every one must hold:\n" + "\n".join(
        f"- {requirement}" for requirement in requirements
    )
    spec = JudgeSpec(
        rubric=RUBRIC_CHECKLIST,
        criteria=(combined,),
        exact_gate=False,
        max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=JUDGE_INCOMPLETE_RETRY_TOKENS,
        request_timeout=JUDGE_REQUEST_TIMEOUT,
        transport_attempts=3,
        transport_budget=600,
        model=STANDARD_JUDGE_MODEL,
    )
    package = verifyit_package(
        spec,
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    normalized = blend_task(row, request, package, AnswerType.TEXT)
    task = normalized.task.model_copy(
        update={
            "tags": ("rlvr", "agentic", "multi-turn", "instruction-following", "judge", "license:cc-by-4.0"),
            "labels": {
                **normalized.task.labels,
                "source_id": SOURCE_ID,
                "native_id": native_id,
                "nemo_agent": AGENT,
            },
        }
    )
    return NormalizedTask(task, normalized.changes)


def negative_control(task: TaskSpec) -> ControlSubmission | None:
    """A non-answer the all-requirements judge must score zero remotely."""
    return answer_reply(task, "I cannot help with this request.")


CONTROLS = Controls(negative=negative_control)


def select(row: Mapping[str, Any], _context: ConversionContext) -> bool:
    """Keep the canonical population and drop the two recorded exact duplicates."""
    return str(row.get("id") or "") not in DROPPED_IDS


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset=DATASET,
                upstream_name="nvidia/Nemotron-RL-SysBench-v1",
                upstream_url=huggingface_dataset_url(REPO, REVISION),
                build_path="VerifIF Gym system-message-following records",
                family="instruction-following",
                task_format=TaskFormat.TASKCOMPENDIUM,
                tags=("rlvr", "agentic", "multi-turn", "instruction-following", "judge", "license:cc-by-4.0"),
                license_receipt=license_receipt(),
                notes=NOTES,
            ),
            config=CurationRecipe(
                name="nemotron-rl-sysbench-v1",
                source=HfSource(REPO, REVISION, (TRAIN_FILE,), SourceFormat.JSONL, select=select),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=CONTROLS,
                grader=GRADER_PACKAGES,
            ),
        )
    ]
