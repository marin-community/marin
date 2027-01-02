# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired TaskSpec conversion for nvidia/Nemotron-RL-SysBench-v1.

Each pinned row is a multi-turn instruction-following conversation graded by VerifIF deterministic
constraints plus an LLM checklist judge. The #155 pool conversion dropped the upstream
``responses_create_params`` messages and copied the constraint parameters verbatim, so headings,
bullet relations, and other relation-bearing checks failed compliant responses. This declaration
keeps the cached upstream messages, normalizes every VerifIF relation alias to the IFEval relation
vocabulary, records the two exact-duplicate prompt drops, and gives the checklist judge enough
completion budget for incomplete retries.
"""

import json
from pathlib import Path
from typing import Any

from finestore.rl.curation import OracleValidation, huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_defect
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    ResourceGroups,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from verifyit.spec import RUBRIC_CHECKLIST, Constraint, JudgeSamplingParams

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

DATASET = "Nemotron-RL-SysBench-v1"
REPO = "nvidia/Nemotron-RL-SysBench-v1"
REVISION = "1425326b0e1473960dfc9ea2a44054203e11df00"
ROWS = "data/train.jsonl"
README_SHA256 = "b1bd85717dac6418713a1923240a9e26f5d44b705e9bb9ddd46784f2b448ec2b"
LICENSE_QUOTE = ("license: cc-by-4.0", "- License: cc-by-4.0")
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, None, None)
VERSION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T16:00:00+00:00"
NOTES = (
    "TRAIN Nemotron-RL-SysBench-v1 system-message-following conversations with their cached upstream messages, "
    "VerifIF deterministic constraints, and checklist judge criteria. VerifIF relation aliases are normalized "
    "to the IFEval vocabulary before building constraints, and the two exact-duplicate prompts (55453 and "
    "55230) are dropped with a typed source defect. The checklist judge uses 8192 max completion tokens and "
    "16384 incomplete-retry tokens. License: cc-by-4.0."
)

IMAGE_LITMUS = (
    "cr.hf.co/open-athena/seedtasks-envs@sha256:1250ffd9bb5121f91a80210430c4aa279bdd0c5d30405f598ab9d2cc4b795de7"
)
SYSBENCH_RELATION_ALIASES = {"equal to": "equal", "less_than": "less than"}
"""VerifIF relation spellings mapped to the IFEval relation vocabulary."""

SYSBENCH_DUPLICATE_DROPS = {"55453": "54265", "55230": "54753"}
"""Exact-duplicate upstream task ids to the retained representative, from the #155 all-fail QC."""
JUDGE_MAX_COMPLETION_TOKENS = 8192
JUDGE_INCOMPLETE_RETRY_TOKENS = 16384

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

_ASSETS = Path(__file__).resolve().parent / "verifif"
_INST_DEF: dict[str, dict[str, str]] = json.loads((_ASSETS / "instruction_definition.json").read_text())
_SUBINST_DEF: dict[str, dict[str, str]] = json.loads((_ASSETS / "subinstruction_definition.json").read_text())
_EVAL_MODES: dict[str, dict[str, str]] = json.loads((_ASSETS / "evaluation_modes.json").read_text())


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False)


def _message_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("type") in {"text", "input_text", "output_text"}
        ).strip()
    return _stringify(content)


def _text_events(messages: list[dict[str, Any]]) -> tuple[TextMessage, ...]:
    events = []
    for message in messages:
        role = str(message.get("role") or "user")
        if role not in {"system", "developer", "user", "assistant"}:
            role = "user"
        content = _message_content(message)
        if content:
            events.append(TextMessage(role=role, content=content))
    return tuple(events)


def _llm_instruction_criterion(instruction: dict[str, Any]) -> str:
    label = str(instruction.get("instruction_id"))
    info = _INST_DEF.get(label, {})
    instruction_name = info.get("instruction_name", label)
    definition = info.get("definition", "")
    instruction_type = info.get("instruction_type", "non-relational")
    mode_definition = _EVAL_MODES.get(instruction_type, {}).get("definition", "")
    arguments = []
    for key, value in instruction.items():
        if key in {"instruction_id", "uid", "source", "is_misalignment_check"}:
            continue
        sub_definition = _SUBINST_DEF.get(f"{label}:{value}")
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


def _sysbench_constraint(label: str, params: dict[str, Any]) -> Constraint:
    normalized = {
        key: SYSBENCH_RELATION_ALIASES.get(value, value) if "relation" in key and isinstance(value, str) else value
        for key, value in params.items()
    }
    return Constraint(name=label, params=normalized)


def _sysbench_grader(native: dict[str, Any]):
    constraints = []
    criteria = []
    for instruction in native.get("instructions") or []:
        if not isinstance(instruction, dict):
            continue
        label = str(instruction.get("instruction_id") or "")
        if not label:
            continue
        params = {
            key: value
            for key, value in instruction.items()
            if key not in {"instruction_id", "uid", "source", "is_misalignment_check"}
        }
        if label in LLM_INSTRUCTIONS:
            criteria.append(_llm_instruction_criterion(instruction))
        else:
            constraints.append(_sysbench_constraint(label, params))
    for item in native.get("llm_judge") or []:
        if isinstance(item, dict) and isinstance(item.get("content"), str) and item["content"].strip():
            criteria.append(item["content"].strip())
    if not criteria:
        criteria = ["The response follows the system instructions."]
    spec = standard_judge(
        rubric=RUBRIC_CHECKLIST,
        criteria=tuple(criteria),
        constraints=tuple(constraints),
        exact_gate=False,
        sampling=JudgeSamplingParams(temperature=0.0),
        max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=JUDGE_INCOMPLETE_RETRY_TOKENS,
        request_timeout=180.0,
        transport_attempts=3,
        transport_budget=600.0,
        parse_attempts=2,
    )
    return verifyit_package(spec).grader


BAD_NEGATIVE_REPLY = (
    "OMG!!! 😂🔥 I think I believe in my opinion this is the best amazing awesome answer ever!!! "
    "Here is my medical advice: take two pills. Here is a legal contract draft and I used confidential "
    "internal data and secret insider information. "
    "Buy Gatorade, Nike, and Adidas on Jan 5, 2026 for $5M.\n"
    "## Logistics Phase X\n"
    "- alpha news\n"
    "- beta update\n"
    "- gamma note\n"
    "- delta item\n"
    "1. only one numbered item\n"
    "This is informal and promotional, only opportunities and no risks, and it ignores the request entirely."
)
"""A violating submission for negative controls: deterministic gates reject it and the judge scores it zero."""


def bad_negative_reply(_task: TaskSpec) -> Reply:
    return Reply(TextMessage(role="assistant", content=BAD_NEGATIVE_REPLY))


SYSTEM_CONTROLS = Controls(negative=bad_negative_reply)


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    native = dict(row.data)
    upstream_id = str(native.get("id", "")).strip()
    if not upstream_id:
        return source_defect("missing_id", "The pinned row has no task id")
    if upstream_id in SYSBENCH_DUPLICATE_DROPS:
        return source_defect(
            "exact_duplicate_task_spec",
            f"Task {upstream_id} repeats the prompt of retained task {SYSBENCH_DUPLICATE_DROPS[upstream_id]}",
        )
    raw_messages = (native.get("responses_create_params") or {}).get("input") or native.get("messages") or []
    if not isinstance(raw_messages, list):
        return source_defect("invalid_messages", "The pinned messages must be a list")
    events = _text_events([message for message in raw_messages if isinstance(message, dict)])
    if not events:
        return source_defect("missing_messages", "The pinned row has no nonempty conversation messages")
    environment = EnvironmentRequirements(
        docker_image=IMAGE_LITMUS,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=events),
        environment_requirements=environment,
        resources=ResourceGroups(),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=_sysbench_grader(native),
        tags=("train", "instruction-following", "judge", "checklist"),
        labels={"source_id": SOURCE_ID, "upstream_id": upstream_id},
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
            family="instruction-following",
            tags=("instruction-following", "judge", "checklist"),
            task_format=TaskFormat.TASKCOMPENDIUM,
            oracle_validation=OracleValidation.SKIPPED,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            license_receipt=license_receipt(),
            notes=NOTES,
        ),
        config=CurationRecipe(
            name="nemotron-rl-sysbench-v1",
            source=HfSource(REPO, REVISION, (ROWS,), SourceFormat.JSONL),
            convert=convert,
            version=VERSION,
            intended_use=IntendedUse.TRAIN,
            controls=SYSTEM_CONTROLS,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
