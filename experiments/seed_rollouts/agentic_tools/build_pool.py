#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the five agentic tool-calling sources with runnable TaskSpec graders and tools.

Sources: Finance-Tool-Calling-v1, Agentic-Finance-v1, SysBench-v1, litmus-bench-v0.3 and
Agentic-Conversational-Tool-Use-Seed-v1. Each matched pool row receives a canonical TaskSpec
carrying its tools, environment requirement, answer contract and serialized TaskSpec grader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from pydantic import TypeAdapter
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.harness.conversational import (
    CONVERSATIONAL_ACTION_INTERFACE,
    CONVERSATIONAL_REQUIREMENT,
    _scenario_string,
    _tool_definition_text,
)
from rolloutengine.harness.finance import (
    FINANCE_FINAL_TOOL,
    FINANCE_INTERACTION_TOOLS,
    FINANCE_SEC_SEARCH_INTERFACE,
)
from shellbox.machine import CommandSemantics
from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    ConversationTranscript,
    EnvironmentRequirements,
    FunctionDefinition,
    Grader,
    NoGrader,
    ProviderRequirement,
    ResourceGroups,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
    ToolCallArgument,
)
from verifyit.modes.grade_judge import JudgeSpec
from verifyit.spec import RUBRIC_CHECKLIST, RUBRIC_LABELS, Constraint, LitmusSpec

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agentic-tools-pool")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL_IN = f"{PREFIX}/seed_tasks.filtered.mode.graded.all.parquet"
POOL_OUT = f"{PREFIX}/seed_tasks.filtered.mode.graded.all.agentic_tools.parquet"
PROOF_ROOT = f"{PREFIX}/agentic_tools"
SNAPSHOT_ROOT = f"{PREFIX}/agentic_tools/sec_edgar_snapshot"
TOOLS_DIR = Path(__file__).resolve().parent
UPSTREAM_COMMIT = "a1cc480b10fdb7e78c6e009057bf59959b32f613"

FINANCE_TOOL_SOURCE = "nvidia/Nemotron-RL-Finance-Tool-Calling-v1"
AGENTIC_FINANCE_SOURCE = "nvidia/Nemotron-RL-Agentic-Finance-v1"
SYSBENCH_SOURCE = "nvidia/Nemotron-RL-SysBench-v1"
LITMUS_SOURCE = "nvidia/Nemotron-RL-litmus-bench-v0.3"
CONVERSATIONAL_SOURCE = "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"
SOURCES = (FINANCE_TOOL_SOURCE, AGENTIC_FINANCE_SOURCE, SYSBENCH_SOURCE, LITMUS_SOURCE, CONVERSATIONAL_SOURCE)

UPSTREAM: dict[str, tuple[str, str, str]] = {
    FINANCE_TOOL_SOURCE: (
        "nvidia/Nemotron-RL-Finance-Tool-Calling-v1",
        "final_result_rl_shuffled_kept.jsonl",
        "1df6491d013a39359d94eeaccf993f4f31cdb742",
    ),
    AGENTIC_FINANCE_SOURCE: (
        "nvidia/Nemotron-RL-Agentic-Finance-v1",
        "data/train.jsonl",
        "1f0014d9db3a9102d5e0821edac1a2416dd0b975",
    ),
    SYSBENCH_SOURCE: (
        "nvidia/Nemotron-RL-SysBench-v1",
        "data/train.jsonl",
        "1425326b0e1473960dfc9ea2a44054203e11df00",
    ),
    LITMUS_SOURCE: (
        "nvidia/Nemotron-RL-litmus-bench-v0.3",
        "train.jsonl",
        "dc6300b25841ff35b45242c9e4fda20790ca9c8b",
    ),
    CONVERSATIONAL_SOURCE: (
        "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
        "data/train.jsonl",
        "9715a833ae2de4863e321067211f25efe42f6ebe",
    ),
}

HARNESS_CONVERSATIONAL = "conversational-tool-use"


class SysBenchDefect(StrEnum):
    """Why the #155 all-fail QC drop list retires a SysBench row."""

    EXACT_DUPLICATE_TASK_SPEC = "exact_duplicate_task_spec"


@dataclass(frozen=True)
class SysBenchDrop:
    """One dropped SysBench task and the kept representative it duplicates."""

    duplicate_of: str
    defect: SysBenchDefect


SYSBENCH_DROPPED_TASKS: dict[str, SysBenchDrop] = {
    "55453": SysBenchDrop("54265", SysBenchDefect.EXACT_DUPLICATE_TASK_SPEC),
    "55230": SysBenchDrop("54753", SysBenchDefect.EXACT_DUPLICATE_TASK_SPEC),
}
"""SysBench task id suffix to typed drop (``allfail-qc/sysbench/atlas_duplicate_drop_ids.jsonl``)."""

SYSBENCH_BULLET_RELATIONS = {"equal to": "equal", "less_than": "less than"}
"""VerifIF bullet-count relation spellings mapped to the IFEval relation vocabulary."""


IMAGE_LITMUS = (
    "cr.hf.co/open-athena/seedtasks-envs@sha256:1250ffd9bb5121f91a80210430c4aa279bdd0c5d30405f598ab9d2cc4b795de7"
)
IMAGE_FINANCE = (
    "cr.hf.co/open-athena/seedtasks-envs@sha256:6da210319635bcc9094acb90e1ecc7fb9927f7bfc94cce697417a9c1f3805408"
)
NO_GRADER_REVISION = "seed-tools-v1"

TEACHER = {
    "teacher": "deepseek-v4.1-flash-1214",
    "teacher_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "teacher_revision": "1589ebaad349c28fa53ee02584ff0b48c1728522",
    "teacher_license": "mit",
    "region": "cw-rno2a",
    "sandbox_org": "data",
}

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

GRADER_ADAPTER: TypeAdapter[Grader] = TypeAdapter(Grader)


def _grader_json(grader: Grader) -> str:
    return GRADER_ADAPTER.dump_json(grader).decode()


def _load_json_map(path: Path) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text())


_INST_DEF = _load_json_map(TOOLS_DIR / "verifif/instruction_definition.json")
_SUBINST_DEF = _load_json_map(TOOLS_DIR / "verifif/subinstruction_definition.json")
_EVAL_MODES = _load_json_map(TOOLS_DIR / "verifif/evaluation_modes.json")
FINANCE_JUDGE_TEMPLATE = (TOOLS_DIR / "finance_judge_prompt.txt").read_text()
CONVERSATIONAL_JUDGE_TEMPLATE = (TOOLS_DIR / "conversational_judge_prompt.txt").read_text()


def _stringify(value: Any, max_chars: int = 120_000) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        text = str(value).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"
    return text


def _render_messages(messages: Any, tools: Any = None) -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    if tools:
        tools_text = _stringify(tools)
        if tools_text and tools_text not in ("[]", "{}"):
            parts.append(f"## Available Tools\n```json\n{tools_text}\n```")
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or message.get("from") or "").lower().strip()
        if role in ("assistant", "gpt", "model", "bot"):
            if any(parts):
                break
            continue
        content = message.get("content") if "content" in message else message.get("value")
        content = _stringify(content)
        if not content:
            continue
        if role == "system":
            parts.append(f"## System Instructions\n{content}")
        else:
            parts.append(content)
    return "\n\n".join(parts).strip()


def _render_generic_messages(rcp: dict[str, Any]) -> str:
    parts = []
    if rcp.get("instructions"):
        parts.append(f"## System Instructions\n{_stringify(rcp['instructions'])}")
    rendered = _render_messages(rcp.get("input"), tools=rcp.get("tools"))
    if rendered:
        parts.append(rendered)
    return "\n\n".join(parts).strip()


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


def _task_spec(
    *,
    task_key: str,
    source: str,
    context: ConversationInput,
    environment: EnvironmentRequirements,
    answer_type: AnswerType,
    answer_format: Any,
    grader: Grader,
    interaction_tools: tuple[FunctionDefinition, ...] = (),
    final_tools: tuple[FunctionDefinition, ...] = (),
    resources: ResourceGroups | None = None,
) -> TaskSpec:
    return TaskSpec(
        id=task_key,
        source=Source(dataset="seed-pool", revision="20261223", row=task_key, importer_revision=NO_GRADER_REVISION),
        context=context,
        environment_requirements=environment,
        final_tools=final_tools,
        interaction_tools=interaction_tools,
        answer_type=answer_type,
        answer_format=answer_format,
        grader=grader,
        resources=resources or ResourceGroups(),
        tags=("eval",),
        labels={"upstream_source": source},
    )


def _finance_judge(question: str, expected_answer: str) -> JudgeSpec:
    return JudgeSpec(
        question=question,
        references=(expected_answer,),
        rubric=RUBRIC_LABELS,
        prompt_template=FINANCE_JUDGE_TEMPLATE,
        exact_gate=False,
        label_scores={"0": 0.0, "1": 0.0, "2": 1.0},
        label_scan="pattern",
        verdict_patterns=(r"\[\[([012])\]\]",),
        max_completion_tokens=8192,
        incomplete_retry_tokens=16384,
        request_timeout=240,
        transport_attempts=3,
        transport_budget=800,
    )


def _conversational_judge(requirement: dict[str, Any]) -> JudgeSpec:
    policy = requirement["policy"]
    scenario = requirement["customer_scenario"]
    tools = requirement["tools"]
    tool_block = "\n".join(_tool_definition_text(tool) for tool in tools if isinstance(tool, dict))
    scenario_block = _scenario_string(scenario, include_domain=True)
    reference = (
        f"<policy>\n{policy}\n</policy>\n\n"
        f"<scenario>\n{scenario_block}\n</scenario>\n\n"
        f"<tools>\n{tool_block}\n</tools>"
    )
    return JudgeSpec(
        references=(reference,),
        rubric=RUBRIC_LABELS,
        prompt_template=CONVERSATIONAL_JUDGE_TEMPLATE,
        exact_gate=False,
        label_scores={"true": 1.0, "false": 0.0},
        label_scan="json",
        label_field="representative_success",
        response_format={"type": "json_object"},
        max_completion_tokens=8192,
        incomplete_retry_tokens=16384,
        request_timeout=300,
        transport_attempts=3,
        transport_budget=900,
    )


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
    if label == "detectable_format:number_bullet_lists" and isinstance(params.get("relation"), str):
        params = {
            **params,
            "relation": SYSBENCH_BULLET_RELATIONS.get(params["relation"], params["relation"]),
        }
    return Constraint(name=label, params=params)


def _sysbench_grader(row: dict[str, Any]) -> Grader:
    constraints = []
    criteria = []
    for instruction in row.get("instructions") or []:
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
    for item in row.get("llm_judge") or []:
        if isinstance(item, dict) and isinstance(item.get("content"), str) and item["content"].strip():
            criteria.append(item["content"].strip())
    if not criteria:
        criteria = ["The response follows the system instructions."]
    spec = JudgeSpec(
        rubric=RUBRIC_CHECKLIST,
        criteria=tuple(criteria),
        constraints=tuple(constraints),
        exact_gate=False,
        max_completion_tokens=8192,
        incomplete_retry_tokens=16384,
        request_timeout=180,
        transport_attempts=3,
        transport_budget=600,
    )
    return verifyit_package(spec).grader


def _max_end_date(row: dict[str, Any]) -> str | None:
    raw = row.get("current_date")
    if not isinstance(raw, str) or not raw.strip():
        return None
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _finance_update(row: dict[str, Any], source: str, task_key: str) -> dict[str, Any]:
    rcp = row["responses_create_params"]
    prompt_text = _message_content(rcp["input"][0]) if rcp.get("input") else _stringify(row.get("prompt"))
    expected = str(row.get("expected_answer") or row.get("generation") or "").strip()
    judge = _finance_judge(prompt_text, expected)
    grader = verifyit_package(judge).grader
    requirement = ProviderRequirement(
        action_interface=FINANCE_SEC_SEARCH_INTERFACE,
        initial_state={
            "snapshot_root": SNAPSHOT_ROOT,
            "max_end_date": _max_end_date(row),
        },
    )
    environment = EnvironmentRequirements(
        docker_image=IMAGE_FINANCE,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
        tool_providers={FINANCE_SEC_SEARCH_INTERFACE: requirement},
    )
    task = _task_spec(
        task_key=task_key,
        source=source,
        context=ConversationInput(events=_text_events(rcp.get("input") or [{"role": "user", "content": prompt_text}])),
        environment=environment,
        answer_type=AnswerType.TEXT,
        answer_format=ToolCallArgument(tool_name=FINANCE_FINAL_TOOL.name, argument_name="final_result"),
        grader=grader,
        interaction_tools=FINANCE_INTERACTION_TOOLS,
        final_tools=(FINANCE_FINAL_TOOL,),
    )
    return {
        "TASK": prompt_text,
        "GRADER": _grader_json(grader),
        "task_spec": task.model_dump_json(),
    }


def _sysbench_update(row: dict[str, Any], source: str, task_key: str) -> dict[str, Any]:
    inp = (row.get("responses_create_params") or {}).get("input") or row.get("messages") or []
    events = _text_events(inp)
    grader = _sysbench_grader(row)
    environment = EnvironmentRequirements(
        docker_image=IMAGE_LITMUS,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
    )
    task = _task_spec(
        task_key=task_key,
        source=source,
        context=ConversationInput(events=events),
        environment=environment,
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=grader,
    )
    task_text = "\n\n".join(event.content for event in events if event.role == "user")
    return {
        "TASK": task_text or _stringify(row.get("responses_create_params")),
        "GRADER": _grader_json(grader),
        "task_spec": task.model_dump_json(),
    }


def _litmus_update(row: dict[str, Any], source: str, task_key: str) -> dict[str, Any]:
    messages = row.get("messages") or []
    events = _text_events(messages)
    task_text = "\n\n".join(event.content for event in events)
    family = str(row.get("question_family") or "")
    if family == "tier7_synclaw":
        target = str(row.get("expected_answer") or "")
        grader = NoGrader(
            reason=(
                "BioNeMo-SynClaw retrosynthesis environment not staged: requires synclaw v0.1.1 and the "
                "eMolecules 2026-12-01 catalog database (resources_servers/synclaw)"
            ),
            contract={
                "upstream_commit": UPSTREAM_COMMIT,
                "question_family": family,
                "target_smiles": target,
                "task_config": row.get("task_config") or {},
            },
        )
        return {"TASK": task_text, "GRADER": _grader_json(grader)}
    config = dict(row.get("task_config") or {})
    contract: dict[str, Any] = {
        "answer_type": row.get("answer_type"),
        "expected_answer": row.get("expected_answer"),
        "output_regex": config.get("output_regex"),
    }
    if config.get("match") is not None:
        contract["match"] = config["match"]
    if config.get("answer_format") is not None:
        contract["answer_format"] = config["answer_format"]
    grader = verifyit_package(LitmusSpec(inline_contract=contract)).grader
    environment = EnvironmentRequirements(
        docker_image=IMAGE_LITMUS,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
    )
    task = _task_spec(
        task_key=task_key,
        source=source,
        context=ConversationInput(events=events),
        environment=environment,
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=grader,
    )
    return {"TASK": task_text, "GRADER": _grader_json(grader), "task_spec": task.model_dump_json()}


def _conversational_update(row: dict[str, Any], source: str, task_key: str) -> dict[str, Any]:
    rcp = row["responses_create_params"]
    messages = rcp.get("input") or []
    events = _text_events(messages)
    system_messages = [message for message in messages if isinstance(message, dict) and message.get("role") == "system"]
    task_text = (
        _message_content(system_messages[0]) if system_messages else "\n\n".join(event.content for event in events)
    )
    policy = str(row.get("policy") or "")
    scenario = row.get("customer_scenario") if isinstance(row.get("customer_scenario"), dict) else {}
    tool_specs = row.get("tools") if isinstance(row.get("tools"), list) else []
    definitions = []
    for tool in tool_specs:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        definitions.append(
            FunctionDefinition(
                name=str(tool["name"]),
                description=str(tool.get("doc") or tool.get("description") or ""),
                parameters=tool.get("parameters") or tool.get("params") or {"type": "object", "properties": {}},
                strict=bool(tool.get("strict", True)),
            )
        )
    requirement_state = {"policy": policy, "customer_scenario": scenario, "tools": tool_specs}
    judge = _conversational_judge(requirement_state)
    grader = verifyit_package(judge).grader
    requirement = ProviderRequirement(
        action_interface=CONVERSATIONAL_ACTION_INTERFACE,
        initial_state=requirement_state,
    )
    environment = EnvironmentRequirements(
        docker_image=IMAGE_LITMUS,
        command_semantics=CommandSemantics.LINUX_PROCESS,
        working_directory="/workspace",
        tool_providers={CONVERSATIONAL_REQUIREMENT: requirement},
    )
    task = _task_spec(
        task_key=task_key,
        source=source,
        context=ConversationInput(events=events),
        environment=environment,
        answer_type=AnswerType.TEXT,
        answer_format=ConversationTranscript(),
        grader=grader,
        interaction_tools=tuple(definitions),
    )
    return {
        "TASK": task_text,
        "GRADER": _grader_json(grader),
        "task_spec": task.model_dump_json(),
        "MODE": "agentic",
        "MODE_BASIS": "requires_nemo_gym_tool_simulator",
    }


def _download_upstream(source: str, upstream_dir: Path | None, tmp_dir: Path) -> Path:
    repo, filename, revision = UPSTREAM[source]
    if upstream_dir is not None:
        local_name = {
            FINANCE_TOOL_SOURCE: "finance_tool.jsonl",
            AGENTIC_FINANCE_SOURCE: "agentic_finance.jsonl",
            SYSBENCH_SOURCE: "sysbench.jsonl",
            LITMUS_SOURCE: "litmus_train.jsonl",
            CONVERSATIONAL_SOURCE: "conversational.jsonl",
        }[source]
        candidate = upstream_dir / local_name
        if candidate.exists():
            return candidate
    log.info("Downloading %s:%s @ %s", repo, filename, revision[:12])
    return Path(
        hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision, local_dir=tmp_dir)
    )


def _hash_matches(source: str, row: dict[str, Any]) -> str:
    if source in (FINANCE_TOOL_SOURCE, AGENTIC_FINANCE_SOURCE):
        text = _render_generic_messages(row["responses_create_params"])
    elif source == LITMUS_SOURCE:
        text = _render_messages(row.get("messages") or [], tools=None)
    else:
        raise ValueError(source)
    return hashlib.sha256(text.encode()).hexdigest()


def _scan_upstream(
    source: str,
    path: Path,
    *,
    hash_to_keys: dict[str, list[str]],
    id_to_keys: dict[str, list[str]],
    updates: dict[str, dict[str, Any]],
    info_by_key: dict[str, dict[str, Any]],
) -> None:
    log.info("Scanning %s (%s)", source, path.name)
    matched = 0
    scanned = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            scanned += 1
            row = json.loads(line)
            if source == SYSBENCH_SOURCE:
                keys = id_to_keys.get(str(row.get("id")))
                for key in keys or ():
                    matched += 1
                    updates[key] = _sysbench_update(row, source, key)
                    info_by_key[key] = {**row, "_source": source}
            elif source == CONVERSATIONAL_SOURCE:
                keys = id_to_keys.get(str(row.get("id")))
                for key in keys or ():
                    matched += 1
                    updates[key] = _conversational_update(row, source, key)
                    info_by_key[key] = {
                        "id": row.get("id"),
                        "line_bytes": len(line),
                        "tools": len(row.get("tools") or []),
                        "_source": source,
                    }
            else:
                digest = _hash_matches(source, row)
                keys = hash_to_keys.get(digest)
                for key in keys or ():
                    matched += 1
                    if source == LITMUS_SOURCE:
                        updates[key] = _litmus_update(row, source, key)
                        info_by_key[key] = {
                            "uuid": row.get("uuid"),
                            "question_family": row.get("question_family"),
                            "prompt_len": len((row.get("messages") or [{}])[0].get("content", "")),
                            "_source": source,
                        }
                    else:
                        updates[key] = _finance_update(row, source, key)
                        info_by_key[key] = {
                            "uuid": row.get("uuid"),
                            "question": row.get("question"),
                            "expected_answer": row.get("expected_answer"),
                            "has_url": "sec.gov/Archives" in str(row.get("expected_answer") or ""),
                            "_source": source,
                        }
            if scanned % 10000 == 0:
                log.info("  %s scanned=%d matched=%d", source, scanned, matched)
    log.info("Finished %s: scanned=%d matched_keys=%d", source, scanned, matched)
    if not matched:
        raise RuntimeError(f"No pool rows matched upstream {source}")


def _task_suffix(task_id: object) -> str:
    return str(task_id).rsplit(":", 1)[-1]


def _is_sysbench_drop(source: object, task_id: object) -> bool:
    return source == SYSBENCH_SOURCE and _task_suffix(task_id) in SYSBENCH_DROPPED_TASKS


def _write_parquet(
    path: Path, schema: pa.Schema, batches: Any, updates: dict[str, dict[str, Any]]
) -> tuple[dict[str, int], dict[str, int]]:
    counts: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    with pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=True) as writer:
        for batch in batches:
            rows = []
            for row in batch.to_pylist():
                if _is_sysbench_drop(row["SOURCE"], row["TASK_ID"]):
                    dropped[row["SOURCE"]] += 1
                    continue
                update = updates.get(row["POOL_TASK_KEY"])
                if update:
                    row.update(update)
                    counts[row["SOURCE"]] += 1
                rows.append(row)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    return dict(counts), dict(dropped)


def _read_pool_index(
    pool_in: str,
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, list[str]]],
    dict[str, str],
    int,
    dict[str, int],
]:
    hash_to_keys: dict[str, dict[str, list[str]]] = {source: {} for source in SOURCES}
    id_to_keys: dict[str, dict[str, list[str]]] = {source: {} for source in SOURCES}
    pool_task_ids: dict[str, str] = {}
    dropped: Counter[str] = Counter()
    total_rows = 0
    with StoragePath(pool_in).open("rb") as stream:
        pf = pq.ParquetFile(stream)
        for batch in pf.iter_batches(batch_size=8192, columns=["SOURCE", "TASK", "TASK_ID", "POOL_TASK_KEY"]):
            data = batch.to_pydict()
            total_rows += batch.num_rows
            for src, task, task_id, key in zip(
                data["SOURCE"], data["TASK"], data["TASK_ID"], data["POOL_TASK_KEY"], strict=True
            ):
                if src not in SOURCES:
                    continue
                if _is_sysbench_drop(src, task_id):
                    dropped[src] += 1
                    continue
                pool_task_ids[key] = task_id
                if src in (SYSBENCH_SOURCE, CONVERSATIONAL_SOURCE):
                    id_to_keys[src].setdefault(_task_suffix(task_id), []).append(key)
                else:
                    digest = hashlib.sha256((task or "").encode()).hexdigest()
                    hash_to_keys[src].setdefault(digest, []).append(key)
    counts = {src: len(hash_to_keys[src]) + len(id_to_keys[src]) for src in SOURCES}
    log.info("Pool rows=%d keys by source: %s dropped=%s", total_rows, counts, dict(dropped))
    return hash_to_keys, id_to_keys, pool_task_ids, total_rows, dict(dropped)


def _select_proof_rows(
    updates: dict[str, dict[str, Any]],
    info_by_key: dict[str, dict[str, Any]],
    pool_task_ids: dict[str, str],
) -> dict[str, list[str]]:
    selected: dict[str, list[str]] = {}
    by_source: dict[str, list[str]] = {source: [] for source in SOURCES}
    for key, info in info_by_key.items():
        source = info.get("_source")
        if source in by_source and "task_spec" in updates[key]:
            by_source[source].append(key)
    for source in SOURCES:
        keys = sorted(by_source[source], key=lambda key: str(pool_task_ids.get(key, key)))
        if source == LITMUS_SOURCE:
            candidates = [
                key
                for key in keys
                if info_by_key[key].get("question_family") != "tier7_synclaw"
                and info_by_key[key].get("prompt_len", 999999) < 700
            ]
            selected[source] = candidates[:2]
        elif source == SYSBENCH_SOURCE:
            preferred = [key for key in keys if str(pool_task_ids.get(key, "")).endswith((":55316", ":55270"))]
            selected[source] = (preferred or keys)[:2]
        elif source == CONVERSATIONAL_SOURCE:
            selected[source] = keys[:2]
        else:
            selected[source] = keys[:2]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-in", default=POOL_IN)
    parser.add_argument("--pool-out", default=POOL_OUT)
    parser.add_argument("--proof-root", default=PROOF_ROOT)
    parser.add_argument("--upstream-dir", type=Path, default=None)
    args = parser.parse_args()
    configure_coreweave_s3()

    hash_to_keys, id_to_keys, pool_task_ids, total_pool_rows, dropped_rows = _read_pool_index(args.pool_in)
    updates: dict[str, dict[str, Any]] = {}
    info_by_key: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="agentic-tools-upstream-") as tmp:
        tmp_dir = Path(tmp)
        for source in SOURCES:
            path = _download_upstream(source, args.upstream_dir, tmp_dir)
            _scan_upstream(
                source,
                path,
                hash_to_keys=hash_to_keys[source],
                id_to_keys=id_to_keys[source],
                updates=updates,
                info_by_key=info_by_key,
            )

    # Validate every generated TaskSpec and grader before writing the pool.
    grader_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for key, update in updates.items():
        task = TaskSpec.model_validate_json(update["task_spec"]) if "task_spec" in update else None
        grader = GRADER_ADAPTER.validate_json(update["GRADER"])
        if task is not None and task.grader != grader:
            raise ValueError(f"GRADER and TaskSpec grader disagree for {key}")
        kind = grader.kind if grader.kind != "verifyit" else f"verifyit:{grader.mode}"
        if isinstance(grader, NoGrader):
            kind = "none"
        grader_counts[kind] += 1
        source_counts[kind] += 1
    log.info("Updates=%d grader kinds=%s", len(updates), dict(grader_counts))

    selected = _select_proof_rows(updates, info_by_key, pool_task_ids)
    for source, keys in selected.items():
        log.info("Proof rows %s: %s", source, [(key, pool_task_ids[key]) for key in keys])
    if any(len(keys) == 0 for keys in selected.values()):
        raise RuntimeError(f"Missing proof rows: { {k: len(v) for k, v in selected.items()} }")

    with tempfile.TemporaryDirectory(prefix="agentic-tools-pool-") as tmp:
        tmp_dir = Path(tmp)
        local_pool = tmp_dir / "pool.parquet"
        with StoragePath(args.pool_in).open("rb") as stream:
            pf = pq.ParquetFile(stream)
            schema = pf.schema_arrow
            counts, dropped = _write_parquet(local_pool, schema, pf.iter_batches(batch_size=4096), updates)
        if dropped != dropped_rows:
            raise RuntimeError(f"SysBench drop counts changed while rewriting pool: {dropped_rows} != {dropped}")
        log.info("Updated pool rows by source: %s dropped=%s", counts, dropped)
        digest = hashlib.sha256()
        with local_pool.open("rb") as stream:
            for chunk in iter(lambda: stream.read(64 << 20), b""):
                digest.update(chunk)
        pool_revision = digest.hexdigest()[:12]
        with local_pool.open("rb") as source_file, StoragePath(args.pool_out).open("wb") as destination:
            shutil.copyfileobj(source_file, destination, length=64 << 20)
        log.info("Wrote %s (revision=%s)", args.pool_out, pool_revision)

        # Proof manifest: one shard per source on the deepseek teacher.
        manifest_rows = []
        for position, source in enumerate(SOURCES):
            keys = selected[source]
            harness = HARNESS_CONVERSATIONAL if source == CONVERSATIONAL_SOURCE else "shell"
            manifest_rows.append(
                {
                    "shard_id": (
                        f"agentic-tools-{position}-{source.split('/')[-1].lower().replace('_', '-')[:40]}-deepseek"
                    ),
                    "source": source,
                    "teacher": TEACHER["teacher"],
                    "teacher_repo": TEACHER["teacher_repo"],
                    "teacher_revision": TEACHER["teacher_revision"],
                    "teacher_license": TEACHER["teacher_license"],
                    "region": TEACHER["region"],
                    "agentic": True,
                    "harness": harness,
                    "task_ids": [pool_task_ids[key] for key in keys],
                    "task_keys": keys,
                    "atlas_source_id": None,
                    "license_lineage": None,
                    "sandbox_org": TEACHER["sandbox_org"],
                    "pool": args.pool_out,
                    "pool_revision": pool_revision,
                    "pass": 0,
                    "queue_position": position,
                    "runner_stream": 0,
                }
            )
        manifest_table = pa.Table.from_pylist(manifest_rows)
        proof_root = StoragePath(args.proof_root)
        manifest_local = tmp_dir / "proof_manifest.parquet"
        pq.write_table(manifest_table, manifest_local)
        manifest_uri = str(proof_root / "proof_manifest.parquet")
        proof_root.mkdirs()
        StoragePath(manifest_uri).write_bytes(manifest_local.read_bytes())

        proof_urls: list[str] = []
        url_pattern = re.compile(r"https?://[^\s\"'\)\]<>,]+")
        for keys in selected.values():
            for key in keys:
                expected = info_by_key[key].get("expected_answer")
                if isinstance(expected, str):
                    proof_urls.extend(url_pattern.findall(expected))
        proof_urls = sorted({url for url in proof_urls if "sec.gov/Archives" in url})
        inventory = {
            "pool_in": args.pool_in,
            "pool_out": args.pool_out,
            "pool_revision": pool_revision,
            "total_rows": total_pool_rows,
            "updated_counts": counts,
            "dropped_counts": dropped,
            "dropped_sysbench_tasks": {
                f"{SYSBENCH_SOURCE}:{suffix}": {
                    "duplicate_of": drop.duplicate_of,
                    "defect": drop.defect.value,
                }
                for suffix, drop in SYSBENCH_DROPPED_TASKS.items()
            },
            "grader_kinds": dict(grader_counts),
            "proof_manifest": manifest_uri,
            "proof_rows": {source: [pool_task_ids[key] for key in keys] for source, keys in selected.items()},
            "proof_sec_urls": proof_urls,
            "proof_info": {
                source: [
                    {
                        "task_id": pool_task_ids[key],
                        "question_family": info_by_key[key].get("question_family"),
                        "has_url": info_by_key[key].get("has_url"),
                    }
                    for key in keys
                ]
                for source, keys in selected.items()
            },
            "upstream_commit": UPSTREAM_COMMIT,
            "snapshot_root": SNAPSHOT_ROOT,
        }
        (proof_root / "inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True))
        log.info("Inventory: %s", json.dumps(inventory))


if __name__ == "__main__":
    main()
