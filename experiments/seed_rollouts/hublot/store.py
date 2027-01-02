# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""S3-backed incremental SQLite index and on-demand rollout reader for #155 seed-task rollouts.

Indexes both non-agentic (chat) and agentic (pi / opencode) rollout parquets and shard state
ledgers from s3://marin-rno2a without holding full transcripts in RAM. Reads transcripts on
demand for task detail views with thinking/reasoning extraction and tool-call normalization.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from evalrecords.rollout_attempts import ATTEMPTS_TABLE, RUN_OBJECT
from finestore.reader import ReadView
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.seed_rollouts.agentic.teachers import RETIRED_TEACHERS
from experiments.seed_rollouts.hublot.source_intent import ATLAS_SOURCE_REVISION, SFT_ONLY_SOURCES
from experiments.seed_rollouts.source_holds import AGGREGATE_ONLY_SOURCES
from experiments.seed_rollouts.training_quarantine import (
    ATLAS_EVALUATION_ONLY_PREFIX,
    AUDITED_TRACES,
    EXCLUDED_TRAINING_SOURCES,
)

logger = logging.getLogger("hublot155.store")

DEFAULT_NONAGENTIC_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic_chat"
DEFAULT_AGENTIC_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2"
EXTRA_AGENTIC_MANIFEST_DIR_RE = re.compile(r"^enigma-ultracyber-r(\d+)$")
OPEN_ARCHIVE_RE = re.compile(r"[0-9a-f]{64}")
CHAT_CHILD_REVISION = re.compile(r"(?:s(?:[0-9]+|lead[0-9]+)|chat[0-9]+-[a-f0-9]{12})")
LAG_WINDOW_SECONDS = 3600
LAG_LIMIT_SECONDS = 900
FACET_SOURCE = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
FACET_V1_PREFIX = "v95-facet-atlas-v1-%"
FACET_V2_PREFIX = "v95-facet-atlas-v2-%"

TEACHER_ORDER: tuple[str, ...] = (
    "amazon-ergo-1.0",
    "deepseek-v4.1-flash-1214",
    "glm-5.3-awq-int4",
    "hy4-nvfp4-h100",
    "inkling-2-small-h100",
    "kimi-k3.1-pro-reap50-h100",
    "mistral-5-flash-preview",
    "muse-spark-open-816b-a42b-nvfp4-h100",
)
ACTIVE_TEACHERS = tuple(teacher for teacher in TEACHER_ORDER if teacher not in RETIRED_TEACHERS)
ACTIVE_TEACHER_SQL = "teacher NOT IN (" + ", ".join(f"'{teacher}'" for teacher in sorted(RETIRED_TEACHERS)) + ")"

TEACHER_DISPLAY: dict[str, str] = {
    "amazon-ergo-1.0": "Amazon Ergo 1.0",
    "deepseek-v4.1-flash-1214": "DeepSeek V4.1 Flash",
    "glm-5.3-awq-int4": "GLM-5.3 AWQ (retired)",
    "hy4-nvfp4-h100": "Tencent Hy4 (retired)",
    "inkling-2-small-h100": "Inkling 2 Small",
    "kimi-k3.1-pro-reap50-h100": "Kimi K3.1 Pro",
    "mistral-5-flash-preview": "Mistral 5 Flash",
    "muse-spark-open-816b-a42b-nvfp4-h100": "Muse Spark Open",
}

TEACHER_SHORT: dict[str, str] = {
    "amazon-ergo-1.0": "Ergo 1.0",
    "deepseek-v4.1-flash-1214": "DeepSeek",
    "glm-5.3-awq-int4": "GLM-5.3",
    "hy4-nvfp4-h100": "Hy4",
    "inkling-2-small-h100": "Inkling",
    "kimi-k3.1-pro-reap50-h100": "Kimi K3.1",
    "mistral-5-flash-preview": "Mistral 5",
    "muse-spark-open-816b-a42b-nvfp4-h100": "Muse Spark",
}

TEACHER_MATRIX_MIN_TASKS = 500

AREA_ORDER: tuple[str, ...] = (
    "Math & Formal Proofs",
    "Coding, SWE & Terminal",
    "Tool Use, Search & Agents",
    "Instruction Following & Reasoning",
    "Graphics, Vision & Multimodal",
    "Science & Medicine",
    "Finance & Law",
    "Security & Cyber",
    "Other",
)

SOURCE_AREA_MAP: dict[str, str] = {
    # Math & Formal Proofs
    "ByteDance-Seed/BeyondAIME (fuzzed)": "Math & Formal Proofs",
    "Goedel v3": "Math & Formal Proofs",
    "GoedelLM:RL_dataset_V2/lean4_completion": "Math & Formal Proofs",
    "GoedelLM:RL_dataset_V2/lean4_revision": "Math & Formal Proofs",
    "marcusm117:ProofNet-Verified (fuzzed)": "Math & Formal Proofs",
    "math_tir": "Math & Formal Proofs",
    "nvidia/Nemotron-Math-Proofs-v3-RL": "Math & Formal Proofs",
    "project-numina/Kimina-Prover-Promptset": "Math & Formal Proofs",
    "piyushgupta53/english-to-latex-notation-sft": "Math & Formal Proofs",
    # Coding, SWE & Terminal
    "AI-Institute-BSC/SystemVerilog-RL-12k": "Coding, SWE & Terminal",
    "CLI-Gym": "Coding, SWE & Terminal",
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k": "Coding, SWE & Terminal",
    "OpenSWE-OSS": "Coding, SWE & Terminal",
    "ProgramGym/programgym-1648": "Coding, SWE & Terminal",
    "SWE-Rebench v2.1": "Coding, SWE & Terminal",
    "ai-and/termgrade-environments": "Coding, SWE & Terminal",
    "birdsql/six-gym-pg-1.5": "Coding, SWE & Terminal",
    "birdsql/six-gym-sqlite": "Coding, SWE & Terminal",
    "harness-hub/automation-adapter-envs": "Coding, SWE & Terminal",
    "silicon-evol/SiliconGym-Data": "Coding, SWE & Terminal",
    # Tool Use, Search & Agents
    "Alibaba-NLP/Open-DeepResearch": "Tool Use, Search & Agents",
    "Calibforge": "Tool Use, Search & Agents",
    "Spreadsheet-RL/Spreadsheet-RL": "Tool Use, Search & Agents",
    "TaskTrove:laion__toolscale-v4": "Tool Use, Search & Agents",
    "WebUniverse-NSL/WebUniverse-Env (fuzzed)": "Tool Use, Search & Agents",
    "Zhanli-Li/DataWorld-Train-2k-part1": "Tool Use, Search & Agents",
    "artillerywu/DeepResearch-9K": "Tool Use, Search & Agents",
    "baidu-frontier-research/OfficeRL-500": "Tool Use, Search & Agents",
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1": "Tool Use, Search & Agents",
    "nvidia/Nemotron-RL-SysBench-v1": "Tool Use, Search & Agents",
    "nvidia/When2Call": "Tool Use, Search & Agents",
    # Instruction Following & Reasoning
    "ByteDance-Seed/DiscoX (fuzzed)": "Instruction Following & Reasoning",
    "Nemotron:Nemotron-Cascade-2-RL-data/IF-RL": "Instruction Following & Reasoning",
    "OpenStellarTeam/Chinese-SimpleQA (fuzzed)": "Instruction Following & Reasoning",
    "Ricardo Stage 3": "Instruction Following & Reasoning",
    "TIGER-Lab/WebInstruct-verified": "Instruction Following & Reasoning",
    "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2": "Instruction Following & Reasoning",
    "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2": "Instruction Following & Reasoning",
    "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2": "Instruction Following & Reasoning",
    "cyberagent/AdTEC (fuzzed)": "Instruction Following & Reasoning",
    "facebook/AdvancedIF (fuzzed)": "Instruction Following & Reasoning",
    "nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2": "Instruction Following & Reasoning",
    "nvidia/Nemotron-RL-litmus-bench-v0.3": "Instruction Following & Reasoning",
    # Graphics, Vision & Multimodal
    "FineEnvs/geoguesser-tasks": "Graphics, Vision & Multimodal",
    "Praha-Labs/tikz-qwen4-datikz-422k": "Graphics, Vision & Multimodal",
    "alea-institute/alea-web-svg": "Graphics, Vision & Multimodal",
    "ccore/ThreeJS-3D-Scenes-v2": "Graphics, Vision & Multimodal",
    "crawlshark/text-to-svg": "Graphics, Vision & Multimodal",
    "datajuicer/VeriSciQA": "Graphics, Vision & Multimodal",
    "dattasid/draftforge-cad-engineering-drawings": "Graphics, Vision & Multimodal",
    "extreme1228/ScaleCUA": "Graphics, Vision & Multimodal",
    "kyhe/spec-first-geometry-tikz": "Graphics, Vision & Multimodal",
    "vinod-anbalagan/chart-reasoning-verified": "Graphics, Vision & Multimodal",
    "xlangai/CUA-Gym": "Graphics, Vision & Multimodal",
    # Science & Medicine
    "EnvCommons/ADME": "Science & Medicine",
    "EnvCommons/BioActive": "Science & Medicine",
    "LiteFold/RetroEnv-Curated": "Science & Medicine",
    "MBZUAI/medix-rl-data": "Science & Medicine",
    "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B": "Science & Medicine",
    "abachaa/MEDEC (fuzzed)": "Science & Medicine",
    "sagawa/ZINC-canonicalized": "Science & Medicine",
    "wanglab/bioreason-pro-rl-reasoning-data": "Science & Medicine",
    # Finance & Law
    "nvidia/Nemotron-RL-Agentic-Finance-v1": "Finance & Law",
    "nvidia/Nemotron-RL-Finance-Tool-Calling-v1": "Finance & Law",
    "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1": "Finance & Law",
    "ricdomolm/caselawqa-8k": "Finance & Law",
    # Security & Cyber
    "EnvCommons/EnigmaDecrypt": "Security & Cyber",
    "harness-hub/UltraCyber": "Security & Cyber",
}


def source_area(source: str) -> str:
    return SOURCE_AREA_MAP.get(source, "Other")


TEACHER_ALIAS_MAP: dict[str, str] = {
    "amazon-ergo-1.0": "amazon-ergo-1.0",
    "amazon-fmr/ergo": "amazon-ergo-1.0",
    "deepseek-v4.1-flash-1214": "deepseek-v4.1-flash-1214",
    "deepseek-ai/deepseek-v4.1-flash-1214": "deepseek-v4.1-flash-1214",
    "glm-5.3-awq-int4": "glm-5.3-awq-int4",
    "cyankiwi/glm-5.3-awq-int4": "glm-5.3-awq-int4",
    "hy4-nvfp4-h100": "hy4-nvfp4-h100",
    "tencent-hy4-nvfp4": "hy4-nvfp4-h100",
    "redhatai/hy4-nvfp4": "hy4-nvfp4-h100",
    "inkling-2-small-h100": "inkling-2-small-h100",
    "inkling-2-small": "inkling-2-small-h100",
    "thinkingmachines/inkling-2-small": "inkling-2-small-h100",
    "kimi-k3.1-pro-reap50-h100": "kimi-k3.1-pro-reap50-h100",
    "kimi-k3.1-pro-reap50": "kimi-k3.1-pro-reap50-h100",
    "penfever/kimi-k3.1-pro-reap50": "kimi-k3.1-pro-reap50-h100",
    "mistral-5-flash-preview": "mistral-5-flash-preview",
    "mistralai/nemochonk-flash-422b-a24b-preview": "mistral-5-flash-preview",
    "muse-spark-open-816b-a42b-nvfp4-h100": "muse-spark-open-816b-a42b-nvfp4-h100",
    "muse-spark-open-nvfp4": "muse-spark-open-816b-a42b-nvfp4-h100",
    "unsloth/muse-spark-open-816b-a42b-nvfp4": "muse-spark-open-816b-a42b-nvfp4-h100",
}

META_COLUMNS: tuple[str, ...] = (
    "task_id",
    "pool_task_key",
    "source",
    "teacher_repo",
    "teacher_revision",
    "teacher_license",
    "task_license",
    "harness",
    "sandbox_org",
    "training_exclusion_reason",
    "stop_reason",
    "prompt_tokens",
    "completion_tokens",
    "turns",
    "wall_seconds",
    "error_class",
    "grade",
    "shard_id",
    "outcome",
)

GRADE_OVERLAY_COLUMNS = (
    "source",
    "teacher",
    "shard_id",
    "pool_task_key",
    "task_id",
    "canonical_grade",
    "canonical_outcome",
    "canonical_error_class",
    "superseded_grade",
    "superseded_outcome",
    "current_base_grade",
    "current_base_outcome",
    "current_stop_reason",
    "current_completion_tokens",
    "match_status",
)
GRADE_OVERLAY_ATTEMPT_COLUMNS = ("mode", "current_parquet_path", "current_row_index", "current_parquet_mtime")

DETAIL_COLUMNS: tuple[str, ...] = (
    "pool_task_key",
    "task_id",
    "transcript",
    "environment_spec",
    "license_lineage",
    "atlas_source_id",
    "grader_version",
    "run_id",
    "declared_disk_gb",
    "applied_disk_gb",
)

STATE_RANK: dict[str, int] = {
    "complete": 4,
    "partial": 3,
    "running": 2,
    "failed": 1,
}

# Thinking delimiter pairs across all 8 teacher chat formats.
THINK_DELIMITERS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|start_think|>", "<|end_think|>"),
    ("[THINK]", "[/THINK]"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("<|thinking|>", "<|/thinking|>"),
    ("<|channel>thought", "<channel|>"),
)

LENGTH_STOP_REASONS: frozenset[str] = frozenset({"length", "context_length", "max_tokens", "context"})
CANONICAL_ROLLOUT_SCHEMA_VERSION = 6
REPAIRED_GRADE_SHARDS = (
    ("nvidia/Nemotron-Math-Proofs-v3-RL", "math-proofs-atlas103-*"),
    ("nvidia/Nemotron-RL-SysBench-v1", "sysbench-atlas105-*"),
)

IMAGE_SOURCES: frozenset[str] = frozenset(
    {
        "MBZUAI/medix-rl-data",
        "datajuicer/VeriSciQA",
        "dattasid/draftforge-cad-engineering-drawings",
        "extreme1228/ScaleCUA",
        "xlangai/CUA-Gym",
        "vinod-anbalagan/chart-reasoning-verified",
        "FineEnvs/geoguesser-tasks",
    }
)

# Ergo was never assigned to the image checklist. Retired teachers are omitted by ACTIVE_TEACHERS.
IMAGE_TEACHERS = tuple(teacher for teacher in ACTIVE_TEACHERS if teacher != "amazon-ergo-1.0")

LEAK_MARKERS: tuple[str, ...] = (
    "\n## Code\n",
    "Official Solution",
    "Reference Solution:",
    "Ground Truth Answer:",
    "Expected Answer:",
)

# Sources stored under the agentic root whose counted slice is direct-answer (no tools upstream).
# Note: agentic manifest schema currently sets agentic=True, harness='shell' for both direct-answer
# and tool-using sources without a declared_mode/tools_enabled column.
DIRECT_ANSWER_SOURCES: frozenset[str] = frozenset(
    {
        "nvidia/Nemotron-RL-litmus-bench-v0.3",
        "nvidia/Nemotron-RL-SysBench-v1",
    }
)


def _stable_sample_key(source: str, pool_task_key: str, teacher: str) -> str:
    return hashlib.sha256(f"hublot155:{source}:{pool_task_key}:{teacher}".encode()).hexdigest()


def normalize_teacher(raw: str | None, shard_id: str = "") -> str:
    """Normalize teacher label, repo, or shard_id fragment to canonical teacher key."""
    if raw:
        key = raw.strip().casefold()
        if key in TEACHER_ALIAS_MAP:
            return TEACHER_ALIAS_MAP[key]
    parts = shard_id.split("__")
    if len(parts) >= 2:
        frag = parts[1].strip().casefold()
        if frag in TEACHER_ALIAS_MAP:
            return TEACHER_ALIAS_MAP[frag]
    return raw or "unknown"


def infer_mode_from_harness(harness: str | None, default_mode: str) -> str:
    if harness in ("pi", "opencode"):
        return "agentic"
    if harness == "chat":
        return "chat"
    return default_mode


INLINE_IMAGE_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")
MAX_INLINE_IMAGE_URL_CHARS = 4_000_000
MAX_MESSAGE_IMAGES = 8


def extract_inline_images(content: Any) -> list[str]:
    """Return bounded inline raster images from OpenAI content blocks."""
    if not isinstance(content, list):
        return []
    output: list[str] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "image_url":
            continue
        payload = block.get("image_url")
        url = payload.get("url") if isinstance(payload, dict) else None
        if isinstance(url, str) and len(url) <= MAX_INLINE_IMAGE_URL_CHARS and url.startswith(INLINE_IMAGE_PREFIXES):
            output.append(url)
            if len(output) == MAX_MESSAGE_IMAGES:
                break
    return output


def extract_text_content(content: Any) -> str:
    """Flatten OpenAI/Pi string or list-of-blocks content into displayable text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "image_url":
                    continue
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def extract_inline_thinking(text: str) -> tuple[str | None, str, bool]:
    """Extract inline thinking tags from assistant text.

    Handles paired tags (<think>...</think>, [THINK]...[/THINK], etc.),
    unclosed opening tags, and orphan closing tags (when the prompt template
    prefills the opening tag).

    Returns (thinking_text_or_None, cleaned_visible_text, is_closed).
    """
    if not text:
        return None, "", False

    for start_tag, end_tag in THINK_DELIMITERS:
        has_start = start_tag in text
        has_end = end_tag in text
        if not has_start and not has_end:
            continue

        if has_start:
            s_idx = text.index(start_tag)
            after = s_idx + len(start_tag)
            e_idx = text.find(end_tag, after)
            if e_idx >= 0:
                thinking = text[after:e_idx]
                cleaned = text[:s_idx] + text[e_idx + len(end_tag) :]
                closed = True
            else:
                thinking = text[after:]
                cleaned = text[:s_idx]
                closed = False
        else:
            # Prompt template prefilled the opening tag; everything before end_tag is thinking.
            e_idx = text.index(end_tag)
            thinking = text[:e_idx]
            cleaned = text[e_idx + len(end_tag) :]
            closed = True

        thinking = thinking.replace(start_tag, "").replace(end_tag, "").strip()
        cleaned = cleaned.replace(start_tag, "").replace(end_tag, "")
        cleaned = cleaned.lstrip("\n") if cleaned.strip() else ""
        return thinking, cleaned, closed

    return None, text, False


def normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize OpenAI-style or flat tool_calls into a uniform list."""
    if not isinstance(raw_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for i, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else None
        name = (fn.get("name") if fn else None) or call.get("name") or f"tool_{i}"
        call_id = call.get("id") or ""
        args = fn.get("arguments") if fn else None
        if args is None:
            args = call.get("arguments_json")
        if args is None:
            args = call.get("arguments")
        if isinstance(args, (dict, list)):
            args_str = json.dumps(args, indent=2, ensure_ascii=False)
        elif isinstance(args, str):
            try:
                parsed = json.loads(args)
                args_str = json.dumps(parsed, indent=2, ensure_ascii=False)
            except (ValueError, TypeError):
                args_str = args
        else:
            args_str = ""
        out.append({"id": str(call_id), "name": str(name), "arguments": args_str})
    return out


def parse_transcript(transcript_raw: str | None, *, stop_reason: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Parse a stored transcript JSON into (prompt_text, normalized_messages)."""
    if not transcript_raw:
        return "", []
    try:
        raw_msgs = json.loads(transcript_raw)
    except (ValueError, TypeError):
        return "", [{"role": "raw", "content": str(transcript_raw), "thinking": None, "tool_calls": []}]

    if not isinstance(raw_msgs, list):
        return "", [
            {"role": "raw", "content": json.dumps(raw_msgs, ensure_ascii=False), "thinking": None, "tool_calls": []}
        ]

    prompt_text = ""
    normalized: list[dict[str, Any]] = []
    is_length = (stop_reason or "") in LENGTH_STOP_REASONS

    for idx, msg in enumerate(raw_msgs):
        if not isinstance(msg, dict):
            normalized.append({"index": idx, "role": "unknown", "content": str(msg), "thinking": None, "tool_calls": []})
            continue

        role = str(msg.get("role") or "unknown")
        content_text = extract_text_content(msg.get("content"))

        if role == "user" and not prompt_text and content_text.strip():
            prompt_text = content_text

        thinking: dict[str, Any] | None = None
        display_content = content_text

        if role == "assistant":
            stored_reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            if isinstance(stored_reasoning, str) and stored_reasoning.strip():
                inline_think, cleaned, _ = extract_inline_thinking(content_text)
                if inline_think is not None:
                    display_content = cleaned
                is_last = idx == len(raw_msgs) - 1
                unclosed = is_last and is_length and not display_content.strip() and not msg.get("tool_calls")
                thinking = {
                    "status": "unclosed" if unclosed else "closed",
                    "text": stored_reasoning,
                    "source": "reasoning_field",
                    "char_count": len(stored_reasoning),
                    "stop_reason": stop_reason or "unknown",
                }
            else:
                inline_think, cleaned, closed = extract_inline_thinking(content_text)
                if inline_think is not None:
                    display_content = cleaned
                    thinking = {
                        "status": "closed" if closed else "unclosed",
                        "text": inline_think,
                        "source": "inline_tag",
                        "char_count": len(inline_think),
                        "stop_reason": stop_reason or "unknown",
                    }

        tool_calls = normalize_tool_calls(msg.get("tool_calls"))
        entry: dict[str, Any] = {
            "index": idx,
            "role": role,
            "content": display_content,
            "thinking": thinking,
            "tool_calls": tool_calls,
        }
        if images := extract_inline_images(msg.get("content")):
            entry["images"] = images
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = str(msg["tool_call_id"])
        if msg.get("name"):
            entry["name"] = str(msg["name"])
        normalized.append(entry)

    return prompt_text, normalized


def _measure_constraint(cid: str, kwargs: dict[str, Any], response_text: str) -> str:
    """Compute a human-readable measured value for common deterministic IFEval/AdTEC constraints."""
    text = response_text or ""
    low = cid.lower()
    if "number_words" in low or "max_words" in low or "min_words" in low:
        words = len(text.split())
        rel = kwargs.get("relation") or ""
        lim = kwargs.get("num_words") or kwargs.get("max_words") or kwargs.get("min_words")
        return f"measured {words} words" + (f" (limit: {rel} {lim})".replace("  ", " ") if lim is not None else "")
    if "number_chars" in low or "max_chars" in low or "min_chars" in low:
        chars = len(text)
        rel = kwargs.get("relation") or ""
        lim = kwargs.get("num_chars") or kwargs.get("max_chars") or kwargs.get("min_chars")
        return f"measured {chars} chars" + (f" (limit: {rel} {lim})".replace("  ", " ") if lim is not None else "")
    if "number_sentences" in low:
        sents = len([s for s in re.split(r"[.!?]+", text) if s.strip()])
        lim = kwargs.get("num_sentences")
        rel = kwargs.get("relation") or ""
        return f"measured ~{sents} sentences" + (f" (limit: {rel} {lim})".replace("  ", " ") if lim is not None else "")
    if "number_paragraphs" in low:
        paras = len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]) if text.strip() else 0
        lim = kwargs.get("num_paragraphs")
        return f"measured {paras} paragraphs" + (f" (limit: {lim})" if lim is not None else "")
    if kwargs:
        return ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    return ""


def _grade_pass_status(reward: float | None, status: str | None = None, error_msg: str | None = None) -> str:
    if reward is not None:
        return "pass" if float(reward) > 0 else "fail"
    if status in ("infra_error", "unavailable", "invalid_task") or error_msg:
        return "error"
    return "ungraded"


def _parse_single_grade_record(
    grader: dict[str, Any],
    grade: dict[str, Any],
    failure: dict[str, Any],
    *,
    fallback_reward: float | None,
    fallback_status: str | None,
    fallback_error: str | None,
    final_response_text: str = "",
) -> dict[str, Any]:
    """Parse one (grader, grade) pair into a normalized UI record."""
    detail = grade.get("detail") if isinstance(grade.get("detail"), dict) else {}
    diag = grade.get("diagnostics") if isinstance(grade.get("diagnostics"), dict) else {}

    raw_kind = str(grader.get("kind") or "unknown")
    mode = str(grader.get("mode") or "")
    params = grader.get("parameters") if isinstance(grader.get("parameters"), dict) else {}
    is_judge = (
        (raw_kind == "verifyit" and mode == "judge")
        or "judge_responses" in detail
        or "judge_request" in detail
        or "criteria" in detail
    )
    kind = "judge" if is_judge else raw_kind

    reward = grade.get("reward") if grade.get("reward") is not None else fallback_reward
    status = grade.get("status") or fallback_status
    error_msg = grade.get("error")
    if not error_msg and isinstance(failure, dict) and failure:
        etype = failure.get("exception_type") or failure.get("error_type") or ""
        emsg = failure.get("message") or failure.get("error") or ""
        error_msg = f"{etype}: {emsg}".strip(": ") if (etype or emsg) else None
    if not error_msg:
        error_msg = fallback_error

    pass_status = _grade_pass_status(reward, status, error_msg)

    out: dict[str, Any] = {
        "recorded": True,
        "kind": kind,
        "status": status,
        "reward": reward,
        "pass_status": pass_status,
        "error": error_msg,
        "duration_seconds": diag.get("grading_duration_seconds"),
    }

    if kind == "judge":
        model_name = detail.get("model") or detail.get("response_model") or params.get("model") or "LLM judge"
        rubric_name = params.get("rubric") or mode or "judge"
        gate = detail.get("gate")
        failed_gates = detail.get("failed") if isinstance(detail.get("failed"), list) else []
        raw_criteria = detail.get("criteria") if isinstance(detail.get("criteria"), list) else []
        gate_short_circuited = bool(gate) and not raw_criteria and not detail.get("completion")

        if gate_short_circuited:
            out["identity"] = f"Pre-gate ({gate}) · judge not called"
            out["grader_mode"] = f"pre-gate:{gate}"
        else:
            out["identity"] = f"Judge ({model_name}) · {rubric_name}"
            out["grader_mode"] = f"judge:{rubric_name} ({model_name})"
        out["judge_model"] = model_name
        out["rubric"] = rubric_name
        out["passed_criteria"] = detail.get("passed")
        out["total_criteria"] = detail.get("total")
        out["gate"] = gate
        out["gate_short_circuited"] = gate_short_circuited
        out["failed_gates"] = failed_gates

        # Build structured per-constraint gate checks (with measured values against limits).
        gate_checks: list[dict[str, Any]] = []
        raw_constraints = params.get("constraints") if isinstance(params.get("constraints"), list) else []
        failed_set = set(str(x) for x in failed_gates)
        seen_cids: set[str] = set()
        for c in raw_constraints:
            if isinstance(c, dict):
                cid = str(c.get("id") or c.get("instruction_id") or c.get("name") or "constraint")
                ckwargs = (
                    c.get("params")
                    or c.get("kwargs")
                    or c.get("args")
                    or {k: v for k, v in c.items() if k not in ("id", "instruction_id", "name")}
                )
                if isinstance(ckwargs, dict) and isinstance(ckwargs.get("params"), dict) and len(ckwargs) == 1:
                    ckwargs = ckwargs["params"]
                if not isinstance(ckwargs, dict):
                    ckwargs = {}
            else:
                cid = str(c)
                ckwargs = {}
            seen_cids.add(cid)
            gate_checks.append(
                {
                    "id": cid,
                    "passed": cid not in failed_set,
                    "kwargs": ckwargs,
                    "measurement": _measure_constraint(cid, ckwargs, final_response_text),
                }
            )
        for fid in failed_gates:
            sfid = str(fid)
            if sfid not in seen_cids:
                gate_checks.append(
                    {
                        "id": sfid,
                        "passed": False,
                        "kwargs": {},
                        "measurement": _measure_constraint(sfid, {}, final_response_text),
                    }
                )
        out["gate_checks"] = gate_checks
        out["rubric_criteria_list"] = (
            [str(c) for c in params.get("criteria") or []] if isinstance(params.get("criteria"), list) else []
        )
        out["raw_grade_json"] = json.dumps({"grader": grader, "grade": grade}, indent=2, ensure_ascii=False)

        criteria_out: list[dict[str, Any]] = []
        for c in raw_criteria:
            if not isinstance(c, dict):
                continue
            j_content = ""
            j_reasoning = ""
            finish_reason = None
            comp_tokens = None
            j_resps = c.get("judge_responses") if isinstance(c.get("judge_responses"), list) else []
            if j_resps and isinstance(j_resps[-1], dict):
                choices = j_resps[-1].get("choices") or []
                if choices and isinstance(choices[0], dict):
                    finish_reason = choices[0].get("finish_reason")
                    jmsg = choices[0].get("message") or {}
                    if isinstance(jmsg, dict):
                        j_content = str(jmsg.get("content") or "")
                        j_reasoning = str(jmsg.get("reasoning_content") or jmsg.get("reasoning") or "")
                usage = j_resps[-1].get("usage") or {}
                if isinstance(usage, dict):
                    comp_tokens = usage.get("completion_tokens")
            if comp_tokens is None and isinstance(c.get("attempts"), list) and c["attempts"]:
                comp_tokens = c["attempts"][-1].get("completion_tokens")
                finish_reason = finish_reason or c["attempts"][-1].get("finish_reason")
            criteria_out.append(
                {
                    "criterion": c.get("criterion"),
                    "passed": c.get("passed"),
                    "reasoning": c.get("reasoning"),
                    "judge_prompt": c.get("judge_prompt") or c.get("judge_request"),
                    "judge_reasoning": j_reasoning,
                    "judge_verdict": j_content,
                    "finish_reason": finish_reason,
                    "completion_tokens": comp_tokens,
                }
            )
        out["criteria"] = criteria_out

        # Single-turn / label judge request & response (when not checklist criteria).
        jreq = detail.get("judge_request") or detail.get("judge_prompt")
        if isinstance(jreq, (dict, list)):
            out["judge_prompt"] = json.dumps(jreq, indent=2, ensure_ascii=False)
        elif isinstance(jreq, str):
            out["judge_prompt"] = jreq
        else:
            out["judge_prompt"] = None
        out["judge_completion"] = detail.get("completion")
        out["judge_spec_summary"] = {
            k: params[k]
            for k in ("rubric", "question", "criteria", "reference", "system_prompt", "prompt_template")
            if params.get(k)
        }
    elif kind == "script":
        argv = grader.get("argv") or []
        cmd = " ".join(str(x) for x in argv) if isinstance(argv, list) else str(argv)
        out["identity"] = f"ScriptGrader · {cmd}" if cmd else "ScriptGrader"
        out["grader_mode"] = "script"
        out["command"] = cmd
        out["cwd"] = grader.get("cwd")
        out["exit_code"] = diag.get("exit_code") if "exit_code" in diag else detail.get("exit_code")
        out["stdout"] = diag.get("stdout") or ""
        out["stderr"] = diag.get("stderr") or ""
        out["detail"] = detail
    elif kind == "verifyit":
        out["identity"] = f"VerifyitGrader · {mode or 'default'}"
        sech = params.get("sech_scale")
        out["grader_mode"] = f"verifyit:{mode or 'default'}" + (f" (sech_scale={sech})" if sech is not None else "")
        out["mode"] = mode
        out["parameters"] = params
        out["detail"] = detail
    elif kind == "none":
        reason = grader.get("reason") or "No grader configured"
        out["identity"] = f"NoGrader · {reason}"
        out["grader_mode"] = "none"
        out["detail"] = grader.get("contract") or {}
    else:
        out["identity"] = f"Grader ({kind})"
        out["grader_mode"] = kind
        out["detail"] = detail

    return out


def parse_grader_evidence(
    ev: dict[str, Any] | None,
    meta: dict[str, Any],
    *,
    final_response_text: str = "",
    regrade_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize evidence.parquet + rollout grade into a consistent Grader turn.

    Guarantees the Grader turn's pass_status and reward always agree with the rollout
    header grade, surfacing regrade metadata and superseded original verdicts explicitly.
    """
    rollout_grade = meta.get("grade")
    if meta.get("outcome") in ("infra_error", "unavailable"):
        rollout_grade = None
    rollout_pass = _grade_pass_status(rollout_grade, meta.get("outcome"), meta.get("error_class"))

    if (original_reward := meta.get("length_stop_original_reward")) is not None:
        return {
            "recorded": True,
            "kind": "regraded",
            "identity": "Length stop reward policy",
            "status": meta.get("outcome"),
            "reward": rollout_grade,
            "pass_status": rollout_pass,
            "error": meta.get("error_class"),
            "original_grade": {
                "recorded": True,
                "identity": "Reward before length stop correction",
                "status": meta.get("outcome"),
                "reward": original_reward,
                "pass_status": _grade_pass_status(original_reward, meta.get("outcome")),
            },
        }

    if release := meta.get("grade_overlay_release"):
        old_grade = meta["superseded_grade"]
        old_outcome = meta["superseded_outcome"]
        old_pass = _grade_pass_status(old_grade, old_outcome)
        return {
            "recorded": True,
            "kind": "regraded",
            "identity": "Regraded · Atlas",
            "status": meta["outcome"],
            "reward": rollout_grade,
            "pass_status": rollout_pass,
            "error": meta["error_class"],
            "regrade": {
                "job": release,
                "mode": "Atlas grade overlay",
                "score": rollout_grade,
                "has_regraded_detail": False,
                "grades_differ": rollout_grade != old_grade,
                "verdicts_differ": rollout_pass != old_pass,
            },
            "original_grade": {
                "recorded": True,
                "identity": "Superseded grade",
                "status": old_outcome,
                "reward": old_grade,
                "pass_status": old_pass,
            },
        }

    if not ev:
        if regrade_info:
            mode_label = str(regrade_info.get("mode") or "regraded")
            return {
                "recorded": True,
                "kind": "regraded",
                "identity": f"Regraded · {mode_label}",
                "status": meta.get("outcome") or "graded",
                "reward": rollout_grade,
                "pass_status": rollout_pass,
                "error": meta.get("error_class"),
                "regrade": {
                    "job": regrade_info.get("job") or "regrade",
                    "regraded_at": regrade_info.get("regraded_at") or "",
                    "mode": mode_label,
                    "score": rollout_grade,
                    "formula": regrade_info.get("formula"),
                    "has_regraded_detail": False,
                    "grades_differ": False,
                    "verdicts_differ": False,
                },
                "original_grade": None,
            }
        return {
            "recorded": False,
            "kind": "unknown",
            "identity": "Grader output not recorded",
            "status": meta.get("outcome"),
            "reward": rollout_grade,
            "pass_status": rollout_pass,
            "error": meta.get("error_class"),
        }

    grader = (ev.get("task") or {}).get("grader") or {}
    grade = ev.get("grade") or {}
    failure = grade.get("failure") or ev.get("failure") or {}
    detail = grade.get("detail") if isinstance(grade.get("detail"), dict) else {}

    ev_regrade = ev.get("regrade") if isinstance(ev.get("regrade"), dict) else None
    if ev_regrade is None and isinstance(detail.get("regrade"), dict):
        ev_regrade = detail["regrade"]

    current_ev = _parse_single_grade_record(
        grader,
        grade,
        failure,
        fallback_reward=None,
        fallback_status=meta.get("outcome"),
        fallback_error=meta.get("error_class"),
        final_response_text=final_response_text,
    )

    ev_rew = current_ev.get("reward")
    ev_pass = current_ev.get("pass_status")
    grades_differ = False
    if rollout_grade is not None and ev_rew is not None:
        grades_differ = abs(float(rollout_grade) - float(ev_rew)) > 1e-6
    elif (rollout_grade is None) != (ev_rew is None):
        grades_differ = True
    verdicts_differ = rollout_pass != ev_pass

    # Case 1: evidence.parquet was updated in-place with the regraded detail and agrees with rollout grade.
    if ev_regrade is not None and not grades_differ and not verdicts_differ:
        current_ev["regrade"] = {
            "job": ev_regrade.get("job") or (regrade_info or {}).get("job") or "regrade",
            "regraded_at": ev_regrade.get("regraded_at") or (regrade_info or {}).get("regraded_at") or "",
            "mode": current_ev.get("grader_mode") or (regrade_info or {}).get("mode") or current_ev.get("identity"),
            "score": rollout_grade,
            "reason": ev_regrade.get("reason"),
            "formula": (regrade_info or {}).get("formula"),
            "has_regraded_detail": True,
            "grades_differ": False,
            "verdicts_differ": False,
        }
        orig_grader = ev.get("original_grader") if isinstance(ev.get("original_grader"), dict) else None
        orig_grade = ev.get("original_grade") if isinstance(ev.get("original_grade"), dict) else None
        if orig_grade is not None or orig_grader is not None:
            current_ev["original_grade"] = _parse_single_grade_record(
                orig_grader or {},
                orig_grade or {},
                (orig_grade or {}).get("failure") or {},
                fallback_reward=None,
                fallback_status=None,
                fallback_error=None,
                final_response_text=final_response_text,
            )
        return current_ev

    # Case 2: rollout parquet grade supersedes evidence.parquet (score/verdict differs, or shard was regraded
    # without updating archives/<shard>/evidence.parquet). Never show a disagreeing pass/fail without explanation.
    if grades_differ or verdicts_differ or (regrade_info is not None and ev_regrade is None):
        mode_label = str((regrade_info or {}).get("mode") or "rollout parquet grade")
        job_label = str((regrade_info or {}).get("job") or "post-hoc regrade")
        regraded_at = str((regrade_info or {}).get("regraded_at") or "unknown time")
        return {
            "recorded": True,
            "kind": "regraded",
            "identity": f"Regraded · {mode_label}",
            "status": meta.get("outcome") or "graded",
            "reward": rollout_grade,
            "pass_status": rollout_pass,
            "error": meta.get("error_class"),
            "regrade": {
                "job": job_label,
                "regraded_at": regraded_at,
                "mode": mode_label,
                "score": rollout_grade,
                "formula": (regrade_info or {}).get("formula"),
                "has_regraded_detail": False,
                "grades_differ": grades_differ,
                "verdicts_differ": verdicts_differ,
            },
            "original_grade": current_ev,
        }

    # Case 3: normal — evidence.parquet matches rollout grade.
    return current_ev


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS indexed_files (
                path TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                size INTEGER NOT NULL,
                mtime REAL NOT NULL,
                row_count INTEGER NOT NULL,
                indexed_at REAL
            );

            CREATE TABLE IF NOT EXISTS shards (
                shard_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                teacher TEXT NOT NULL,
                source TEXT NOT NULL,
                region TEXT,
                slot TEXT,
                root TEXT,
                state TEXT NOT NULL,
                in_manifest INTEGER NOT NULL DEFAULT 1,
                manifest_version INTEGER NOT NULL DEFAULT 0,
                rows_written INTEGER NOT NULL DEFAULT 0,
                failures INTEGER NOT NULL DEFAULT 0,
                pending INTEGER NOT NULL DEFAULT 0,
                n_tasks INTEGER NOT NULL DEFAULT 0,
                pass_num INTEGER NOT NULL DEFAULT 1,
                queue_position INTEGER,
                wall_seconds REAL NOT NULL DEFAULT 0.0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                length_stops INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT,
                error TEXT
            );

            CREATE TABLE IF NOT EXISTS rollout_rows (
                parquet_path TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                pool_task_key TEXT NOT NULL,
                teacher TEXT NOT NULL,
                mode TEXT NOT NULL,
                task_id TEXT NOT NULL,
                source TEXT NOT NULL,
                harness TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                shard_revision INTEGER NOT NULL DEFAULT 0,
                stop_reason TEXT,
                outcome TEXT,
                grade REAL,
                error_class TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                turns INTEGER,
                wall_seconds REAL,
                teacher_repo TEXT,
                teacher_revision TEXT,
                teacher_license TEXT,
                task_license TEXT,
                sandbox_org TEXT,
                training_exclusion_reason TEXT,
                PRIMARY KEY (parquet_path, row_index)
            );

            CREATE TABLE IF NOT EXISTS checklist_archive_read (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                read_at REAL NOT NULL,
                readable INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rollouts (
                pool_task_key TEXT NOT NULL,
                teacher TEXT NOT NULL,
                mode TEXT NOT NULL,
                task_id TEXT NOT NULL,
                source TEXT NOT NULL,
                harness TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                parquet_path TEXT NOT NULL,
                stop_reason TEXT,
                outcome TEXT,
                grade REAL,
                error_class TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                turns INTEGER,
                wall_seconds REAL,
                teacher_repo TEXT,
                teacher_revision TEXT,
                teacher_license TEXT,
                task_license TEXT,
                sandbox_org TEXT,
                PRIMARY KEY (pool_task_key, teacher, mode)
            );

            CREATE TABLE IF NOT EXISTS grade_overlays (
                source TEXT NOT NULL,
                teacher TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                pool_task_key TEXT NOT NULL,
                task_id TEXT NOT NULL,
                canonical_grade REAL,
                canonical_outcome TEXT NOT NULL,
                canonical_error_class TEXT,
                superseded_grade REAL,
                superseded_outcome TEXT,
                current_base_grade REAL,
                current_base_outcome TEXT,
                current_stop_reason TEXT,
                current_completion_tokens INTEGER,
                match_status TEXT NOT NULL,
                release TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'chat',
                current_parquet_path TEXT,
                current_row_index INTEGER,
                current_parquet_mtime REAL,
                PRIMARY KEY (source, teacher, shard_id, pool_task_key, task_id)
            );

            CREATE INDEX IF NOT EXISTS idx_rollout_rows_key ON rollout_rows(pool_task_key, teacher, mode);
            CREATE INDEX IF NOT EXISTS idx_rollout_rows_shard ON rollout_rows(shard_id);
            CREATE INDEX IF NOT EXISTS idx_rollouts_teacher ON rollouts(teacher);
            CREATE INDEX IF NOT EXISTS idx_rollouts_source ON rollouts(source);
            CREATE INDEX IF NOT EXISTS idx_rollouts_mode ON rollouts(mode);
            CREATE INDEX IF NOT EXISTS idx_rollouts_stop ON rollouts(stop_reason);
            CREATE INDEX IF NOT EXISTS idx_rollouts_task_id ON rollouts(task_id);
            CREATE INDEX IF NOT EXISTS idx_rollouts_key ON rollouts(pool_task_key);
            CREATE INDEX IF NOT EXISTS idx_shards_teacher ON shards(teacher);
            CREATE INDEX IF NOT EXISTS idx_shards_mode ON shards(mode);
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(shards)")}
        if "in_manifest" not in cols:
            conn.execute("ALTER TABLE shards ADD COLUMN in_manifest INTEGER NOT NULL DEFAULT 1")
        if "manifest_version" not in cols:
            conn.execute("ALTER TABLE shards ADD COLUMN manifest_version INTEGER NOT NULL DEFAULT 0")
        if "queue_position" not in cols:
            conn.execute("ALTER TABLE shards ADD COLUMN queue_position INTEGER")
        indexed_cols = {r[1] for r in conn.execute("PRAGMA table_info(indexed_files)")}
        if "indexed_at" not in indexed_cols:
            conn.execute("ALTER TABLE indexed_files ADD COLUMN indexed_at REAL")
        overlay_cols = {row[1] for row in conn.execute("PRAGMA table_info(grade_overlays)")}
        for column, data_type in zip(
            GRADE_OVERLAY_ATTEMPT_COLUMNS, ("TEXT NOT NULL DEFAULT 'chat'", "TEXT", "INTEGER", "REAL"), strict=True
        ):
            if column not in overlay_cols:
                conn.execute(f"ALTER TABLE grade_overlays ADD COLUMN {column} {data_type}")
        raw_cols = {row[1] for row in conn.execute("PRAGMA table_info(rollout_rows)")}
        if "training_exclusion_reason" not in raw_cols:
            conn.execute("ALTER TABLE rollout_rows ADD COLUMN training_exclusion_reason TEXT")
        rollout_cols = {row[1] for row in conn.execute("PRAGMA table_info(rollouts)")}
        for column, data_type in (
            ("superseded_grade", "REAL"),
            ("superseded_outcome", "TEXT"),
            ("grade_overlay_release", "TEXT"),
            ("length_stop_original_reward", "REAL"),
            ("training_exclusion_reason", "TEXT"),
        ):
            if column not in rollout_cols:
                conn.execute(f"ALTER TABLE rollouts ADD COLUMN {column} {data_type}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_visible_regrades ON rollouts(source) WHERE grade_overlay_release IS NOT NULL"
        )
        # If upgrading a pre-rollout_rows DB, force a clean reindex so rollout_rows is populated.
        has_indexed = conn.execute("SELECT 1 FROM indexed_files LIMIT 1").fetchone() is not None
        has_raw = conn.execute("SELECT 1 FROM rollout_rows LIMIT 1").fetchone() is not None
        if has_indexed and not has_raw:
            conn.execute("DELETE FROM indexed_files")


def _init_attempt_db(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS open_archive_index (
                path TEXT PRIMARY KEY,
                commit_sequence INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS open_attempt_index (
                archive_path TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                source_row TEXT NOT NULL,
                trial INTEGER NOT NULL,
                retry INTEGER NOT NULL,
                teacher TEXT NOT NULL,
                mode TEXT NOT NULL,
                object_at REAL NOT NULL,
                indexed_at REAL NOT NULL,
                PRIMARY KEY (archive_path, source_row, trial, retry)
            );
            CREATE INDEX IF NOT EXISTS open_attempt_object_time ON open_attempt_index (object_at);
            """
        )


_SHARD_VERSION_PREFIX_RE = re.compile(r"^(?:hublot-)?v(\d+)(?:[-_]|$)")
_SHARD_REVISION_R_RE = re.compile(r"(?:^|[-_])r(\d+)(?:[-_]|$)")


def _shard_revision(shard_id: str) -> int:
    """Extract numeric shard revision for deterministic precedence (e.g. v47-... -> 47, r4 -> 4)."""
    m = _SHARD_VERSION_PREFIX_RE.match(shard_id)
    if m:
        return int(m.group(1))
    m = _SHARD_REVISION_R_RE.search(shard_id)
    if m:
        return int(m.group(1))
    return 0


def _file_stat(path: StoragePath) -> tuple[int, float]:
    size = int(path.size())
    mtime = path.mtime().timestamp()
    return size, mtime


def _listed_objects(directory: StoragePath) -> list[dict[str, Any]]:
    fs, key = url_to_fs(str(directory))
    fs.invalidate_cache(key)
    try:
        return fs.ls(key, detail=True)
    except FileNotFoundError:
        return []


def _list_shard_json_versions(directory: StoragePath) -> list[tuple[StoragePath, str | None]]:
    """List JSON documents with any object version supplied by the backend."""
    versions = []
    for item in _listed_objects(directory):
        name = item["name"].rsplit("/", 1)[-1]
        if item.get("type") == "file" and name.endswith(".json"):
            versions.append((directory / name, item.get("ETag")))
    return versions


def _list_parquet_versions(directory: StoragePath) -> list[tuple[StoragePath, int, float]]:
    versions = []
    for item in _listed_objects(directory):
        name = item["name"].rsplit("/", 1)[-1]
        if item.get("type") != "file" or not name.endswith(".parquet"):
            continue
        path = directory / name
        modified = item.get("LastModified")
        size, mtime = (int(item["size"]), modified.timestamp()) if modified is not None else _file_stat(path)
        versions.append((path, size, mtime))
    return versions


def _teacher_lag(rows: list[sqlite3.Row], *, sample_unit: str) -> dict[str, Any]:
    samples: dict[str, list[float]] = {teacher: [] for teacher in TEACHER_ORDER}
    for row in rows:
        samples.setdefault(row["teacher"], []).append(max(0, row["indexed_at"] - row["object_at"]))
    result = {}
    for teacher, seconds in samples.items():
        seconds.sort()
        count = len(seconds)
        result[teacher] = {
            "sample_unit": sample_unit,
            "samples": count,
            "p50_seconds": round(seconds[math.ceil(count * 0.5) - 1], 1) if count else None,
            "p95_seconds": round(seconds[math.ceil(count * 0.95) - 1], 1) if count else None,
            "over_15_minutes": sum(value > LAG_LIMIT_SECONDS for value in seconds),
        }
    return result


def _archive_model_teacher(view: ReadView) -> str:
    run = view.read_blob(RUN_OBJECT)
    name = json.loads(run).get("config", {}).get("model", {}).get("name", "") if run else ""
    normalized = normalize_teacher(name)
    if normalized in TEACHER_ORDER:
        return normalized
    label = name.casefold().removeprefix("teacher-")
    for teacher in TEACHER_ORDER:
        family = teacher.removeprefix("amazon-").partition("-")[0]
        if label.startswith((teacher, f"{family}-")) or label == family:
            return teacher
    return "unknown"


def _read_open_attempts(
    directory: str,
    mode: str,
    committed_after: int,
    teachers: dict[str, str],
) -> tuple[int, list[tuple[str, str, str, int, int, str, str, float]]] | None:
    try:
        view = ReadView(directory, cache_bytes=1024 * 1024)
        token = view.token
        if token is None or token.sequence == committed_after:
            return None
        if token.sequence < committed_after:
            committed_after = -1
        rows = []
        model_teacher = None
        objects = view.list_shards(ATTEMPTS_TABLE)
        if any(obj.row_commit_upper_bound > committed_after for obj in objects):
            columns = ("source_row", "trial", "retry", "phase")
            shard_batches = view.shard_batches(ATTEMPTS_TABLE, columns=columns, batch_size=256)
            for obj, batches in zip(objects, shard_batches, strict=True):
                if obj.row_commit_upper_bound <= committed_after:
                    continue
                finished = [row for batch in batches for row in batch.rows.to_pylist() if row["phase"] == "finished"]
                if not finished:
                    continue
                object_at = StoragePath(obj.path).mtime().timestamp()
                for row in finished:
                    source_row = row["source_row"]
                    shard_id = source_row.rpartition(":")[0]
                    if model_teacher is None:
                        model_teacher = _archive_model_teacher(view)
                    teacher = model_teacher
                    if teacher == "unknown":
                        teacher = teachers.get(shard_id) or normalize_teacher(None, shard_id)
                    rows.append((directory, shard_id, source_row, row["trial"], row["retry"], teacher, mode, object_at))
        return token.sequence, rows
    except FileNotFoundError:
        # The publisher may pack and remove this archive while the scan is reading it.
        return None


def _source_from_shard_id(shard_id: str, shard_sources: dict[str, str]) -> str:
    if shard_id in shard_sources:
        return shard_sources[shard_id]
    parts = shard_id.split("__")
    if parts:
        raw = re.sub(r"^p\d+-", "", parts[0])
        return raw
    return "unknown"


def canonical_chat_parent(shard_id: str, manifests: dict[str, dict[str, Any]], teacher: str) -> str | None:
    """Resolve a published chat split or continuation to the matching canonical parent."""
    parent = shard_id
    while parent not in manifests:
        prefix, _, suffix = parent.rpartition("--")
        if not prefix or not CHAT_CHILD_REVISION.fullmatch(suffix):
            return None
        parent = prefix
    assigned = manifests[parent]
    return parent if assigned["mode"] == "chat" and assigned["teacher"] == teacher else None


def checklist_archive_coverage(conn: sqlite3.Connection) -> dict[tuple[str, str], dict[str, str | None]]:
    """Read usable task presence. A null owner represents a numeric grade."""
    coverage: dict[tuple[str, str], dict[str, str | None]] = defaultdict(dict)
    for row in conn.execute(
        """
        SELECT teacher, mode, pool_task_key, shard_id, typeof(grade) IN ('integer', 'real') AS graded
        FROM rollouts
        WHERE outcome IS NULL OR outcome NOT IN ('infra_error', 'unavailable', 'invalid_task')
        """
    ):
        coverage[row["teacher"], row["mode"]][row["pool_task_key"]] = None if row["graded"] else row["shard_id"]
    return coverage


@dataclass
class RefreshStatus:
    indexing: bool = False
    last_refresh_at: str | None = None
    last_refresh_seconds: float = 0.0
    last_error: str | None = None
    refresh_count: int = 0
    parquets_indexed_last: int = 0


class SeedRolloutStore:
    """Incremental S3-backed SQLite store for #155 seed-task rollouts."""

    def __init__(
        self,
        *,
        db_path: Path,
        nonagentic_root: str = DEFAULT_NONAGENTIC_ROOT,
        agentic_root: str = DEFAULT_AGENTIC_ROOT,
        shard_sources_path: Path | None = None,
        grade_overlay_manifest: str | None = None,
        legacy_grade_cutoffs: Mapping[str, float] | None = None,
        refresh_interval: int = 120,
        configure_s3: bool = True,
    ) -> None:
        self.db_path = db_path
        self.nonagentic_root = nonagentic_root
        self.agentic_root = agentic_root
        self.grade_overlay_manifest = grade_overlay_manifest
        self.legacy_grade_cutoffs = dict(legacy_grade_cutoffs or {})
        self.refresh_interval = refresh_interval
        self.shard_sources: dict[str, str] = {}
        if shard_sources_path is not None and shard_sources_path.exists():
            try:
                self.shard_sources = json.loads(shard_sources_path.read_text())
                logger.info("Loaded %d shard->source mappings from %s", len(self.shard_sources), shard_sources_path)
            except Exception as err:
                logger.warning("Could not load shard_sources.json: %s", err)

        if configure_s3:
            configure_coreweave_s3()

        _init_db(self.db_path)
        self._attempt_db_path = self.db_path.with_suffix(".attempts.sqlite3")
        _init_attempt_db(self._attempt_db_path)
        self._lag_monitoring_since = time.time()
        self._refresh_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._row_cache: OrderedDict[tuple[int, str, int], dict[str, Any]] = OrderedDict()
        self._row_cache_max = 32
        self._row_cache_generation = 0
        self._evidence_cache: OrderedDict[tuple[str, str], dict[str, Any] | None] = OrderedDict()
        self._evidence_cache_max = 32
        self._regrade_by_shard: dict[str, dict[str, Any]] = {}
        self._grade_overlay_digest: str | None = None
        self._manifest_info: dict[str, Any] = {}
        self._last_manifest_signature: tuple[Any, ...] | None = None
        self._shard_json_cache: dict[StoragePath, tuple[str, dict[str, Any]]] = {}
        self._checklist_shard_json_cache: dict[StoragePath, tuple[str, dict[str, Any]]] = {}
        self._source_sample_checks: dict[str, dict[str, Any]] = {}
        self._status = RefreshStatus()
        self._stop_event = threading.Event()
        self._bg_thread: threading.Thread | None = None
        self._attempt_thread: threading.Thread | None = None
        self._attempt_status: dict[str, Any] = {}

    def _connect(self, db_path: Path | None = None) -> sqlite3.Connection:
        conn = sqlite3.connect(db_path or self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def indexed_task_keys(self, teacher: str, keys: list[str]) -> list[str]:
        """Return requested keys with any indexed result for this teacher across modes."""
        restricted = ", ".join("?" for _ in AGGREGATE_ONLY_SOURCES)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT rollouts.pool_task_key
                FROM json_each(?) AS requested
                JOIN rollout_rows AS rollouts ON rollouts.pool_task_key = requested.value
                WHERE rollouts.teacher = ? AND rollouts.source NOT IN ({restricted})
                ORDER BY rollouts.pool_task_key
                """,
                [json.dumps(keys), teacher, *AGGREGATE_ONLY_SOURCES],
            ).fetchall()
        return [row["pool_task_key"] for row in rows]

    def claimable_agentic_shards(
        self, teacher: str, manifest_version: int, remaining_states: Mapping[str, str]
    ) -> list[dict[str, Any]]:
        """Order remaining canonical checklist shards using indexed assignment metadata."""
        restricted = ", ".join("?" for _ in AGGREGATE_ONLY_SOURCES)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT shards.shard_id, source, remaining.value AS state, shards.root, n_tasks,
                       rows_written, pass_num, queue_position
                FROM json_each(?) AS remaining
                JOIN shards ON shards.shard_id = remaining.key
                WHERE teacher = ? AND manifest_version = ? AND mode = 'agentic' AND in_manifest = 1
                  AND source NOT IN ({restricted})
                ORDER BY CASE WHEN remaining.value = 'partial' THEN 0 ELSE 1 END,
                         pass_num, queue_position NULLS LAST, shards.shard_id
                """,
                [json.dumps(remaining_states), teacher, manifest_version, *AGGREGATE_ONLY_SOURCES],
            ).fetchall()
        return [dict(row) for row in rows]

    def status_dict(self) -> dict[str, Any]:
        return {
            "indexing": self._status.indexing,
            "last_refresh_at": self._status.last_refresh_at,
            "last_refresh_seconds": round(self._status.last_refresh_seconds, 2),
            "last_error": self._status.last_error,
            "refresh_count": self._status.refresh_count,
            "parquets_indexed_last": self._status.parquets_indexed_last,
            "nonagentic_root": self.nonagentic_root,
            "agentic_root": self.agentic_root,
        }

    def start_background_refresh(self) -> None:
        if self._bg_thread is not None:
            return

        def _loop() -> None:
            if self._status.last_refresh_at is not None:
                self._stop_event.wait(self.refresh_interval)
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    self.refresh()
                except Exception as err:
                    logger.exception("Background refresh failed: %s", err)
                delay = min(self.refresh_interval, max(0, 300 - (time.monotonic() - started)))
                self._stop_event.wait(delay)

        self._bg_thread = threading.Thread(target=_loop, name="hublot155-refresh", daemon=True)
        self._bg_thread.start()

        def _attempt_loop() -> None:
            while not self._stop_event.is_set():
                try:
                    self.refresh_open_attempts()
                except Exception as err:
                    self._attempt_status = self._attempt_status | {"last_error": str(err)}
                    logger.exception("Open-attempt index refresh failed: %s", err)
                self._stop_event.wait(self.refresh_interval)

        self._attempt_thread = threading.Thread(target=_attempt_loop, name="hublot155-attempts", daemon=True)
        self._attempt_thread.start()

    def refresh_open_attempts(self) -> None:
        """Index finalized attempt metadata from both roots, including active shards."""
        started = time.monotonic()
        archives = {}
        for root, mode in ((self.nonagentic_root, "chat"), (self.agentic_root, "agentic")):
            parent = StoragePath(root) / "archives"
            for entry in _listed_objects(parent):
                name = entry["name"].rsplit("/", 1)[-1]
                if entry.get("type") == "directory" and OPEN_ARCHIVE_RE.fullmatch(name):
                    archives[str(parent / name)] = mode

        with self._connect(self._attempt_db_path) as conn:
            checkpoints = dict(conn.execute("SELECT path, commit_sequence FROM open_archive_index"))
        with self._connect() as conn:
            teachers = dict(conn.execute("SELECT shard_id, teacher FROM shards"))
        new_rows = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=12) as pool, self._connect(self._attempt_db_path) as conn:
            pending = {
                pool.submit(_read_open_attempts, path, mode, checkpoints.get(path, -1), teachers): path
                for path, mode in archives.items()
            }
            for future in as_completed(pending):
                path = pending[future]
                try:
                    result = future.result()
                except Exception:
                    failed += 1
                    logger.exception("Could not index attempt metadata at %s", path)
                    continue
                if result is None:
                    continue
                sequence, rows = result
                indexed_at = time.time()
                insert = conn.executemany(
                    """
                    INSERT OR IGNORE INTO open_attempt_index (
                        archive_path, shard_id, source_row, trial, retry, teacher, mode, object_at, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(*row, indexed_at) for row in rows],
                )
                conn.execute("INSERT OR REPLACE INTO open_archive_index VALUES (?, ?)", (path, sequence))
                conn.commit()
                new_rows += insert.rowcount
            departed = checkpoints.keys() - archives.keys()
            conn.executemany("DELETE FROM open_archive_index WHERE path = ?", [(path,) for path in departed])
            conn.execute(
                "DELETE FROM open_attempt_index WHERE object_at < ?",
                (time.time() - 24 * LAG_WINDOW_SECONDS,),
            )
            conn.commit()
        self._attempt_status = {
            "last_scan_at": datetime.now(UTC).isoformat(),
            "last_scan_seconds": round(time.monotonic() - started, 2),
            "archives_scanned": len(archives),
            "archives_failed": failed,
            "attempts_observed": new_rows,
            "last_error": f"{failed} archive reads failed" if failed else None,
        }
        logger.info("Open-attempt refresh: %s", self._attempt_status)

    def trigger_refresh_async(self) -> bool:
        if self._status.indexing:
            return False
        t = threading.Thread(target=self.refresh, name="hublot155-refresh-manual", daemon=True)
        t.start()
        return True

    def _read_json_safe(self, path: StoragePath) -> dict[str, Any] | None:
        try:
            return json.loads(path.read_text())
        except Exception as err:
            logger.debug("Skipping unreadable state file %s: %s", path, err)
            return None

    def _read_shard_json(
        self, path: StoragePath, listed_version: str | None, *, strict: bool = False
    ) -> tuple[dict[str, Any] | None, str | None]:
        if listed_version is not None:
            try:
                value = conditional_object(str(path)).read()
                if value is not None:
                    # Cache the version returned by the read, including an overwrite after the listing.
                    return json.loads(value.data), value.version
                return None, None
            except Exception as err:
                if strict:
                    raise
                logger.debug("Could not read versioned shard state %s: %s", path, err)
        if strict:
            try:
                return json.loads(path.read_text()), None
            except FileNotFoundError:
                return None, None
        return self._read_json_safe(path), None

    def _collect_shard_states(self, *, strict: bool = False) -> dict[str, dict[str, Any]]:
        """Merge chat state and agentic ledger documents, reusing unchanged object versions."""
        shards_by_id: dict[str, dict[str, Any]] = {}
        files: list[tuple[StoragePath, str | None, str]] = []
        na_state_dir = StoragePath(self.nonagentic_root) / "state"
        try:
            for slot in _listed_objects(na_state_dir):
                if slot.get("type") != "directory":
                    continue
                slot_dir = na_state_dir / slot["name"].rsplit("/", 1)[-1]
                try:
                    files.extend((path, version, "chat") for path, version in _list_shard_json_versions(slot_dir))
                except Exception as err:
                    if strict:
                        raise
                    logger.debug("Could not list chat slot state %s: %s", slot_dir, err)
        except Exception as err:
            if strict:
                raise
            logger.warning("Could not list nonagentic state dir: %s", err)

        ag_ledger_dir = StoragePath(self.agentic_root) / "ledger"
        try:
            files.extend((path, version, "agentic") for path, version in _list_shard_json_versions(ag_ledger_dir))
        except Exception as err:
            if strict:
                raise
            logger.warning("Could not list agentic ledger dir: %s", err)

        def _merge(doc: dict[str, Any], mode: str) -> None:
            shard_id = str(doc.get("shard_id") or "")
            if not shard_id:
                return
            teacher = normalize_teacher(doc.get("teacher"), shard_id)
            source = str(doc.get("source") or _source_from_shard_id(shard_id, self.shard_sources))
            state = str(doc.get("state") or "running")
            updated_at = str(doc.get("updated_at") or "")
            entry = {
                "shard_id": shard_id,
                "mode": mode,
                "teacher": teacher,
                "source": source,
                "region": doc.get("region"),
                "slot": doc.get("slot"),
                "root": doc.get("root"),
                "state": state,
                "rows_written": int(doc.get("rows_written") or 0),
                "failures": int(doc.get("failures") or 0),
                "pending": int(doc.get("pending") or 0),
                "n_tasks": int(doc.get("n_tasks") or doc.get("tasks") or 0),
                "pass_num": int(doc.get("pass") or 1),
                "wall_seconds": float(doc.get("wall_seconds") or 0.0),
                "prompt_tokens": int(doc.get("prompt_tokens") or 0),
                "completion_tokens": int(doc.get("completion_tokens") or 0),
                "length_stops": int(doc.get("length_stops") or 0),
                "updated_at": updated_at,
                "error": doc.get("error"),
            }
            prev = shards_by_id.get(shard_id)
            if prev is None:
                shards_by_id[shard_id] = entry
                return
            # Prefer higher state rank if one is complete; otherwise newer updated_at.
            prev_key = (STATE_RANK.get(prev["state"], 0), prev["rows_written"], prev["updated_at"])
            new_key = (STATE_RANK.get(entry["state"], 0), entry["rows_written"], entry["updated_at"])
            if new_key >= prev_key:
                shards_by_id[shard_id] = entry

        previous_cache = self._checklist_shard_json_cache if strict else self._shard_json_cache
        cache = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            pending = {}
            for path, version, mode in files:
                cached = previous_cache.get(path)
                if cached is not None and cached[0] == version:
                    cache[path] = cached
                    _merge(cached[1], mode)
                else:
                    pending[pool.submit(self._read_shard_json, path, version, strict=strict)] = (path, mode)
            for future in as_completed(pending):
                path, mode = pending[future]
                doc, version = future.result()
                if doc:
                    _merge(doc, mode)
                    if version is not None:
                        cache[path] = (version, doc)

        if strict:
            self._checklist_shard_json_cache = cache
        else:
            self._shard_json_cache = cache
        logger.info("Shard state scan: %d listed, %d object reads", len(files), len(pending))
        return shards_by_id

    def _read_parquet_meta(self, path: StoragePath, mode: str) -> tuple[str, str, int, float, list[tuple[Any, ...]]]:
        size, mtime = _file_stat(path)
        shard_id = path.name.removesuffix(".parquet")
        with path.open("rb") as stream:
            pf = pq.ParquetFile(stream)
            available = set(pf.schema_arrow.names)
            cols = [c for c in META_COLUMNS if c in available]
            table = pf.read(columns=cols)
        n = table.num_rows
        if n == 0:
            return str(path), shard_id, size, mtime, []
        col_data = {c: table.column(c).to_pylist() for c in cols}
        rows: list[tuple[Any, ...]] = []
        path_str = str(path)
        for i in range(n):
            sid = col_data.get("shard_id", [shard_id] * n)[i] or shard_id
            teacher_repo = col_data.get("teacher_repo", [None] * n)[i]
            teacher = normalize_teacher(teacher_repo, sid)
            harness = col_data.get("harness", [mode] * n)[i] or ("chat" if mode == "chat" else "pi")
            row_mode = infer_mode_from_harness(harness, mode)
            task_id = str(col_data.get("task_id", [""] * n)[i] or "")
            pool_task_key = str(col_data.get("pool_task_key", [task_id] * n)[i] or task_id)
            source = str(col_data.get("source", [""] * n)[i] or _source_from_shard_id(sid, self.shard_sources))
            rows.append(
                (
                    path_str,
                    i,
                    pool_task_key,
                    teacher,
                    row_mode,
                    task_id,
                    source,
                    harness,
                    sid,
                    max(_shard_revision(sid), _shard_revision(shard_id)),
                    col_data.get("stop_reason", [None] * n)[i],
                    col_data.get("outcome", [None] * n)[i],
                    col_data.get("grade", [None] * n)[i],
                    col_data.get("error_class", [None] * n)[i],
                    col_data.get("prompt_tokens", [None] * n)[i],
                    col_data.get("completion_tokens", [None] * n)[i],
                    col_data.get("turns", [None] * n)[i],
                    col_data.get("wall_seconds", [None] * n)[i],
                    teacher_repo,
                    col_data.get("teacher_revision", [None] * n)[i],
                    col_data.get("teacher_license", [None] * n)[i],
                    col_data.get("task_license", [None] * n)[i],
                    col_data.get("sandbox_org", [None] * n)[i],
                    col_data.get("training_exclusion_reason", [None] * n)[i],
                )
            )
        return path_str, shard_id, size, mtime, rows

    def _collect_regrade_metadata(self) -> dict[str, dict[str, Any]]:
        """Read known post-hoc regrade reports from S3 so superseded evidence is explained."""
        out: dict[str, dict[str, Any]] = {}
        specs = (
            (
                "adme_regrade_report.json",
                "/benfeuer/seed-chat-fix-adme-regrade",
                "verifyit:numeric (sech_scale=3.0)",
                "shard",
            ),
            (
                "adtec_regrade_report.json",
                "/benfeuer/seed-chat-fix-fuzzed-regrade-4",
                "judge:checklist (zai-org/GLM-5.3-Flash)",
                "shard_file",
            ),
        )
        root = StoragePath(self.nonagentic_root)
        for fname, default_job, default_mode, shard_key in specs:
            p = root / fname
            try:
                if not p.exists():
                    continue
                _, mtime = _file_stat(p)
                regraded_at = (
                    datetime.fromtimestamp(mtime, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
                    if mtime > 0
                    else "2026-12-23 UTC"
                )
                doc = json.loads(p.read_text())
                formula = doc.get("formula")
                for entry in doc.get("shards") or []:
                    if not isinstance(entry, dict):
                        continue
                    raw_name = str(entry.get(shard_key) or entry.get("shard") or entry.get("shard_file") or "")
                    sid = raw_name.removesuffix(".parquet")
                    if not sid:
                        continue
                    out[sid] = {
                        "job": default_job,
                        "regraded_at": regraded_at,
                        "mode": default_mode,
                        "formula": formula,
                        "source_report": fname,
                    }
            except Exception as err:
                logger.debug("Skipping regrade report %s: %s", fname, err)
        return out

    def _collect_manifest_shards(self, *, strict: bool = False) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        """Read production queue manifests for chat and agentic (latest manifest.v<N>.parquet).

        Returns (manifest_shards_by_id, manifest_info).
        """
        manifest_shards: dict[str, dict[str, Any]] = {}
        info: dict[str, Any] = {
            "chat_manifest": None,
            "chat_manifest_shards": 0,
            "chat_manifest_tasks": 0,
            "agentic_manifest": None,
            "agentic_manifest_shards": 0,
            "agentic_manifest_tasks": 0,
        }

        # 1. Chat manifest: highest shards.chat.graded.v<N>.parquet (fallback: shards.chat.graded.parquet)
        chat_root = StoragePath(self.nonagentic_root)
        chat_manifest: StoragePath | None = None
        chat_manifest_version = 1
        try:
            if chat_root.exists():
                versioned_chat: list[tuple[int, StoragePath]] = []
                fallback_chat: StoragePath | None = None
                for p in chat_root.ls():
                    name = str(p).split("/")[-1]
                    m = re.match(r"^shards\.chat\.graded\.v(\d+)\.parquet$", name)
                    if m:
                        versioned_chat.append((int(m.group(1)), p))
                    elif name == "shards.chat.graded.parquet":
                        fallback_chat = p
                if versioned_chat:
                    versioned_chat.sort(key=lambda x: x[0])
                    chat_manifest_version, chat_manifest = versioned_chat[-1]
                else:
                    chat_manifest = fallback_chat
        except Exception as err:
            if strict:
                raise
            logger.warning("Could not scan chat manifests in %s: %s", chat_root, err)

        try:
            if chat_manifest is not None and chat_manifest.exists():
                with chat_manifest.open("rb") as f:
                    pf = pq.ParquetFile(f)
                    avail = set(pf.schema_arrow.names)
                    cols = [
                        c
                        for c in (
                            "shard_id",
                            "teacher",
                            "teacher_repo",
                            "source",
                            "task_keys",
                            "n_tasks",
                            "region",
                            "pass",
                            "queue_position",
                        )
                        if c in avail
                    ]
                    tbl = pf.read(columns=cols)
                c_data = {c: tbl.column(c).to_pylist() for c in cols}
                n = tbl.num_rows
                chat_tasks = 0
                for i in range(n):
                    sid = str(c_data.get("shard_id", [""] * n)[i] or "")
                    if not sid:
                        continue
                    t_raw = c_data.get("teacher", [None] * n)[i] or c_data.get("teacher_repo", [None] * n)[i]
                    teacher = normalize_teacher(t_raw, sid)
                    source = str(c_data.get("source", [""] * n)[i] or _source_from_shard_id(sid, self.shard_sources))
                    task_keys = c_data["task_keys"][i] if "task_keys" in c_data else None
                    nt = len(task_keys) if task_keys is not None else int(c_data.get("n_tasks", [0] * n)[i] or 0)
                    qp = c_data.get("queue_position", [None] * n)[i]
                    chat_tasks += nt
                    manifest_shards[sid] = {
                        "shard_id": sid,
                        "mode": "chat",
                        "teacher": teacher,
                        "source": source,
                        "region": c_data.get("region", [None] * n)[i],
                        "slot": None,
                        "root": self.nonagentic_root,
                        "state": "not_started",
                        "in_manifest": 1,
                        "manifest_version": chat_manifest_version,
                        "rows_written": 0,
                        "failures": 0,
                        "pending": nt,
                        "n_tasks": nt,
                        "task_keys": task_keys,
                        "pass_num": int(c_data.get("pass", [1] * n)[i] or 1),
                        "queue_position": int(qp) if qp is not None else None,
                        "wall_seconds": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "length_stops": 0,
                        "updated_at": "",
                        "error": None,
                    }
                info["chat_manifest"] = str(chat_manifest)
                info["chat_manifest_shards"] = n
                info["chat_manifest_tasks"] = chat_tasks
                logger.info("Loaded chat manifest %s: %d shards, %d tasks", chat_manifest, n, chat_tasks)
        except Exception as err:
            if strict:
                raise
            logger.warning("Could not read chat manifest %s: %s", chat_manifest, err)

        # 2. Agentic manifest: highest manifest.v<N>.parquet (fallback: manifest.parquet)
        #    plus any discovered enigma-ultracyber-r<N>/manifest.*.parquet lineage manifests.
        ag_root = StoragePath(self.agentic_root)
        ag_manifest: StoragePath | None = None
        ag_manifest_version = 1
        enigma_dirs: list[tuple[int, StoragePath]] = []
        try:
            if ag_root.exists():
                versioned: list[tuple[int, StoragePath]] = []
                fallback: StoragePath | None = None
                for p in ag_root.ls():
                    name = str(p).rstrip("/").split("/")[-1]
                    m = re.match(r"^manifest\.v(\d+)\.parquet$", name)
                    if m:
                        versioned.append((int(m.group(1)), p))
                    elif name == "manifest.parquet":
                        fallback = p
                    else:
                        em = EXTRA_AGENTIC_MANIFEST_DIR_RE.match(name)
                        if em:
                            enigma_dirs.append((int(em.group(1)), p))
                if versioned:
                    versioned.sort(key=lambda x: x[0])
                    ag_manifest_version, ag_manifest = versioned[-1]
                else:
                    ag_manifest = fallback
        except Exception as err:
            if strict:
                raise
            logger.warning("Could not scan agentic manifests in %s: %s", ag_root, err)

        ag_manifests_to_load: list[tuple[StoragePath, int]] = []
        if ag_manifest is not None:
            ag_manifests_to_load.append((ag_manifest, ag_manifest_version))
        for r_ver, edir in sorted(enigma_dirs, key=lambda x: x[0], reverse=True):
            try:
                for p in sorted(edir.ls(), key=str):
                    name = str(p).split("/")[-1]
                    if name.startswith("manifest.") and name.endswith(".parquet"):
                        ag_manifests_to_load.append((p, r_ver))
            except Exception as err:
                if strict:
                    raise
                logger.debug("Skipping extra agentic manifest dir %s: %s", edir, err)

        extra_manifest_entries: list[dict[str, Any]] = []
        total_ag_shards = 0
        total_ag_tasks = 0
        for m_idx, (mp, m_version) in enumerate(ag_manifests_to_load):
            try:
                with mp.open("rb") as f:
                    pf = pq.ParquetFile(f)
                    avail = set(pf.schema_arrow.names)
                    cols = [
                        c
                        for c in (
                            "shard_id",
                            "teacher",
                            "teacher_repo",
                            "source",
                            "task_keys",
                            "n_tasks",
                            "region",
                            "pass",
                            "queue_position",
                        )
                        if c in avail
                    ]
                    tbl = pf.read(columns=cols)
                a_data = {c: tbl.column(c).to_pylist() for c in cols}
                n = tbl.num_rows
                added_shards = 0
                added_tasks = 0
                for i in range(n):
                    sid = str(a_data.get("shard_id", [""] * n)[i] or "")
                    if not sid or sid in manifest_shards:
                        continue
                    t_raw = a_data.get("teacher", [None] * n)[i] or a_data.get("teacher_repo", [None] * n)[i]
                    teacher = normalize_teacher(t_raw, sid)
                    source = str(a_data.get("source", [""] * n)[i] or _source_from_shard_id(sid, self.shard_sources))
                    tk = a_data.get("task_keys", [None] * n)[i]
                    nt = len(tk) if isinstance(tk, list) else int(a_data.get("n_tasks", [0] * n)[i] or 0)
                    qp = a_data.get("queue_position", [None] * n)[i]
                    added_shards += 1
                    added_tasks += nt
                    manifest_shards[sid] = {
                        "shard_id": sid,
                        "mode": "agentic",
                        "teacher": teacher,
                        "source": source,
                        "region": a_data.get("region", [None] * n)[i],
                        "slot": None,
                        "root": self.agentic_root,
                        "state": "not_started",
                        "in_manifest": 1,
                        "manifest_version": m_version,
                        "rows_written": 0,
                        "failures": 0,
                        "pending": nt,
                        "n_tasks": nt,
                        "task_keys": tk,
                        "pass_num": int(a_data.get("pass", [1] * n)[i] or 1),
                        "queue_position": int(qp) if qp is not None else None,
                        "wall_seconds": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "length_stops": 0,
                        "updated_at": "",
                        "error": None,
                    }
                total_ag_shards += added_shards
                total_ag_tasks += added_tasks
                if m_idx == 0 and ag_manifest is not None:
                    info["agentic_manifest"] = str(mp)
                else:
                    extra_manifest_entries.append(
                        {
                            "mode": "agentic",
                            "root": self.agentic_root,
                            "manifest": str(mp),
                            "manifest_shards": added_shards,
                            "manifest_tasks": added_tasks,
                        }
                    )
                logger.info("Loaded agentic manifest %s: %d shards (%d new), %d tasks", mp, n, added_shards, added_tasks)
            except Exception as err:
                if strict:
                    raise
                logger.warning("Could not read agentic manifest %s: %s", mp, err)

        info["agentic_manifest_shards"] = total_ag_shards
        info["agentic_manifest_tasks"] = total_ag_tasks
        info["extra_manifests"] = extra_manifest_entries

        if strict and (
            not info["chat_manifest"]
            or not info["agentic_manifest"]
            or any(not shard["task_keys"] for shard in manifest_shards.values())
        ):
            raise ValueError("Canonical manifests are missing shard assignments or task keys")
        return manifest_shards, info

    def _read_grade_overlay(self) -> tuple[str | None, list[tuple[Any, ...]]] | None:
        directory = StoragePath(self.nonagentic_root) / "grade_overlays"
        try:
            manifest = (
                StoragePath(self.grade_overlay_manifest) if self.grade_overlay_manifest else directory / "current.json"
            )
            pointer = json.loads(manifest.read_text())
        except FileNotFoundError:
            pointer = None
        if pointer is None:
            with self._connect() as conn:
                has_overlay = conn.execute("SELECT 1 FROM grade_overlays LIMIT 1").fetchone() is not None
            return (None, []) if has_overlay else None
        digest = pointer["sha256"]
        if digest == self._grade_overlay_digest:
            return None
        release = pointer["release"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", release):
            raise ValueError("Invalid grade overlay release")
        path = directory / release / "grades.parquet"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Grade overlay {release} failed its checksum")
        table = pq.read_table(BytesIO(data))
        columns = (
            *GRADE_OVERLAY_COLUMNS,
            *(name for name in GRADE_OVERLAY_ATTEMPT_COLUMNS if name in table.schema.names),
        )
        rows = table.select(columns).to_pylist()
        if len(rows) != pointer["rows"]:
            raise ValueError(f"Grade overlay {release} has unexpected row count")
        records = []
        for row in rows:
            mode = row.get("mode") or "chat"
            location = tuple(row.get(name) for name in GRADE_OVERLAY_ATTEMPT_COLUMNS[1:])
            if mode not in ("chat", "agentic") or (mode == "agentic" and None in location):
                raise ValueError(f"Grade overlay {release} has an invalid attempt location")
            records.append((*(row[column] for column in GRADE_OVERLAY_COLUMNS), release, mode, *location))
        return digest, records

    def _materialize_rollouts(self, conn: sqlite3.Connection, shards: dict[str, dict[str, Any]]) -> None:
        """Materialize production rollouts while preserving raw attempts for diagnostics."""
        chat_parents = {sid: shard for sid, shard in shards.items() if shard["mode"] == "chat" and shard["in_manifest"]}
        children = []
        for sid, shard in shards.items():
            if shard["mode"] != "chat" or shard["in_manifest"]:
                continue
            parent = canonical_chat_parent(sid, chat_parents, shard["teacher"])
            if parent is not None and chat_parents[parent].get("task_keys"):
                children.append((sid, json.dumps(chat_parents[parent]["task_keys"])))
        conn.execute("CREATE TEMP TABLE verified_chat_children (shard_id TEXT PRIMARY KEY, task_keys TEXT NOT NULL)")
        conn.executemany("INSERT INTO verified_chat_children VALUES (?, ?)", children)
        conn.execute(
            "CREATE TEMP TABLE audited_training_exclusions ("
            "shard_id TEXT NOT NULL, pool_task_key TEXT NOT NULL, source TEXT NOT NULL,"
            " PRIMARY KEY (shard_id, pool_task_key, source))"
        )
        conn.executemany("INSERT INTO audited_training_exclusions VALUES (?, ?, ?)", AUDITED_TRACES)
        conn.execute("CREATE TEMP TABLE legacy_grade_cutoffs (root TEXT PRIMARY KEY, cutoff REAL NOT NULL)")
        conn.executemany("INSERT INTO legacy_grade_cutoffs VALUES (?, ?)", self.legacy_grade_cutoffs.items())
        conn.execute("DELETE FROM rollouts")
        length_stop_parameters = ", ".join("?" for _ in LENGTH_STOP_REASONS)
        excluded_source_parameters = ", ".join("?" for _ in EXCLUDED_TRAINING_SOURCES)
        atlas_evaluation_only = ATLAS_EVALUATION_ONLY_PREFIX + "?*"
        current_grade_generation = " AND ".join(
            "({table}.source != ? OR {table}.shard_id GLOB ?)" for _ in REPAIRED_GRADE_SHARDS
        )
        generation_params = tuple(value for repair in REPAIRED_GRADE_SHARDS for value in repair)
        conn.execute(
            f"""
            WITH infra_only_packs AS (
                SELECT parquet_path
                FROM rollout_rows
                WHERE mode = 'agentic'
                GROUP BY parquet_path
                HAVING MIN(CASE WHEN outcome IN ('infra_error', 'unavailable')
                                  AND grade IS NULL AND COALESCE(completion_tokens, 0) = 0
                                THEN 1 ELSE 0 END) = 1
            ),
            matched_overlays AS (
                SELECT r.rowid AS raw_id, o.*
                FROM grade_overlays o
                JOIN rollout_rows r
                    ON o.source = r.source AND o.teacher = r.teacher AND o.shard_id = r.shard_id
                   AND o.pool_task_key = r.pool_task_key AND o.task_id = r.task_id
                   AND r.mode = o.mode
                   AND o.current_base_grade IS r.grade AND o.current_base_outcome IS r.outcome
                   AND o.current_stop_reason IS r.stop_reason AND o.current_completion_tokens IS r.completion_tokens
                LEFT JOIN indexed_files f ON f.path = r.parquet_path
                WHERE o.match_status IN ('exact', 'same_response')
                  AND (o.mode = 'chat' OR (
                      o.current_parquet_path = r.parquet_path AND o.current_row_index = r.row_index
                      AND o.current_parquet_mtime = f.mtime
                  ))
            ),
            ranked AS (
                SELECT
                    r.rowid AS raw_id,
                    r.pool_task_key,
                    r.teacher,
                    r.mode,
                    r.source,
                    r.task_id,
                    r.shard_id,
                    r.shard_revision,
                    r.teacher_revision,
                    r.grade,
                    r.outcome,
                    COALESCE(s.in_manifest, sf.in_manifest, 0) AS in_manifest,
                    COALESCE(s.manifest_version, sf.manifest_version, 0) AS manifest_version,
                    ROW_NUMBER() OVER (
                        PARTITION BY r.pool_task_key, r.teacher, r.mode
                        ORDER BY
                            COALESCE(s.in_manifest, sf.in_manifest, 0) DESC,
                            COALESCE(s.manifest_version, sf.manifest_version, 0) DESC,
                            r.shard_revision DESC,
                            COALESCE(f.mtime, 0.0) DESC,
                            r.parquet_path DESC,
                            r.row_index DESC
                    ) AS rn
                FROM rollout_rows r
                LEFT JOIN indexed_files f ON f.path = r.parquet_path
                LEFT JOIN shards s ON s.shard_id = r.shard_id
                LEFT JOIN shards sf ON sf.shard_id = f.shard_id
                WHERE {current_grade_generation.format(table="r")}
            ),
            -- Evaluate the canonical choice once per ranked row before joining its payload.
            selected AS MATERIALIZED (
                SELECT COALESCE(
                    CASE WHEN p.in_manifest = 1 AND (
                        (original.release IS NULL AND (p.grade IS NULL OR p.outcome IN ('infra_error', 'unavailable')))
                        OR (p.mode = 'chat' AND original.canonical_grade IS NULL
                            AND original.canonical_outcome IN ('infra_error', 'unavailable'))
                        OR (p.mode = 'agentic' AND original.release IS NOT NULL AND original.canonical_grade IS NULL)
                    ) THEN (
                        SELECT child.rowid
                        FROM rollout_rows child
                        LEFT JOIN indexed_files cf ON cf.path = child.parquet_path
                        LEFT JOIN shards cs ON cs.shard_id = child.shard_id
                        LEFT JOIN matched_overlays correction ON correction.raw_id = child.rowid
                        LEFT JOIN verified_chat_children lineage ON lineage.shard_id = child.shard_id
                        WHERE child.pool_task_key = p.pool_task_key AND child.teacher = p.teacher
                          AND child.mode = p.mode AND child.source = p.source AND child.task_id = p.task_id
                          AND child.teacher_revision IS p.teacher_revision
                          AND {current_grade_generation.format(table="child")}
                          AND (
                              EXISTS (SELECT 1 FROM json_each(lineage.task_keys) WHERE value = p.pool_task_key)
                              OR (original.release IS NULL AND (
                                  (child.shard_revision = p.shard_revision
                                   AND substr(child.shard_id, 1, length(p.shard_id) + 3) = p.shard_id || '--s')
                                  OR (child.shard_revision = p.manifest_version
                                      AND p.manifest_version > 0 AND COALESCE(cs.in_manifest, 0) = 0)
                              ))
                              OR (
                                  p.mode = 'agentic'
                                  AND original.release IS NOT NULL
                                  AND original.canonical_grade IS NULL
                                  AND child.shard_revision = p.shard_revision
                                  AND substr(child.shard_id, 1, length(p.shard_id) + 2) = p.shard_id || '--'
                                  AND COALESCE(cs.in_manifest, 0) = 0
                              )
                          )
                          AND COALESCE(CASE WHEN correction.release IS NULL THEN child.outcome
                                            ELSE correction.canonical_outcome END, '')
                              NOT IN ('infra_error', 'unavailable')
                          AND typeof(CASE WHEN correction.release IS NULL THEN child.grade
                                          ELSE correction.canonical_grade END) IN ('integer', 'real')
                        ORDER BY child.shard_revision DESC, COALESCE(cf.mtime, 0.0) DESC,
                                 child.parquet_path DESC, child.row_index DESC
                        LIMIT 1
                    ) END,
                    p.raw_id
                ) AS raw_id
                FROM ranked p
                LEFT JOIN matched_overlays original ON original.raw_id = p.raw_id
                WHERE p.rn = 1
            ), protected_repeats AS MATERIALIZED (
                SELECT chosen.rowid AS copied_id, (
                    SELECT prior.rowid
                    FROM rollout_rows prior
                    JOIN indexed_files prior_file ON prior_file.path = prior.parquet_path
                    LEFT JOIN shards prior_shard ON prior_shard.shard_id = prior.shard_id
                    LEFT JOIN shards prior_file_shard ON prior_file_shard.shard_id = prior_file.shard_id
                    LEFT JOIN matched_overlays correction ON correction.raw_id = prior.rowid
                    LEFT JOIN audited_training_exclusions quarantine
                        ON quarantine.shard_id = prior.shard_id AND quarantine.pool_task_key = prior.pool_task_key
                       AND quarantine.source = prior.source
                    WHERE prior.pool_task_key = chosen.pool_task_key AND prior.teacher = chosen.teacher
                      AND prior.mode = chosen.mode AND prior.source = chosen.source
                      AND prior.task_id = chosen.task_id AND prior.teacher_revision IS chosen.teacher_revision
                      AND prior.parquet_path != chosen.parquet_path
                      AND prior_file.mtime < protection.cutoff
                      AND (prior.training_exclusion_reason IS NULL OR prior.training_exclusion_reason GLOB ?)
                      AND quarantine.shard_id IS NULL
                      AND {current_grade_generation.format(table="prior")}
                      AND COALESCE(CASE WHEN correction.release IS NULL THEN prior.outcome
                                        ELSE correction.canonical_outcome END, '')
                              NOT IN ('infra_error', 'unavailable')
                      AND typeof(CASE WHEN correction.release IS NULL THEN prior.grade
                                      ELSE correction.canonical_grade END) IN ('integer', 'real')
                    ORDER BY COALESCE(prior_shard.in_manifest, prior_file_shard.in_manifest, 0) DESC,
                             COALESCE(prior_shard.manifest_version, prior_file_shard.manifest_version, 0) DESC,
                             prior.shard_revision DESC, prior_file.mtime DESC, prior.parquet_path DESC,
                             prior.row_index DESC
                    LIMIT 1
                ) AS prior_id
                FROM legacy_grade_cutoffs protection
                CROSS JOIN shards chosen_shard ON protection.root = chosen_shard.root
                CROSS JOIN rollout_rows chosen ON chosen.shard_id = chosen_shard.shard_id
                JOIN indexed_files written ON written.path = chosen.parquet_path
                WHERE chosen.mode = 'agentic' AND written.mtime >= protection.cutoff
            ), canonical_rows AS (
                SELECT r.*,
                       CASE
                           WHEN (CASE WHEN o.release IS NULL THEN r.outcome ELSE o.canonical_outcome END)
                                IN ('infra_error', 'unavailable') THEN NULL
                           WHEN o.release IS NULL THEN r.grade
                           ELSE o.canonical_grade
                       END AS reward,
                       CASE WHEN o.release IS NULL THEN r.outcome ELSE o.canonical_outcome END AS resolved_outcome,
                       CASE WHEN o.release IS NULL THEN r.error_class ELSE o.canonical_error_class END
                           AS resolved_error_class,
                       o.superseded_grade, o.superseded_outcome, o.release,
                       r.stop_reason IN ({length_stop_parameters}) AS length_stop
                FROM selected
                LEFT JOIN protected_repeats ON protected_repeats.copied_id = selected.raw_id
                JOIN rollout_rows r ON r.rowid = COALESCE(protected_repeats.prior_id, selected.raw_id)
                LEFT JOIN matched_overlays o ON o.raw_id = r.rowid
            )
            INSERT INTO rollouts (
                pool_task_key, teacher, mode, task_id, source, harness,
                shard_id, row_index, parquet_path, stop_reason, outcome,
                grade, error_class, prompt_tokens, completion_tokens,
                turns, wall_seconds, teacher_repo, teacher_revision, teacher_license,
                task_license, sandbox_org, superseded_grade, superseded_outcome, grade_overlay_release,
                length_stop_original_reward, training_exclusion_reason
            )
            SELECT
                r.pool_task_key, r.teacher, r.mode, r.task_id, r.source, r.harness,
                r.shard_id, r.row_index, r.parquet_path, r.stop_reason,
                r.resolved_outcome,
                CASE WHEN r.length_stop AND r.reward > 0 THEN 0.0 ELSE r.reward END,
                r.resolved_error_class,
                r.prompt_tokens, r.completion_tokens, r.turns, r.wall_seconds, r.teacher_repo,
                r.teacher_revision, r.teacher_license, r.task_license, r.sandbox_org,
                r.superseded_grade, r.superseded_outcome, r.release,
                CASE WHEN r.length_stop AND r.reward > 0 THEN r.reward END,
                r.training_exclusion_reason
            FROM canonical_rows r
            -- Filter after canonical selection so older grades cannot reappear.
            LEFT JOIN infra_only_packs failures ON failures.parquet_path = r.parquet_path
            LEFT JOIN audited_training_exclusions quarantine
                ON quarantine.shard_id = r.shard_id AND quarantine.pool_task_key = r.pool_task_key
               AND quarantine.source = r.source
            WHERE quarantine.shard_id IS NULL
              AND (r.training_exclusion_reason IS NULL OR r.training_exclusion_reason GLOB ?)
              AND (failures.parquet_path IS NULL OR r.reward IS NOT NULL)
              AND r.source NOT IN ({excluded_source_parameters})
            """,
            (
                *generation_params * 2,
                atlas_evaluation_only,
                *generation_params,
                *sorted(LENGTH_STOP_REASONS),
                atlas_evaluation_only,
                *EXCLUDED_TRAINING_SOURCES,
            ),
        )
        conn.execute("DROP TABLE verified_chat_children")
        conn.execute("DROP TABLE audited_training_exclusions")
        conn.execute("DROP TABLE legacy_grade_cutoffs")

    @staticmethod
    def _reconcile_checklist(conn: sqlite3.Connection, shards: dict[str, dict[str, Any]]) -> None:
        """Reconcile each manifest's exact assignment against canonical rollout rows."""
        checklist = {shard_id: shard for shard_id, shard in shards.items() if shard.get("task_keys")}
        if not checklist:
            return

        # A null value identifies a numeric grade. An ungraded row can establish
        # completion of its own shard and supplies presence for historical checkmarks.
        observed = checklist_archive_coverage(conn)

        updates = []
        for shard_id, shard in checklist.items():
            state = shard["state"]
            coverage = observed.get((shard["teacher"], shard["mode"]), {})
            matched = [coverage[key] for key in shard["task_keys"] if key in coverage]
            fully_present = len(matched) == len(shard["task_keys"])
            if shard["source"] in SFT_ONLY_SOURCES or shard["source"] in EXCLUDED_TRAINING_SOURCES:
                next_state = "excluded"
            elif fully_present and (state == "complete" or all(owner in (None, shard_id) for owner in matched)):
                next_state = "complete"
            elif state == "complete" or (state == "not_started" and matched):
                next_state = "partial" if matched else "not_started"
            else:
                continue
            if next_state != state:
                updates.append((next_state, shard_id))
        conn.executemany("UPDATE shards SET state = ? WHERE shard_id = ?", updates)

    def refresh(self) -> dict[str, Any]:
        """Incrementally refresh shard states and rollout parquets from S3."""
        if not self._refresh_lock.acquire(blocking=False):
            return self.status_dict()
        started = time.monotonic()
        self._status.indexing = True
        self._status.last_error = None
        try:
            grade_overlay = self._read_grade_overlay()
            # 0. Refresh regrade metadata & clear evidence cache so backfilled evidence is picked up.
            regrade_map = self._collect_regrade_metadata()
            with self._cache_lock:
                self._regrade_by_shard = regrade_map
                self._evidence_cache.clear()

            # 1. Production queue manifests + live shard state / ledger JSONs.
            manifest_shards, manifest_info = self._collect_manifest_shards()
            self._manifest_info = manifest_info
            manifest_signature = (
                manifest_info.get("chat_manifest"),
                manifest_info.get("agentic_manifest"),
                tuple(e.get("manifest") for e in manifest_info.get("extra_manifests") or []),
                len(manifest_shards),
            )
            manifest_changed = manifest_signature != self._last_manifest_signature
            live_shards = self._collect_shard_states()

            has_chat_manifest = bool(manifest_info.get("chat_manifest"))
            has_agentic_manifest = bool(manifest_info.get("agentic_manifest"))

            shards_by_id: dict[str, dict[str, Any]] = dict(manifest_shards)
            for sid, live in live_shards.items():
                if sid in shards_by_id:
                    base = shards_by_id[sid]
                    merged = {
                        **base,
                        **live,
                        "in_manifest": 1,
                        "manifest_version": base.get("manifest_version", 1),
                    }
                    if not merged["n_tasks"] and base["n_tasks"]:
                        merged["n_tasks"] = base["n_tasks"]
                    if base.get("source") and base["source"] != "unknown":
                        merged["source"] = base["source"]
                    shards_by_id[sid] = merged
                else:
                    mode_has_manifest = has_chat_manifest if live["mode"] == "chat" else has_agentic_manifest
                    shards_by_id[sid] = {
                        **live,
                        "in_manifest": 0 if mode_has_manifest else 1,
                        "manifest_version": 0,
                        "state": "superseded" if mode_has_manifest else live["state"],
                    }

            # Timestamp the input scan, so a slow commit does not make old input look fresh.
            archive_read_at = time.time()
            archive_readable = True
            parquet_jobs: list[tuple[StoragePath, str, int, float]] = []
            for root_str, mode in ((self.nonagentic_root, "chat"), (self.agentic_root, "agentic")):
                directory = StoragePath(root_str) / "rollouts"
                parquet_jobs.extend((path, mode, size, mtime) for path, size, mtime in _list_parquet_versions(directory))

            with self._connect() as conn:
                existing_files = {
                    row["path"]: (row["size"], row["mtime"], row["indexed_at"])
                    for row in conn.execute("SELECT path, size, mtime, indexed_at FROM indexed_files")
                }

            current_paths = {str(path) for path, _, _, _ in parquet_jobs}
            removed_paths = sorted(set(existing_files) - current_paths)
            if removed_paths:
                logger.info("Pruning %d removed parquets from SQLite index", len(removed_paths))
                with self._connect() as conn:
                    conn.executemany("DELETE FROM rollout_rows WHERE parquet_path = ?", [(p,) for p in removed_paths])
                    conn.executemany("DELETE FROM indexed_files WHERE path = ?", [(p,) for p in removed_paths])
                    conn.commit()

            to_index: list[tuple[StoragePath, str, int, float]] = []
            legacy_versions = []
            for path, mode, size, mtime in parquet_jobs:
                prev = existing_files.get(str(path))
                if prev is not None and prev[0] == size:
                    if prev[1] == mtime:
                        continue
                    # Existing S3 HEAD records have second precision. LIST reports milliseconds.
                    if prev[2] is None and prev[1] == int(mtime):
                        legacy_versions.append((mtime, str(path)))
                        continue
                to_index.append((path, mode, size, mtime))
            if legacy_versions:
                with self._connect() as conn:
                    conn.executemany("UPDATE indexed_files SET mtime = ? WHERE path = ?", legacy_versions)

            logger.info(
                "Refresh scan: %d shard states, %d total parquets, %d new/changed parquets",
                len(shards_by_id),
                len(parquet_jobs),
                len(to_index),
            )

            indexed_count = 0
            if to_index:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futs = {
                        pool.submit(self._read_parquet_meta, path, mode): (path, mode, size, mtime)
                        for path, mode, size, mtime in to_index
                    }
                    with self._connect() as conn:
                        for fut in as_completed(futs):
                            path, mode, size, mtime = futs[fut]
                            try:
                                path_str, shard_id, read_size, read_mtime, rows = fut.result()
                            except Exception as err:
                                archive_readable = False
                                logger.warning("Failed to index parquet %s: %s", path, err)
                                continue
                            if read_size != size or int(read_mtime) != int(mtime):
                                logger.info("Parquet %s changed during scan; retrying on the next cycle", path)
                                continue
                            conn.execute("DELETE FROM rollout_rows WHERE parquet_path = ?", (path_str,))
                            if rows:
                                conn.executemany(
                                    """
                                    INSERT OR REPLACE INTO rollout_rows (
                                        parquet_path, row_index, pool_task_key, teacher, mode, task_id,
                                        source, harness, shard_id, shard_revision, stop_reason, outcome,
                                        grade, error_class, prompt_tokens, completion_tokens,
                                        turns, wall_seconds, teacher_repo, teacher_revision,
                                        teacher_license, task_license, sandbox_org, training_exclusion_reason
                                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                                    """,
                                    rows,
                                )
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO indexed_files (
                                    path, mode, shard_id, size, mtime, row_count, indexed_at
                                ) VALUES (?,?,?,?,?,?,0)
                                """,
                                (path_str, mode, shard_id, size, mtime, len(rows)),
                            )
                            indexed_count += 1
                        conn.commit()

            # Write shard states (and backfill any parquet-only shard that has no state JSON),
            # then materialize deduplicated rollouts using approved-manifest precedence.
            with self._connect() as conn:
                pq_shards = conn.execute(
                    """
                    SELECT shard_id, mode, teacher, source,
                           COUNT(*) AS rows_written,
                           COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                           COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                           COALESCE(SUM(wall_seconds), 0.0) AS wall_seconds,
                           SUM(CASE WHEN stop_reason IN ('length','context_length','max_tokens')
                                    THEN 1 ELSE 0 END) AS length_stops
                    FROM rollout_rows
                    GROUP BY shard_id
                    """
                ).fetchall()
                pq_by_shard = {r["shard_id"]: dict(r) for r in pq_shards}

                # Enrich shard states with parquet-derived token/length_stop counts when missing (e.g. agentic ledger).
                for sid, pq_info in pq_by_shard.items():
                    if sid not in shards_by_id:
                        mode_has_manifest = has_chat_manifest if pq_info["mode"] == "chat" else has_agentic_manifest
                        shards_by_id[sid] = {
                            "shard_id": sid,
                            "mode": pq_info["mode"],
                            "teacher": pq_info["teacher"],
                            "source": pq_info["source"],
                            "region": None,
                            "slot": None,
                            "root": None,
                            "state": "superseded" if mode_has_manifest else "complete",
                            "in_manifest": 0 if mode_has_manifest else 1,
                            "manifest_version": 0,
                            "rows_written": pq_info["rows_written"],
                            "failures": 0,
                            "pending": 0,
                            "n_tasks": pq_info["rows_written"],
                            "pass_num": 1,
                            "wall_seconds": pq_info["wall_seconds"],
                            "prompt_tokens": pq_info["prompt_tokens"],
                            "completion_tokens": pq_info["completion_tokens"],
                            "length_stops": pq_info["length_stops"],
                            "updated_at": "",
                            "error": None,
                        }
                    else:
                        s = shards_by_id[sid]
                        if s.get("state") == "not_started" and not s.get("task_keys") and pq_info["rows_written"] > 0:
                            s["state"] = "complete"
                        if not s["completion_tokens"] and pq_info["completion_tokens"]:
                            s["completion_tokens"] = pq_info["completion_tokens"]
                        if not s["prompt_tokens"] and pq_info["prompt_tokens"]:
                            s["prompt_tokens"] = pq_info["prompt_tokens"]
                        if not s["length_stops"] and pq_info["length_stops"]:
                            s["length_stops"] = pq_info["length_stops"]
                        if not s["rows_written"] and pq_info["rows_written"]:
                            s["rows_written"] = pq_info["rows_written"]

                conn.execute("DELETE FROM shards")
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO shards (
                        shard_id, mode, teacher, source, region, slot, root, state, in_manifest,
                        manifest_version, rows_written, failures, pending, n_tasks, pass_num,
                        queue_position, wall_seconds, prompt_tokens, completion_tokens, length_stops,
                        updated_at, error
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        (
                            s["shard_id"],
                            s["mode"],
                            s["teacher"],
                            s["source"],
                            s["region"],
                            s["slot"],
                            s["root"],
                            s["state"],
                            int(s.get("in_manifest", 1)),
                            int(s.get("manifest_version", 0)),
                            s["rows_written"],
                            s["failures"],
                            s["pending"],
                            s["n_tasks"],
                            s["pass_num"],
                            s.get("queue_position"),
                            s["wall_seconds"],
                            s["prompt_tokens"],
                            s["completion_tokens"],
                            s["length_stops"],
                            s["updated_at"],
                            s["error"],
                        )
                        for s in shards_by_id.values()
                    ],
                )
                rollouts_empty = conn.execute("SELECT 1 FROM rollouts LIMIT 1").fetchone() is None
                raw_nonempty = conn.execute("SELECT 1 FROM rollout_rows LIMIT 1").fetchone() is not None
                pending_materialization = (
                    conn.execute("SELECT 1 FROM indexed_files WHERE indexed_at = 0 LIMIT 1").fetchone() is not None
                )
                if grade_overlay is not None:
                    _, overlay_rows = grade_overlay
                    conn.execute("DELETE FROM grade_overlays")
                    columns = (*GRADE_OVERLAY_COLUMNS, "release", *GRADE_OVERLAY_ATTEMPT_COLUMNS)
                    placeholders = ", ".join("?" for _ in columns)
                    conn.executemany(
                        f"INSERT INTO grade_overlays ({', '.join(columns)}) VALUES ({placeholders})", overlay_rows
                    )
                policy_version = conn.execute("PRAGMA user_version").fetchone()[0]
                if policy_version < CANONICAL_ROLLOUT_SCHEMA_VERSION:
                    conn.create_function("shard_revision", 1, _shard_revision, deterministic=True)
                    conn.execute(
                        """
                        UPDATE rollout_rows AS r
                        SET shard_revision = MAX(shard_revision(r.shard_id), shard_revision(f.shard_id))
                        FROM indexed_files AS f
                        WHERE f.path = r.parquet_path
                          AND (r.shard_id GLOB 'hublot-v[0-9]*' OR f.shard_id GLOB 'hublot-v[0-9]*')
                        """
                    )
                if (
                    grade_overlay is not None
                    or policy_version < CANONICAL_ROLLOUT_SCHEMA_VERSION
                    or pending_materialization
                    or removed_paths
                    or manifest_changed
                    or (rollouts_empty and raw_nonempty)
                ):
                    self._materialize_rollouts(conn, shards_by_id)
                    if policy_version < CANONICAL_ROLLOUT_SCHEMA_VERSION:
                        conn.execute(f"PRAGMA user_version = {CANONICAL_ROLLOUT_SCHEMA_VERSION}")
                    conn.execute("UPDATE indexed_files SET indexed_at = ? WHERE indexed_at = 0", (time.time(),))
                self._reconcile_checklist(conn, shards_by_id)
                conn.execute(
                    "INSERT OR REPLACE INTO checklist_archive_read VALUES (1, ?, ?)",
                    (archive_read_at, archive_readable),
                )
                conn.commit()

            self._last_manifest_signature = manifest_signature
            if grade_overlay is not None:
                self._grade_overlay_digest = grade_overlay[0]
            if (
                grade_overlay is not None
                or policy_version < CANONICAL_ROLLOUT_SCHEMA_VERSION
                or indexed_count
                or removed_paths
                or manifest_changed
            ):
                with self._cache_lock:
                    self._row_cache_generation += 1
                    self._row_cache.clear()

            self._compute_source_sample_checks()

            self._status.last_refresh_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            self._status.last_refresh_seconds = time.monotonic() - started
            self._status.refresh_count += 1
            self._status.parquets_indexed_last = indexed_count
            logger.info(
                "Refresh complete in %.2fs (%d parquets updated, %d shards)",
                self._status.last_refresh_seconds,
                indexed_count,
                len(shards_by_id),
            )
            return self.status_dict()
        except Exception as err:
            self._status.last_error = f"{type(err).__name__}: {err}"
            with self._connect() as conn:
                conn.execute("UPDATE checklist_archive_read SET readable = 0")
            logger.exception("Refresh failed: %s", err)
            raise
        finally:
            self._status.indexing = False
            self._refresh_lock.release()

    def _check_one_sample_row(self, meta: dict[str, Any], *, sft_only: bool = False) -> dict[str, Any]:
        """Run automated clean-sample checks on one production row (bounded 4-row read)."""
        issues: list[str] = []
        try:
            det = self._read_parquet_detail_row(meta["parquet_path"], int(meta["row_index"]), meta["pool_task_key"])
            ev = self._read_evidence_for_task(meta["parquet_path"], meta["shard_id"], meta["pool_task_key"])
        except Exception as err:
            return {
                "pool_task_key": meta["pool_task_key"],
                "teacher": meta["teacher"],
                "mode": meta["mode"],
                "grade": meta["grade"],
                "clean": False,
                "is_nograder": sft_only,
                "issues": [f"read error: {type(err).__name__}"],
            }

        _, messages = parse_transcript(det.get("transcript"), stop_reason=meta.get("stop_reason"))
        user_text = "\n".join(m.get("content") or "" for m in messages if m.get("role") == "user")
        final_asst_text = ""
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                final_asst_text = m["content"]
                break

        grade_val = meta.get("grade")
        row_pass = _grade_pass_status(grade_val, meta.get("outcome"), meta.get("error_class"))
        grader_turn = parse_grader_evidence(
            ev,
            meta,
            final_response_text=final_asst_text,
            regrade_info=self._regrade_by_shard.get(meta["shard_id"]),
        )
        is_nograder = sft_only or (grader_turn.get("recorded") and grader_turn.get("kind") == "none")

        # 1. No reference/answer leak in user text
        for marker in LEAK_MARKERS:
            if marker in user_text:
                issues.append(f"prompt leak marker ({marker.strip()})")
                break
        if isinstance(ev, dict):
            g_params = ((ev.get("task") or {}).get("grader") or {}).get("parameters") or {}
            if isinstance(g_params, dict):
                for rk in ("expected", "reference"):
                    ref_val = g_params.get(rk)
                    if isinstance(ref_val, str) and len(ref_val.strip()) >= 40 and ref_val.strip() in user_text:
                        issues.append(f"grader {rk} leaked in user prompt")
                        break

        has_tool_call = any(bool(m.get("tool_calls")) for m in messages)
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        tool_call_count = sum(len(m.get("tool_calls") or []) for m in messages)
        tool_result_count = sum(1 for m in messages if m.get("role") == "tool")

        if is_nograder:
            # SFT-only (NoGrader): require coherent non-empty completion, no grade required.
            if meta.get("error_class"):
                issues.append(f"error ({meta['error_class']})")
            elif len(final_asst_text.strip()) < 10:
                issues.append("empty or truncated completion")
        else:
            # 2. Grade comes from the grader turn (agentic tool-use is checked at source level).
            if not grader_turn.get("recorded") or grader_turn.get("kind") == "none":
                issues.append("no recorded grader turn")
            elif grader_turn.get("reward") is None:
                issues.append("grader turn missing reward")
            elif grader_turn.get("pass_status") != row_pass:
                issues.append(f"grader/rollout verdict mismatch ({grader_turn.get('pass_status')} vs {row_pass})")

        return {
            "pool_task_key": meta["pool_task_key"],
            "teacher": meta["teacher"],
            "mode": meta["mode"],
            "grade": grade_val,
            "clean": len(issues) == 0,
            "is_nograder": bool(is_nograder),
            "has_tool_use": bool(has_tool_call and has_tool_result),
            "tool_calls": tool_call_count,
            "tool_results": tool_result_count,
            "issues": issues,
        }

    def _compute_source_sample_checks(self) -> None:
        """Pick three graded or SFT rows per source, plus one sample for agentic tool use."""
        by_source: dict[str, tuple[bool, list[dict[str, Any]]]] = {}
        tool_candidates: dict[str, dict[str, Any]] = {}
        tool_using_sources: set[str] = set()
        with self._connect() as conn:
            active_sources = [
                (r["source"], int(r["graded_cnt"]), int(r["total_cnt"]), int(r["ag_graded_cnt"]))
                for r in conn.execute(
                    f"""
                    SELECT source,
                           SUM(CASE WHEN grade IS NOT NULL THEN 1 ELSE 0 END) AS graded_cnt,
                           COUNT(*) AS total_cnt,
                           SUM(CASE WHEN mode = 'agentic' AND grade IS NOT NULL THEN 1 ELSE 0 END) AS ag_graded_cnt
                    FROM rollouts
                    WHERE {ACTIVE_TEACHER_SQL}
                    GROUP BY source
                    ORDER BY source ASC
                    """
                ).fetchall()
            ]
            for src, graded_cnt, total_cnt, ag_graded_cnt in active_sources:
                if src in AGGREGATE_ONLY_SOURCES:
                    continue
                if ag_graded_cnt > 0 and src not in DIRECT_ANSWER_SOURCES:
                    tool_using_sources.add(src)
                    # Pick best candidate graded agentic row with turns >= 2 to verify an executed tool call + result.
                    tc_row = conn.execute(
                        f"""
                        SELECT pool_task_key, teacher, mode, harness, shard_id, row_index,
                               parquet_path, stop_reason, outcome, grade, error_class
                        FROM rollouts
                        WHERE source = ? AND {ACTIVE_TEACHER_SQL}
                          AND mode = 'agentic' AND grade IS NOT NULL AND COALESCE(turns, 1) >= 2
                        ORDER BY CASE WHEN grade > 0 THEN 1 ELSE 0 END DESC, turns DESC, pool_task_key ASC, teacher ASC
                        LIMIT 1
                        """,
                        (src,),
                    ).fetchone()
                    if tc_row is not None:
                        tool_candidates[src] = dict(tc_row)

                is_sft = src in SFT_ONLY_SOURCES or (graded_cnt == 0 and total_cnt >= 24)
                if graded_cnt == 0 and not is_sft:
                    continue
                if graded_cnt > 0 and src not in SFT_ONLY_SOURCES:
                    sql = f"""
                        SELECT pool_task_key, teacher, mode, harness, shard_id, row_index,
                               parquet_path, stop_reason, outcome, grade, error_class
                        FROM rollouts
                        WHERE source = ? AND {ACTIVE_TEACHER_SQL} AND grade IS NOT NULL
                        ORDER BY pool_task_key ASC, teacher ASC
                    """
                else:
                    sql = f"""
                        SELECT pool_task_key, teacher, mode, harness, shard_id, row_index,
                               parquet_path, stop_reason, outcome, grade, error_class
                        FROM rollouts
                        WHERE source = ? AND {ACTIVE_TEACHER_SQL} AND (error_class IS NULL OR error_class = '')
                          AND (stop_reason IS NULL OR stop_reason NOT IN ('length','context_length','max_tokens'))
                        ORDER BY pool_task_key ASC, teacher ASC
                    """
                rows = [dict(r) for r in conn.execute(sql, (src,)).fetchall()]
                if not rows:
                    continue
                # Deterministically pick 3 rows (preferring distinct teachers) via stable SHA-256 ordering.
                by_t: dict[str, list[dict[str, Any]]] = {}
                for r in rows:
                    by_t.setdefault(r["teacher"], []).append(r)
                teachers = sorted(
                    by_t.keys(),
                    key=lambda t: hashlib.sha256(f"hublot155-t:{src}:{t}".encode()).hexdigest(),
                )
                picked: list[dict[str, Any]] = []
                used_keys: set[tuple[str, str]] = set()
                for t in teachers[:3]:
                    cand = min(by_t[t], key=lambda r: _stable_sample_key(src, r["pool_task_key"], r["teacher"]))
                    picked.append(cand)
                    used_keys.add((cand["pool_task_key"], cand["teacher"]))
                if len(picked) < 3:
                    rem = [r for r in rows if (r["pool_task_key"], r["teacher"]) not in used_keys]
                    rem.sort(key=lambda r: _stable_sample_key(src, r["pool_task_key"], r["teacher"]))
                    picked.extend(rem[: 3 - len(picked)])
                by_source[src] = (src in SFT_ONLY_SOURCES, picked)

        all_jobs: list[tuple[str, str, bool, dict[str, Any]]] = [
            (src, "sample", sft_flag, meta) for src, (sft_flag, metas) in by_source.items() for meta in metas
        ]
        for src, meta in tool_candidates.items():
            # Avoid duplicate read if already in the 3 deterministic samples.
            picked_keys = {(m["pool_task_key"], m["teacher"]) for m in by_source.get(src, (False, []))[1]}
            if (meta["pool_task_key"], meta["teacher"]) not in picked_keys:
                all_jobs.append((src, "tool_proof", False, meta))

        results_by_src: dict[str, list[dict[str, Any]]] = {src: [] for src in by_source}
        tool_proof_by_src: dict[str, dict[str, Any]] = {}
        if all_jobs:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = {
                    pool.submit(self._check_one_sample_row, meta, sft_only=sft_flag): (src, kind)
                    for src, kind, sft_flag, meta in all_jobs
                }
                for fut in as_completed(futs):
                    src, kind = futs[fut]
                    try:
                        res = fut.result()
                        if kind == "tool_proof":
                            tool_proof_by_src[src] = res
                        else:
                            results_by_src[src].append(res)
                    except Exception as err:
                        logger.debug("Sample check failed for %s: %s", src, err)

        summary: dict[str, dict[str, Any]] = {}
        for src, samples in results_by_src.items():
            samples.sort(key=lambda s: (s["clean"], s["teacher"], s["pool_task_key"]))
            passed_n = sum(1 for s in samples if s["clean"])
            all_nograder = len(samples) > 0 and all(s.get("is_nograder") for s in samples)
            uniq_issues: list[str] = []
            for s in samples:
                for iss in s["issues"]:
                    if iss not in uniq_issues:
                        uniq_issues.append(iss)

            # For tool-using agentic sources, verify >=1 graded row with executed tool call + tool result.
            tool_proof: dict[str, Any] | None = None
            if src in tool_using_sources:
                cand_proof = tool_proof_by_src.get(src)
                if cand_proof and cand_proof.get("has_tool_use") and cand_proof.get("clean"):
                    tool_proof = cand_proof
                else:
                    for s in samples:
                        if s.get("mode") == "agentic" and s.get("has_tool_use") and s.get("clean"):
                            tool_proof = s
                            break
                if tool_proof is None:
                    uniq_issues.append("no graded row with executed tool call + tool result")

            samples_clean = len(samples) > 0 and passed_n == len(samples)
            agentic_tool_ok = (src not in tool_using_sources) or (tool_proof is not None)
            summary[src] = {
                "checked": len(samples),
                "passed": passed_n,
                "all_clean": samples_clean and agentic_tool_ok,
                "is_sft_nograder": (src in SFT_ONLY_SOURCES) or all_nograder,
                "tool_proof": tool_proof,
                "issues": uniq_issues,
                "samples": samples,
            }
        with self._cache_lock:
            self._source_sample_checks = summary
        logger.info("Clean-sample check complete across %d active sources (%d reads)", len(summary), len(all_jobs))

    def get_health(self) -> dict[str, Any]:
        lag_cutoff = max(time.time() - LAG_WINDOW_SECONDS, self._lag_monitoring_since)
        with self._connect() as conn:
            total_rollouts = conn.execute("SELECT COUNT(*) FROM rollouts").fetchone()[0]
            unique_tasks = conn.execute("SELECT COUNT(DISTINCT pool_task_key) FROM rollouts").fetchone()[0]
            total_shards = conn.execute("SELECT COUNT(*) FROM shards").fetchone()[0]
            indexed_parquets = conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]
            by_mode = {
                r["mode"]: r["cnt"] for r in conn.execute("SELECT mode, COUNT(*) AS cnt FROM rollouts GROUP BY mode")
            }
            packed_lag = conn.execute(
                """
                SELECT COALESCE(s.teacher, (
                    SELECT r.teacher FROM rollout_rows r WHERE r.parquet_path = f.path LIMIT 1
                ), 'unknown') AS teacher, f.mtime AS object_at, f.indexed_at
                FROM indexed_files f LEFT JOIN shards s ON s.shard_id = f.shard_id
                WHERE f.mtime >= ? AND f.indexed_at > 0
                """,
                (lag_cutoff,),
            ).fetchall()
        with self._connect(self._attempt_db_path) as conn:
            attempt_lag = conn.execute(
                "SELECT teacher, object_at, indexed_at FROM open_attempt_index WHERE object_at >= ?",
                (lag_cutoff,),
            ).fetchall()
        with self._connect() as conn:
            visible_regrades = {
                row["source"]: row["count"]
                for row in conn.execute(
                    """
                    SELECT source, COUNT(*) AS count FROM rollouts
                    WHERE grade_overlay_release IS NOT NULL GROUP BY source
                    """
                )
            }
        return {
            "status": "ok",
            "total_rollouts": total_rollouts,
            "unique_tasks": unique_tasks,
            "total_shards": total_shards,
            "indexed_parquets": indexed_parquets,
            "rollouts_by_mode": by_mode,
            "refresh": self.status_dict(),
            "grade_overlays": {"sha256": self._grade_overlay_digest, "visible_regrades_by_source": visible_regrades},
            "index_lag": {
                "window_seconds": LAG_WINDOW_SECONDS,
                "sampled_since": datetime.fromtimestamp(lag_cutoff, UTC).isoformat(),
                "packed_rollouts": _teacher_lag(packed_lag, sample_unit="parquet version"),
                "open_attempts": _teacher_lag(attempt_lag, sample_unit="finalized attempt"),
                "open_archive_scan": self._attempt_status,
            },
        }

    def get_overview(self, mode: str = "all") -> dict[str, Any]:
        """Per-teacher progress & throughput stats plus per-source counts."""
        mode_clause = "" if mode == "all" else "WHERE mode = ?"
        params: tuple[Any, ...] = () if mode == "all" else (mode,)

        with self._connect() as conn:
            shard_rows = conn.execute(
                f"""
                SELECT teacher,
                       SUM(CASE WHEN in_manifest = 1 THEN 1 ELSE 0 END) AS shards_total,
                       SUM(CASE WHEN in_manifest = 1 AND state = 'complete' THEN 1 ELSE 0 END) AS shards_complete,
                       SUM(CASE WHEN in_manifest = 1 AND state = 'running' THEN 1 ELSE 0 END) AS shards_running,
                       SUM(CASE WHEN in_manifest = 1 AND state = 'failed' THEN 1 ELSE 0 END) AS shards_failed,
                       SUM(CASE WHEN in_manifest = 1 AND state = 'partial' THEN 1 ELSE 0 END) AS shards_partial,
                       SUM(CASE WHEN in_manifest = 1 AND state = 'not_started' THEN 1 ELSE 0 END) AS shards_not_started,
                       SUM(CASE WHEN in_manifest = 1 AND state = 'excluded' THEN 1 ELSE 0 END) AS shards_excluded,
                       SUM(CASE WHEN in_manifest = 1 AND state NOT IN ('complete', 'excluded') THEN 1 ELSE 0 END)
                           AS shards_remaining,
                       SUM(CASE WHEN in_manifest = 0 THEN 1 ELSE 0 END) AS shards_superseded,
                       SUM(CASE WHEN in_manifest = 1 THEN n_tasks ELSE 0 END) AS tasks_planned,
                       SUM(CASE WHEN in_manifest = 1 AND state != 'excluded' THEN rows_written ELSE 0 END)
                           AS ledger_rows,
                       SUM(CASE WHEN in_manifest = 1 AND state != 'excluded' THEN failures ELSE 0 END) AS failures,
                       SUM(CASE WHEN in_manifest = 1 AND state != 'excluded' THEN completion_tokens ELSE 0 END)
                           AS completion_tokens,
                       SUM(CASE WHEN in_manifest = 1 AND state != 'excluded' THEN wall_seconds ELSE 0.0 END)
                           AS wall_seconds,
                       SUM(CASE WHEN in_manifest = 1 AND state != 'excluded' THEN length_stops ELSE 0 END)
                           AS length_stops
                FROM shards
                {mode_clause}
                GROUP BY teacher
                """,
                params,
            ).fetchall()

            rollout_rows = conn.execute(
                f"""
                SELECT teacher,
                       COUNT(*) AS indexed_rows,
                       COUNT(DISTINCT pool_task_key) AS unique_tasks,
                       COALESCE(SUM(completion_tokens), 0) AS pq_completion_tokens,
                       COALESCE(SUM(prompt_tokens), 0) AS pq_prompt_tokens,
                       SUM(CASE WHEN stop_reason IN ('length','context_length','max_tokens')
                                THEN 1 ELSE 0 END) AS pq_length_stops,
                       SUM(CASE WHEN grade IS NOT NULL AND grade > 0 THEN 1 ELSE 0 END) AS passed_rows,
                       SUM(CASE WHEN grade IS NOT NULL THEN 1 ELSE 0 END) AS graded_rows
                FROM rollouts
                {mode_clause}
                GROUP BY teacher
                """,
                params,
            ).fetchall()

            source_plan_rows = conn.execute(
                f"""
                SELECT source,
                       GROUP_CONCAT(DISTINCT mode) AS modes,
                       COUNT(DISTINCT teacher) AS planned_teachers,
                       GROUP_CONCAT(DISTINCT teacher) AS planned_teacher_list,
                       COUNT(*) AS shards_planned,
                       SUM(n_tasks) AS tasks_planned,
                       SUM(CASE WHEN state = 'complete' THEN 1 ELSE 0 END) AS shards_complete,
                       SUM(CASE WHEN state = 'running' THEN 1 ELSE 0 END) AS shards_running,
                       SUM(CASE WHEN state = 'partial' THEN 1 ELSE 0 END) AS shards_partial,
                       SUM(CASE WHEN state = 'failed' THEN 1 ELSE 0 END) AS shards_failed,
                       SUM(CASE WHEN state = 'not_started' THEN 1 ELSE 0 END) AS shards_not_started,
                       MIN(pass_num) AS min_pass,
                       MIN(queue_position) AS min_queue_pos
                FROM shards
                WHERE in_manifest = 1 AND {ACTIVE_TEACHER_SQL} {"AND mode = ?" if mode != "all" else ""}
                GROUP BY source
                """,
                params,
            ).fetchall()

            source_rows = conn.execute(
                f"""
                SELECT source,
                       GROUP_CONCAT(DISTINCT mode) AS modes,
                       COUNT(DISTINCT teacher) AS teachers,
                       GROUP_CONCAT(DISTINCT teacher) AS reporting_teacher_list,
                       GROUP_CONCAT(DISTINCT CASE WHEN grade IS NOT NULL THEN teacher END) AS graded_teacher_list,
                       COUNT(DISTINCT shard_id) AS shards_with_rows,
                       COUNT(*) AS rows_written,
                       COUNT(DISTINCT pool_task_key) AS unique_tasks,
                       SUM(CASE WHEN stop_reason IN ('length','context_length','max_tokens')
                                THEN 1 ELSE 0 END) AS length_stops,
                       SUM(CASE WHEN grade IS NOT NULL AND grade > 0 THEN 1 ELSE 0 END) AS passed_rows,
                       SUM(CASE WHEN grade IS NOT NULL THEN 1 ELSE 0 END) AS graded_rows,
                       SUM(CASE WHEN mode = 'agentic' AND grade IS NOT NULL THEN 1 ELSE 0 END) AS agentic_graded_rows,
                       SUM(CASE WHEN mode = 'agentic' AND grade IS NOT NULL AND COALESCE(turns, 1) >= 2
                                THEN 1 ELSE 0 END) AS agentic_tool_rows,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens
                FROM rollouts
                WHERE {ACTIVE_TEACHER_SQL} {"AND mode = ?" if mode != "all" else ""}
                GROUP BY source
                """,
                params,
            ).fetchall()
            retired_sources = {
                row["source"]: dict(row)
                for row in conn.execute(
                    f"""
                    SELECT source, GROUP_CONCAT(DISTINCT mode) AS modes, COUNT(*) AS retired_rows
                    FROM rollouts
                    WHERE NOT ({ACTIVE_TEACHER_SQL}) {"AND mode = ?" if mode != "all" else ""}
                    GROUP BY source
                    """,
                    params,
                )
            }
            facet_versions = {}
            if mode != "chat":
                for row in conn.execute(
                    """
                    WITH history AS (
                        SELECT r.*, f.mtime,
                               CASE WHEN r.shard_id LIKE ? THEN 'atlas_v2'
                                    WHEN r.shard_id LIKE ? THEN 'atlas_v1'
                                    ELSE 'pre_repair' END AS version
                        FROM rollout_rows r LEFT JOIN indexed_files f ON f.path = r.parquet_path
                        WHERE r.source = ? AND r.mode = 'agentic'
                    ), ranked AS (
                        SELECT *, ROW_NUMBER() OVER (
                            PARTITION BY version, pool_task_key, teacher
                            ORDER BY shard_revision DESC, mtime DESC, parquet_path DESC, row_index DESC
                        ) AS rank
                        FROM history
                    )
                    SELECT version, COUNT(*) AS rows, COUNT(grade) AS graded,
                           COUNT(CASE WHEN grade > 0 THEN 1 END) AS passed
                    FROM ranked WHERE rank = 1 GROUP BY version
                    """,
                    (FACET_V2_PREFIX, FACET_V1_PREFIX, FACET_SOURCE),
                ):
                    facet_versions[row["version"]] = {
                        "rows": row["rows"],
                        "graded": row["graded"],
                        "passed": row["passed"],
                        "pass_rate": row["passed"] / row["graded"] if row["graded"] else None,
                    }

        shard_map = {r["teacher"]: dict(r) for r in shard_rows}
        rollout_map = {r["teacher"]: dict(r) for r in rollout_rows}
        all_teachers = list(TEACHER_ORDER) + sorted(
            t for t in set(shard_map) | set(rollout_map) if t not in TEACHER_ORDER
        )

        teachers_out: list[dict[str, Any]] = []
        totals = {
            "shards_complete": 0,
            "shards_running": 0,
            "shards_failed": 0,
            "shards_partial": 0,
            "shards_not_started": 0,
            "shards_excluded": 0,
            "shards_remaining": 0,
            "shards_superseded": 0,
            "shards_total": 0,
            "tasks_planned": 0,
            "rows_written": 0,
            "indexed_rows": 0,
            "completion_tokens": 0,
            "length_stops": 0,
            "wall_seconds": 0.0,
            "graded_rows": 0,
            "passed_rows": 0,
            "failed_rows": 0,
            "ungraded_rows": 0,
        }

        for t in all_teachers:
            s = shard_map.get(t, {})
            retired = t in RETIRED_TEACHERS
            plan = {} if retired else s
            r = rollout_map.get(t, {})
            indexed_rows = int(r.get("indexed_rows") or 0)
            ledger_rows = int(s.get("ledger_rows") or 0)
            rows_written = max(indexed_rows, ledger_rows)
            comp_tok = max(int(s.get("completion_tokens") or 0), int(r.get("pq_completion_tokens") or 0))
            wall_s = float(s.get("wall_seconds") or 0.0)
            length_stops = max(int(s.get("length_stops") or 0), int(r.get("pq_length_stops") or 0))
            tok_per_s = round(comp_tok / wall_s, 1) if wall_s > 0 and comp_tok > 0 else None
            ls_rate = round(length_stops / rows_written, 4) if rows_written > 0 else 0.0
            graded_rows = int(r.get("graded_rows") or 0)
            passed_rows = int(r.get("passed_rows") or 0)
            failed_rows = max(0, graded_rows - passed_rows)
            ungraded_rows = max(0, indexed_rows - graded_rows)
            pass_rate = round(passed_rows / graded_rows, 4) if graded_rows > 0 else None

            rec = {
                "teacher": t,
                "display_name": TEACHER_DISPLAY.get(t, t),
                "retired": retired,
                "shards_complete": int(plan.get("shards_complete") or 0),
                "shards_running": int(plan.get("shards_running") or 0),
                "shards_failed": int(plan.get("shards_failed") or 0),
                "shards_partial": int(plan.get("shards_partial") or 0),
                "shards_not_started": int(plan.get("shards_not_started") or 0),
                "shards_excluded": int(plan.get("shards_excluded") or 0),
                "shards_remaining": int(plan.get("shards_remaining") or 0),
                "shards_superseded": int(s.get("shards_superseded") or 0),
                "shards_total": int(plan.get("shards_total") or 0),
                "tasks_planned": int(plan.get("tasks_planned") or 0),
                "rows_written": rows_written,
                "indexed_rows": indexed_rows,
                "unique_tasks": int(r.get("unique_tasks") or 0),
                "completion_tokens": comp_tok,
                "wall_seconds": round(wall_s, 1),
                "completion_tok_per_s": tok_per_s,
                "length_stops": length_stops,
                "length_stop_rate": ls_rate,
                "graded_rows": graded_rows,
                "passed_rows": passed_rows,
                "failed_rows": failed_rows,
                "ungraded_rows": ungraded_rows,
                "pass_rate": pass_rate,
            }
            teachers_out.append(rec)
            for k in (
                "shards_complete",
                "shards_running",
                "shards_failed",
                "shards_partial",
                "shards_not_started",
                "shards_excluded",
                "shards_remaining",
                "shards_superseded",
                "shards_total",
                "tasks_planned",
                "rows_written",
                "indexed_rows",
                "completion_tokens",
                "length_stops",
                "graded_rows",
                "passed_rows",
                "failed_rows",
                "ungraded_rows",
            ):
                totals[k] = int(totals[k]) + int(rec[k])
            totals["wall_seconds"] += wall_s

        totals["length_stop_rate"] = (
            round(totals["length_stops"] / totals["rows_written"], 4) if totals["rows_written"] > 0 else 0.0
        )
        totals["completion_tok_per_s"] = (
            round(totals["completion_tokens"] / totals["wall_seconds"], 1) if totals["wall_seconds"] > 0 else None
        )
        totals["pass_rate"] = (
            round(totals["passed_rows"] / totals["graded_rows"], 4) if totals["graded_rows"] > 0 else None
        )

        plan_by_src = {r["source"]: dict(r) for r in source_plan_rows}
        roll_by_src = {r["source"]: dict(r) for r in source_rows}
        all_sources = sorted(set(plan_by_src) | set(roll_by_src) | set(retired_sources))

        with self._cache_lock:
            sample_checks_snap = dict(self._source_sample_checks)

        fixed_summary: dict[str, int] = {
            "FIXED": 0,
            "FIXED (SFT)": 0,
            "VOLUME-OK-SAMPLE-FAIL": 0,
            "TEACHER-GAP": 0,
            "LOW-VOLUME": 0,
            "NO-GRADES": 0,
            "TOOL-USE-LOW": 0,
        }

        sources_out: list[dict[str, Any]] = []
        for src in all_sources:
            sp = plan_by_src.get(src, {})
            sr = roll_by_src.get(src, {})
            rw = int(sr.get("rows_written") or 0)
            ls = int(sr.get("length_stops") or 0)
            graded = int(sr.get("graded_rows") or 0)
            passed = int(sr.get("passed_rows") or 0)
            failed = max(0, graded - passed)
            ungraded = max(0, rw - graded)
            modes_set: set[str] = set()
            retired = retired_sources.get(src, {})
            for raw_m in (sp.get("modes"), sr.get("modes"), retired.get("modes")):
                if raw_m:
                    modes_set.update(m for m in str(raw_m).split(",") if m)
            shards_planned = int(sp.get("shards_planned") or 0)
            shards_complete = int(sp.get("shards_complete") or 0)
            shards_running = int(sp.get("shards_running") or 0)
            shards_partial = int(sp.get("shards_partial") or 0)
            shards_failed = int(sp.get("shards_failed") or 0)
            shards_not_started = int(sp.get("shards_not_started") or 0)
            shards_started = shards_complete + shards_running + shards_partial + shards_failed

            required_roster = IMAGE_TEACHERS if src in IMAGE_SOURCES else ACTIVE_TEACHERS
            required_teachers = len(required_roster)
            planned_t_set = set(required_roster).intersection(str(sp.get("planned_teacher_list") or "").split(","))
            reporting_t_set = {t for t in str(sr.get("reporting_teacher_list") or "").split(",") if t}
            graded_t_set = {t for t in str(sr.get("graded_teacher_list") or "").split(",") if t}
            missing_planned = [t for t in required_roster if t not in planned_t_set]
            ungraded_reporting = sorted((reporting_t_set - graded_t_set).intersection(required_roster))

            sc = sample_checks_snap.get(src) or {
                "checked": 0,
                "passed": 0,
                "all_clean": False,
                "is_sft_nograder": False,
                "issues": [],
                "samples": [],
            }
            is_sft_source = (src in SFT_ONLY_SOURCES) or (graded == 0 and bool(sc.get("is_sft_nograder")))

            if missing_planned:
                fixed_status = "TEACHER-GAP"
                miss_str = ", ".join(missing_planned[:3]) + ("…" if len(missing_planned) > 3 else "")
                fixed_reason = f"planned {len(planned_t_set)}/{required_teachers} teachers" + (
                    f" (missing: {miss_str})" if miss_str else ""
                )
            elif is_sft_source:
                if rw < 24:
                    fixed_status = "LOW-VOLUME" if rw > 0 else "NO-GRADES"
                    fixed_reason = f"{rw}/24 SFT rows (NoGrader)" if rw > 0 else "0 rows written yet (SFT NoGrader)"
                elif not sc.get("all_clean"):
                    fixed_status = "VOLUME-OK-SAMPLE-FAIL"
                    fixed_reason = "; ".join(sc.get("issues") or ["SFT sample check failed"])
                else:
                    fixed_status = "FIXED (SFT)"
                    fixed_reason = (
                        f"{len(planned_t_set)}/{required_teachers} planned, {rw:,} SFT rows, "
                        f"{sc['passed']}/{sc['checked']} clean (NoGrader)"
                    )
            elif graded == 0:
                fixed_status = "NO-GRADES"
                fixed_reason = f"0 graded rows ({rw:,} ungraded)" if rw > 0 else "0 rows written yet"
            elif ungraded_reporting and src != "Ricardo Stage 3":
                fixed_status = "TEACHER-GAP"
                fixed_reason = (
                    f"{len(ungraded_reporting)} reporting teacher(s) have 0 graded rows "
                    f"({', '.join(ungraded_reporting[:3])})"
                )
            elif graded < 24:
                fixed_status = "LOW-VOLUME"
                fixed_reason = f"{graded}/24 graded rows"
            elif not sc.get("all_clean"):
                fixed_status = "VOLUME-OK-SAMPLE-FAIL"
                fixed_reason = "; ".join(sc.get("issues") or ["sample check pending/failed"])
            else:
                fixed_status = "FIXED"
                fixed_reason = (
                    f"{len(planned_t_set)}/{required_teachers} planned, {graded:,} graded, "
                    f"{sc['passed']}/{sc['checked']} clean"
                )

            fixed_summary[fixed_status] = fixed_summary.get(fixed_status, 0) + 1

            ag_graded = int(sr.get("agentic_graded_rows") or 0)
            ag_tool = int(sr.get("agentic_tool_rows") or 0)
            is_direct_answer = src in DIRECT_ANSWER_SOURCES
            tool_use_rate = round(ag_tool / ag_graded, 4) if (ag_graded > 0 and not is_direct_answer) else None
            tool_use_low = (
                ("agentic" in modes_set)
                and (not is_direct_answer)
                and (tool_use_rate is not None)
                and (tool_use_rate < 0.20)
            )
            if tool_use_low:
                fixed_summary["TOOL-USE-LOW"] += 1

            version_details = {}
            if src == FACET_SOURCE:
                version_details = {"grade_versions": facet_versions}
                parts = []
                for version, title in (
                    ("pre_repair", "Pre-repair specs"),
                    ("atlas_v1", "Repaired Atlas v1"),
                    ("atlas_v2", "Repaired Atlas v2"),
                ):
                    scores = facet_versions.get(version)
                    if scores and scores["graded"]:
                        parts.append(f"{title} {scores['passed']:,}/{scores['graded']:,} ({scores['pass_rate']:.1%})")
                    elif version != "atlas_v1" or scores:
                        parts.append(f"{title} awaiting graded rows")
                fixed_reason = " · ".join(parts)

            sources_out.append(
                {
                    **version_details,
                    "source": src,
                    "modes": sorted(modes_set),
                    "planned_teachers": len(planned_t_set),
                    "required_teachers": required_teachers,
                    "teachers": len(reporting_t_set),
                    "graded_teachers": len(graded_t_set),
                    "retired_teacher_rows": int(retired.get("retired_rows") or 0),
                    "fixed_status": fixed_status,
                    "fixed_reason": fixed_reason,
                    "sample_check": sc,
                    "agentic_graded_rows": ag_graded,
                    "agentic_tool_rows": ag_tool,
                    "tool_use_rate": tool_use_rate,
                    "tool_use_low": tool_use_low,
                    "shards_planned": shards_planned,
                    "tasks_planned": int(sp.get("tasks_planned") or 0),
                    "shards_started": shards_started,
                    "shards_complete": shards_complete,
                    "shards_running": shards_running,
                    "shards_partial": shards_partial,
                    "shards_failed": shards_failed,
                    "shards_not_started": shards_not_started,
                    "min_pass": sp.get("min_pass"),
                    "min_queue_pos": sp.get("min_queue_pos"),
                    "shards_with_rows": int(sr.get("shards_with_rows") or 0),
                    "rows_written": rw,
                    "unique_tasks": int(sr.get("unique_tasks") or 0),
                    "length_stops": ls,
                    "length_stop_rate": round(ls / rw, 4) if rw > 0 else 0.0,
                    "graded_rows": graded,
                    "passed_rows": passed,
                    "failed_rows": failed,
                    "ungraded_rows": ungraded,
                    "pass_rate": round(passed / graded, 4) if graded > 0 else None,
                    "completion_tokens": int(sr.get("completion_tokens") or 0),
                }
            )
        sources_out.sort(
            key=lambda x: (
                -x["rows_written"],
                -x["shards_started"],
                x["min_pass"] if x["min_pass"] is not None else 999,
                x["min_queue_pos"] if x["min_queue_pos"] is not None else 999999,
                x["source"],
            )
        )

        return {
            "mode": mode,
            "teachers": teachers_out,
            "totals": totals,
            "sources": sources_out,
            "fixed_summary": fixed_summary,
            "production_roots": [
                {
                    "mode": "chat",
                    "root": self.nonagentic_root,
                    "manifest": self._manifest_info.get("chat_manifest"),
                    "manifest_shards": self._manifest_info.get("chat_manifest_shards", 0),
                    "manifest_tasks": self._manifest_info.get("chat_manifest_tasks", 0),
                },
                {
                    "mode": "agentic",
                    "root": self.agentic_root,
                    "manifest": self._manifest_info.get("agentic_manifest"),
                    "manifest_shards": self._manifest_info.get("agentic_manifest_shards", 0),
                    "manifest_tasks": self._manifest_info.get("agentic_manifest_tasks", 0),
                },
                *(self._manifest_info.get("extra_manifests") or []),
            ],
            "refresh": self.status_dict(),
        }

    def get_teacher_matrix(self, *, min_tasks: int = TEACHER_MATRIX_MIN_TASKS) -> dict[str, Any]:
        """Per-source x per-teacher mean reward matrix with eligibility gating and 95% CIs.

        A teacher is eligible for comparison on a source only once it has graded at least
        ``min(min_tasks, total_tasks_in_source)`` distinct tasks for that source.
        """
        with self._connect() as conn:
            conn.execute("BEGIN")
            archive = conn.execute("SELECT read_at, readable FROM checklist_archive_read WHERE singleton = 1").fetchone()
            planned_rows = conn.execute(
                """
                SELECT source, teacher, SUM(n_tasks) AS planned_tasks
                FROM shards
                WHERE in_manifest = 1
                GROUP BY source, teacher
                """
            ).fetchall()

            unique_rows = conn.execute(
                """
                SELECT source, COUNT(DISTINCT pool_task_key) AS unique_tasks
                FROM rollouts
                GROUP BY source
                """
            ).fetchall()

            cell_rows = conn.execute(
                """
                WITH task_grades AS (
                    SELECT source, teacher, pool_task_key, AVG(grade) AS task_grade
                    FROM rollouts
                    WHERE grade IS NOT NULL
                      AND COALESCE(outcome, '') NOT IN ('infra_error', 'unavailable')
                    GROUP BY source, teacher, pool_task_key
                )
                SELECT source,
                       teacher,
                       COUNT(*) AS graded_tasks,
                       AVG(task_grade) AS mean_reward,
                       SUM(task_grade) AS sum_grade,
                       SUM(task_grade * task_grade) AS sum_sq_grade
                FROM task_grades
                GROUP BY source, teacher
                """
            ).fetchall()

        max_planned_by_source: dict[str, int] = {}
        seen_teachers: set[str] = set()
        for r in planned_rows:
            src = r["source"]
            pt = int(r["planned_tasks"] or 0)
            if pt > max_planned_by_source.get(src, 0):
                max_planned_by_source[src] = pt
            if r["teacher"]:
                seen_teachers.add(r["teacher"])

        unique_by_source: dict[str, int] = {r["source"]: int(r["unique_tasks"] or 0) for r in unique_rows}

        cell_stats: dict[tuple[str, str], dict[str, Any]] = {}
        for r in cell_rows:
            cell_stats[(r["source"], r["teacher"])] = dict(r)
            if r["teacher"]:
                seen_teachers.add(r["teacher"])

        all_teachers = list(TEACHER_ORDER) + sorted(t for t in seen_teachers if t not in TEACHER_ORDER)
        active_teachers = [t for t in all_teachers if t not in RETIRED_TEACHERS]
        all_sources = sorted(set(max_planned_by_source) | set(unique_by_source))

        area_rank = {a: idx for idx, a in enumerate(AREA_ORDER)}
        present_areas: set[str] = set()
        sources_out: list[dict[str, Any]] = []
        excluded_sft_only: list[dict[str, Any]] = []
        excluded_atlas: list[dict[str, Any]] = []

        for src in all_sources:
            total_tasks = max(max_planned_by_source.get(src, 0), unique_by_source.get(src, 0))
            if total_tasks <= 0:
                continue
            if src in SFT_ONLY_SOURCES:
                excluded_sft_only.append({"source": src, "total_tasks": total_tasks})
                continue
            if src in EXCLUDED_TRAINING_SOURCES:
                excluded_atlas.append(
                    {"source": src, "total_tasks": total_tasks, "reason": EXCLUDED_TRAINING_SOURCES[src]}
                )
                continue
            threshold = min(min_tasks, total_tasks)
            area = source_area(src)
            present_areas.add(area)

            cells: dict[str, dict[str, Any]] = {}
            for teacher in all_teachers:
                st = cell_stats.get((src, teacher))
                graded_tasks = int(st["graded_tasks"]) if st else 0
                eligible = graded_tasks >= threshold
                if eligible and st is not None:
                    mean_reward = float(st["mean_reward"])
                    n = graded_tasks
                    sum_g = float(st["sum_grade"])
                    sum_sq = float(st["sum_sq_grade"])
                    if n >= 2:
                        sample_var = max(0.0, (sum_sq - (sum_g * sum_g) / n) / (n - 1))
                        ci_half: float | None = round(1.96 * math.sqrt(sample_var / n), 4)
                        ci_low = round(max(0.0, mean_reward - ci_half), 4)
                        ci_high = round(min(1.0, mean_reward + ci_half), 4)
                    else:
                        ci_half = None
                        ci_low = round(mean_reward, 4)
                        ci_high = round(mean_reward, 4)
                    cells[teacher] = {
                        "eligible": True,
                        "graded_tasks": graded_tasks,
                        "threshold": threshold,
                        "mean_reward": round(mean_reward, 4),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "ci_half": ci_half,
                    }
                else:
                    cells[teacher] = {
                        "eligible": False,
                        "graded_tasks": graded_tasks,
                        "threshold": threshold,
                        "mean_reward": None,
                        "observed_mean_reward": round(float(st["mean_reward"]), 4) if st else None,
                        "ci_low": None,
                        "ci_high": None,
                        "ci_half": None,
                    }

            active_eligible = [
                (t, cells[t]["mean_reward"])
                for t in active_teachers
                if cells[t]["eligible"] and cells[t]["mean_reward"] is not None
            ]
            if active_eligible:
                best_val = max(r for _, r in active_eligible)
                worst_val = min(r for _, r in active_eligible)
                spread: float | None = round(best_val - worst_val, 4) if len(active_eligible) >= 2 else 0.0
                best_teachers = [t for t, r in active_eligible if abs(r - best_val) < 1e-9]
            else:
                spread = None
                best_teachers = []

            sources_out.append(
                {
                    "source": src,
                    "area": area,
                    "total_tasks": total_tasks,
                    "threshold": threshold,
                    "eligible_teachers": len(active_eligible),
                    "spread": spread,
                    "best_teachers": best_teachers,
                    "cells": cells,
                }
            )

        sources_out.sort(
            key=lambda x: (
                area_rank.get(x["area"], len(AREA_ORDER)),
                0 if x["spread"] is not None else 1,
                -(x["spread"] if x["spread"] is not None else -1.0),
                -x["eligible_teachers"],
                x["source"],
            )
        )

        areas_out = [a for a in AREA_ORDER if a in present_areas] + sorted(present_areas - set(AREA_ORDER))
        return {
            "min_tasks_cap": min_tasks,
            "areas": areas_out,
            "teachers": [
                {
                    "teacher": t,
                    "display_name": TEACHER_DISPLAY.get(t, t),
                    "short_name": TEACHER_SHORT.get(t, t),
                    "retired": t in RETIRED_TEACHERS,
                }
                for t in all_teachers
            ],
            "sources": sources_out,
            "excluded_sft_only": excluded_sft_only,
            "excluded_atlas": excluded_atlas,
            "atlas_revision": ATLAS_SOURCE_REVISION,
            "as_of": datetime.fromtimestamp(archive["read_at"], UTC).isoformat() if archive else None,
            "archive_readable": bool(archive and archive["readable"]),
            "refresh": self.status_dict(),
        }

    def query_tasks(
        self,
        *,
        q: str = "",
        teacher: str = "all",
        source: str = "all",
        mode: str = "all",
        pass_fail: str = "all",
        length_stop: str = "all",
        sort: str = "teachers",
        order: str = "desc",
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Filter and paginate tasks (grouped by pool_task_key) with per-teacher rollouts."""
        restricted = ", ".join("?" for _ in AGGREGATE_ONLY_SOURCES)
        where = [f"source NOT IN ({restricted})"]
        params: list[Any] = list(AGGREGATE_ONLY_SOURCES)

        if q.strip():
            like = f"%{q.strip()}%"
            where.append("(task_id LIKE ? OR pool_task_key LIKE ? OR source LIKE ?)")
            params.extend([like, like, like])
        if teacher and teacher != "all":
            where.append("teacher = ?")
            params.append(teacher)
        if source and source != "all":
            where.append("source = ?")
            params.append(source)
        if mode and mode != "all":
            where.append("mode = ?")
            params.append(mode)
        if pass_fail == "pass":
            where.append("grade IS NOT NULL AND grade > 0")
        elif pass_fail == "fail":
            where.append("((grade IS NOT NULL AND grade <= 0) OR (error_class IS NOT NULL AND error_class != ''))")
        elif pass_fail == "ungraded":
            where.append("grade IS NULL AND (error_class IS NULL OR error_class = '')")
        elif pass_fail == "error":
            where.append("error_class IS NOT NULL AND error_class != ''")
        if length_stop == "yes":
            where.append("stop_reason IN ('length','context_length','max_tokens')")
        elif length_stop == "no":
            where.append("(stop_reason IS NULL OR stop_reason NOT IN ('length','context_length','max_tokens'))")

        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        sort_col = {
            "teachers": "teacher_count",
            "task_id": "task_id",
            "source": "source",
            "completion_tokens": "avg_completion_tokens",
            "turns": "max_turns",
            "length_stops": "length_stops",
        }.get(sort, "teacher_count")
        sort_dir = "ASC" if order.lower() == "asc" else "DESC"

        with self._connect() as conn:
            total_tasks = conn.execute(
                f"SELECT COUNT(DISTINCT pool_task_key) FROM rollouts {where_sql}",
                params,
            ).fetchone()[0]

            rows = conn.execute(
                f"""
                SELECT pool_task_key,
                       MIN(task_id) AS task_id,
                       MIN(source) AS source,
                       GROUP_CONCAT(DISTINCT mode) AS modes,
                       GROUP_CONCAT(DISTINCT harness) AS harnesses,
                       COUNT(*) AS teacher_count,
                       GROUP_CONCAT(DISTINCT teacher) AS teachers,
                       ROUND(AVG(COALESCE(completion_tokens, 0)), 1) AS avg_completion_tokens,
                       MAX(COALESCE(turns, 1)) AS max_turns,
                       SUM(CASE WHEN stop_reason IN ('length','context_length','max_tokens')
                                THEN 1 ELSE 0 END) AS length_stops,
                       SUM(CASE WHEN grade IS NOT NULL AND grade > 0 THEN 1 ELSE 0 END) AS passed_count,
                       SUM(CASE WHEN grade IS NOT NULL THEN 1 ELSE 0 END) AS graded_count,
                       SUM(CASE WHEN error_class IS NOT NULL AND error_class != '' THEN 1 ELSE 0 END) AS error_count
                FROM rollouts
                {where_sql}
                GROUP BY pool_task_key
                ORDER BY {sort_col} {sort_dir}, pool_task_key ASC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

            # Available filter facets (global).
            teachers_facet = [
                {
                    "teacher": r["teacher"],
                    "display_name": TEACHER_DISPLAY.get(r["teacher"], r["teacher"]),
                    "count": r["cnt"],
                }
                for r in conn.execute("SELECT teacher, COUNT(*) AS cnt FROM rollouts GROUP BY teacher ORDER BY teacher")
            ]
            sources_facet = [
                {"source": r["source"], "count": r["cnt"]}
                for r in conn.execute(
                    "SELECT source, COUNT(*) AS cnt FROM rollouts GROUP BY source ORDER BY cnt DESC, source ASC"
                )
            ]

        items = [
            {
                "pool_task_key": r["pool_task_key"],
                "task_id": r["task_id"],
                "source": r["source"],
                "modes": sorted((r["modes"] or "").split(",")) if r["modes"] else [],
                "harnesses": sorted((r["harnesses"] or "").split(",")) if r["harnesses"] else [],
                "teacher_count": int(r["teacher_count"]),
                "teachers": sorted((r["teachers"] or "").split(",")) if r["teachers"] else [],
                "avg_completion_tokens": float(r["avg_completion_tokens"] or 0),
                "max_turns": int(r["max_turns"] or 1),
                "length_stops": int(r["length_stops"] or 0),
                "passed_count": int(r["passed_count"] or 0),
                "graded_count": int(r["graded_count"] or 0),
                "error_count": int(r["error_count"] or 0),
            }
            for r in rows
        ]
        return {
            "total_tasks": total_tasks,
            "offset": offset,
            "limit": limit,
            "rows": items,
            "facets": {
                "teachers": teachers_facet,
                "sources": sources_facet,
            },
        }

    def _read_parquet_detail_row(self, parquet_path: str, row_index: int, pool_task_key: str) -> dict[str, Any]:
        with self._cache_lock:
            cache_key = (self._row_cache_generation, parquet_path, row_index)
            cached = self._row_cache.get(cache_key)
            if cached is not None:
                self._row_cache.move_to_end(cache_key)
                return cached

        detail: dict[str, Any] | None = None
        sp = StoragePath(parquet_path)
        with sp.open("rb") as stream:
            pf = pq.ParquetFile(stream, pre_buffer=False)
            available = set(pf.schema_arrow.names)
            cols = [c for c in DETAIL_COLUMNS if c in available]
            # Locate the row group containing row_index, then stream in 4-row Arrow batches
            # with use_threads=False and pre_buffer=False so huge transcripts never spike RAM.
            rg_idx: int | None = None
            local_idx = row_index
            for rg in range(pf.num_row_groups):
                rg_rows = pf.metadata.row_group(rg).num_rows
                if 0 <= local_idx < rg_rows:
                    rg_idx = rg
                    break
                local_idx -= rg_rows

            if rg_idx is not None:
                seen = 0
                for batch in pf.iter_batches(batch_size=4, row_groups=[rg_idx], columns=cols, use_threads=False):
                    if seen <= local_idx < seen + batch.num_rows:
                        pos = local_idx - seen
                        cand = {c: batch.column(c)[pos].as_py() for c in cols}
                        if not cand.get("pool_task_key") or cand.get("pool_task_key") == pool_task_key:
                            detail = cand
                        break
                    seen += batch.num_rows

            if detail is None and "pool_task_key" in available:
                # Fallback if parquet was rewritten since indexing: scan only pool_task_key, then 4-row read.
                match_rg: int | None = None
                match_local = 0
                for rg in range(pf.num_row_groups):
                    offset = 0
                    for key_batch in pf.iter_batches(
                        batch_size=256, row_groups=[rg], columns=["pool_task_key"], use_threads=False
                    ):
                        keys = key_batch.column("pool_task_key").to_pylist()
                        for i, k in enumerate(keys):
                            if k == pool_task_key:
                                match_rg = rg
                                match_local = offset + i
                        offset += len(keys)
                if match_rg is not None:
                    seen = 0
                    for batch in pf.iter_batches(batch_size=4, row_groups=[match_rg], columns=cols, use_threads=False):
                        if seen <= match_local < seen + batch.num_rows:
                            pos = match_local - seen
                            detail = {c: batch.column(c)[pos].as_py() for c in cols}
                            break
                        seen += batch.num_rows

        if detail is None:
            detail = {}

        with self._cache_lock:
            self._row_cache[cache_key] = detail
            self._row_cache.move_to_end(cache_key)
            while len(self._row_cache) > self._row_cache_max:
                self._row_cache.popitem(last=False)
        return detail

    def _read_evidence_for_task(self, parquet_path: str, shard_id: str, pool_task_key: str) -> dict[str, Any] | None:
        """Read the packed archives/<shard_id>/evidence.parquet row for one pool_task_key in bounded 4-row batches."""
        marker = f"/rollouts/{shard_id}.parquet"
        if marker not in parquet_path:
            return None
        ev_path = parquet_path.replace(marker, f"/archives/{shard_id}/evidence.parquet")
        cache_key = (ev_path, pool_task_key)
        with self._cache_lock:
            if cache_key in self._evidence_cache:
                self._evidence_cache.move_to_end(cache_key)
                return self._evidence_cache[cache_key]

        ev_obj: dict[str, Any] | None = None
        try:
            sp = StoragePath(ev_path)
            if sp.exists():
                with sp.open("rb") as stream:
                    pf = pq.ParquetFile(stream, pre_buffer=False)
                    available = set(pf.schema_arrow.names)
                    if "pool_task_key" in available and "evidence" in available:
                        # Pass 1: locate the last matching row index using only the small key column.
                        match_rg: int | None = None
                        match_local = 0
                        for rg in range(pf.num_row_groups):
                            offset = 0
                            for key_batch in pf.iter_batches(
                                batch_size=256, row_groups=[rg], columns=["pool_task_key"], use_threads=False
                            ):
                                keys = key_batch.column("pool_task_key").to_pylist()
                                for i, k in enumerate(keys):
                                    if k == pool_task_key:
                                        match_rg = rg
                                        match_local = offset + i
                                offset += len(keys)
                        # Pass 2: stream only the target row group in 4-row batches to extract that single evidence JSON.
                        if match_rg is not None:
                            seen = 0
                            for batch in pf.iter_batches(
                                batch_size=4, row_groups=[match_rg], columns=["evidence"], use_threads=False
                            ):
                                if seen <= match_local < seen + batch.num_rows:
                                    raw = batch.column("evidence")[match_local - seen].as_py()
                                    if raw:
                                        ev_obj = json.loads(raw)
                                    break
                                seen += batch.num_rows
        except Exception as err:
            logger.debug("Could not read evidence for %s (%s): %s", shard_id, pool_task_key, err)

        with self._cache_lock:
            self._evidence_cache[cache_key] = ev_obj
            self._evidence_cache.move_to_end(cache_key)
            while len(self._evidence_cache) > self._evidence_cache_max:
                self._evidence_cache.popitem(last=False)
        return ev_obj

    def get_task_detail(self, task_key: str) -> dict[str, Any] | None:
        """Load all teacher rollouts for a given pool_task_key (or task_id)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rollouts WHERE pool_task_key = ? ORDER BY teacher ASC, mode ASC",
                (task_key,),
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT * FROM rollouts WHERE task_id = ? ORDER BY teacher ASC, mode ASC",
                    (task_key,),
                ).fetchall()
        if not rows:
            return None

        meta_rows = [dict(r) for r in rows if r["source"] not in AGGREGATE_ONLY_SOURCES]
        if not meta_rows:
            return None
        details: dict[int, dict[str, Any]] = {}
        evidences: dict[int, dict[str, Any] | None] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs_det = {
                pool.submit(
                    self._read_parquet_detail_row, r["parquet_path"], int(r["row_index"]), r["pool_task_key"]
                ): idx
                for idx, r in enumerate(meta_rows)
            }
            futs_ev = {
                pool.submit(self._read_evidence_for_task, r["parquet_path"], r["shard_id"], r["pool_task_key"]): idx
                for idx, r in enumerate(meta_rows)
            }
            for fut in as_completed(futs_det):
                idx = futs_det[fut]
                try:
                    details[idx] = fut.result()
                except Exception as err:
                    logger.warning("Could not read detail row for %s: %s", meta_rows[idx]["shard_id"], err)
                    details[idx] = {"transcript": None, "read_error": f"{type(err).__name__}: {err}"}
            for fut in as_completed(futs_ev):
                idx = futs_ev[fut]
                try:
                    evidences[idx] = fut.result()
                except Exception:
                    evidences[idx] = None

        prompt_text = ""
        rollouts_out: list[dict[str, Any]] = []
        for idx, meta in enumerate(meta_rows):
            det = details.get(idx, {})
            p_text, messages = parse_transcript(det.get("transcript"), stop_reason=meta.get("stop_reason"))
            if not prompt_text and p_text:
                prompt_text = p_text
            is_length_stop = (meta.get("stop_reason") or "") in LENGTH_STOP_REASONS
            grade = meta.get("grade")
            pass_status = (
                "pass"
                if (grade is not None and grade > 0)
                else ("fail" if grade is not None else ("error" if meta.get("error_class") else "ungraded"))
            )
            final_asst_text = ""
            for m in reversed(messages):
                if m.get("role") == "assistant" and m.get("content"):
                    final_asst_text = m["content"]
                    break
            rollouts_out.append(
                {
                    "teacher": meta["teacher"],
                    "display_name": TEACHER_DISPLAY.get(meta["teacher"], meta["teacher"]),
                    "mode": meta["mode"],
                    "harness": meta["harness"],
                    "shard_id": meta["shard_id"],
                    "parquet_path": meta["parquet_path"],
                    "row_index": meta["row_index"],
                    "stop_reason": meta["stop_reason"],
                    "is_length_stop": is_length_stop,
                    "outcome": meta["outcome"],
                    "grade": grade,
                    "pass_status": pass_status,
                    "training_exclusion_reason": meta["training_exclusion_reason"],
                    "error_class": meta["error_class"],
                    "prompt_tokens": meta["prompt_tokens"],
                    "completion_tokens": meta["completion_tokens"],
                    "turns": meta["turns"],
                    "wall_seconds": meta["wall_seconds"],
                    "teacher_repo": meta["teacher_repo"],
                    "teacher_revision": meta["teacher_revision"],
                    "teacher_license": meta["teacher_license"],
                    "task_license": meta["task_license"],
                    "sandbox_org": meta["sandbox_org"],
                    "declared_disk_gb": det.get("declared_disk_gb"),
                    "applied_disk_gb": det.get("applied_disk_gb"),
                    "run_id": det.get("run_id"),
                    "read_error": det.get("read_error"),
                    "messages": messages,
                    "grader_turn": parse_grader_evidence(
                        evidences.get(idx),
                        meta,
                        final_response_text=final_asst_text,
                        regrade_info=self._regrade_by_shard.get(meta["shard_id"]),
                    ),
                }
            )

        # Sort rollouts in canonical teacher order.
        order_idx = {t: i for i, t in enumerate(TEACHER_ORDER)}
        rollouts_out.sort(key=lambda r: (order_idx.get(r["teacher"], 99), r["mode"]))

        first = meta_rows[0]
        return {
            "pool_task_key": first["pool_task_key"],
            "task_id": first["task_id"],
            "source": first["source"],
            "task_license": first["task_license"],
            "prompt": prompt_text,
            "rollouts": rollouts_out,
        }
