# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CommonTraces (commontraces.org) teacher catalog and per-teacher SFT chat ingestion.

Every trace on commontraces.org is published under CC0-1.0 by its contributor, but
commontraces.org/terms section 4 leaves each model provider's terms in force. This module
maps each raw snapshot ``model`` string onto the model-license record in
:mod:`finestore.rl.model_licenses` that governs it, and builds a per-teacher Datakit SFT chat
source under ``commontraces/<teacher_id>`` only while :func:`check_model_license` passes for SFT
traces and the snapshot keeps pure single-teacher conversations for that teacher:

- Weights on the Blue Oak Council permissive list, or OpenMDW, pass automatically.
- Every other model escalates until a person records one judgment for it against
  :data:`finestore.rl.model_licenses.MODEL_LICENSE_REGISTRY_ISSUE`. Nothing here decides a
  model license on its own, and only a recorded denial fails a model; a failing or unresolved
  model simply has no SFT source.
"""

import gzip
import hashlib
import json
import logging
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.licenses import LicenseCheckVerdict
from finestore.rl.model_licenses import ModelLicenseCheck, ModelUse, check_model_license, find_model_license
from fray.types import ResourceConfig
from openai_harmony import Message
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from marin.datakit.chat_normalize import (
    CHAT_NORMALIZE_VERSION,
    CHAT_SCHEMA,
    ConvertedChatData,
    has_stalled_tool_call,
    normalize_chat_source,
    validate_chat_messages,
    validate_tool_definitions,
)
from marin.datakit.download.http_session import build_retrying_session
from marin.datakit.download.rollout_transforms import (
    checked_openai_chat_document,
    load_parquet_batched,
)
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec

logger = logging.getLogger(__name__)

COMMONTRACES_REPOSITORY = "commontraces.org"
COMMONTRACES_INDEX_URL = "https://files.commontraces.org/exports/index.jsonl.gz"
COMMONTRACES_INDEX_SHA256 = "7605007c08d12bff07d36c221be9c9e2ff4e5bb291406ee3b7d6d83ff745c8d5"
COMMONTRACES_SNAPSHOT_RELATIVE = f"raw/commontraces/snapshots/{COMMONTRACES_INDEX_SHA256[:12]}/index.jsonl.gz"
SOURCE_PREFIX = "commontraces"
RAW_TRACE_FILE = "traces.parquet"
TRANSFORM_VERSION = "2026.12.26.1"
COUNTER_PREFIX = "commontraces/chat"
_USER_AGENT = "marin-datakit/1.0 (+https://github.com/marin-community/marin)"
_DOWNLOAD_MAX_WORKERS = 16
_DOWNLOAD_TIMEOUT = (15, 120)
_SAFE_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]+")

RAW_TRACE_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("teacher_id", pa.string(), nullable=False),
        pa.field("model", pa.string(), nullable=False),
        pa.field("harness", pa.string()),
        pa.field("title", pa.string()),
        pa.field("outcome", pa.string()),
        pa.field("steps", pa.int64(), nullable=False),
        pa.field("bytes", pa.int64(), nullable=False),
        pa.field("url", pa.string(), nullable=False),
        pa.field("file", pa.string(), nullable=False),
        pa.field("trace_jsonl", pa.string(), nullable=False),
    ]
)

SOURCE_CHAT_SCHEMA = pa.schema(
    [
        *CHAT_SCHEMA,
        pa.field("teacher", pa.string(), nullable=False),
        pa.field("harness", pa.string()),
    ]
)


class CommonTracesSnapshotState(StrEnum):
    """What the sealed snapshot still holds for one teacher once a trace must name one model."""

    PURE_CONVERSATIONS = "pure-conversations"
    MIXED_ONLY = "mixed-only"
    UNAUDITED = "unaudited"


COMMONTRACES_MODEL_USE = ModelUse.SFT_TRACES


@dataclass(frozen=True)
class CommonTracesTeacherSpec:
    """One CommonTraces teacher, named by the model-license record that governs its outputs."""

    teacher_id: str
    snapshot_state: CommonTracesSnapshotState
    rough_token_count_b: float = 0.0

    @property
    def source_name(self) -> str:
        return f"{SOURCE_PREFIX}/{self.teacher_id}"

    @property
    def license_check(self) -> ModelLicenseCheck:
        """This teacher's model-license verdict for SFT-trace use."""
        return check_model_license(self.teacher_id, COMMONTRACES_MODEL_USE)


# Every teacher identity of the pinned snapshot (sha256 7605007c08d1...), one entry per
# model-license record the 262 distinct raw ``model`` strings resolve to. ``rough_token_count_b``
# is the measured Marin-tokenizer training-token weight of each completed SFT registration
# receipt. A teacher is named by its record id, so its license state never lives here.
_TEACHER_SPECS: tuple[CommonTracesTeacherSpec, ...] = (
    # Teachers whose indexed traces keep pure single-teacher conversations.
    CommonTracesTeacherSpec(
        teacher_id="deepseek-v4.1-flash",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.051273,
    ),
    CommonTracesTeacherSpec(
        teacher_id="deepseek-v4-flash",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000671,
    ),
    CommonTracesTeacherSpec(
        teacher_id="deepseek-v4-pro",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000534,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen4-35b-a3b",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.039561,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.8-27b",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.001099,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.6-27b",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000083,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.5-9b",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000015,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-5.2",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.002191,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-5.3-flash",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.001852,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-4.7",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000040,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-4.7-flash",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000033,
    ),
    CommonTracesTeacherSpec(
        teacher_id="inkling-2-small",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000498,
    ),
    CommonTracesTeacherSpec(
        teacher_id="inkling-2-mini",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000040,
    ),
    CommonTracesTeacherSpec(
        teacher_id="muse-glimmer-1.5-30b",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000476,
    ),
    CommonTracesTeacherSpec(
        teacher_id="nex-n2.6",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000032,
    ),
    CommonTracesTeacherSpec(
        teacher_id="xing4.1-preview",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000232,
    ),
    CommonTracesTeacherSpec(
        teacher_id="nemotron-3.5-super-vl",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000024,
    ),
    CommonTracesTeacherSpec(
        teacher_id="nemotron-3.5-lightning",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000028,
    ),
    CommonTracesTeacherSpec(
        teacher_id="mimo-v2.6-pro",
        snapshot_state=CommonTracesSnapshotState.PURE_CONVERSATIONS,
        rough_token_count_b=0.000012,
    ),
    # Teachers whose every indexed trace switches models mid-conversation, so nothing survives.
    CommonTracesTeacherSpec(teacher_id="inkling", snapshot_state=CommonTracesSnapshotState.MIXED_ONLY),
    CommonTracesTeacherSpec(teacher_id="dots3-note-prev", snapshot_state=CommonTracesSnapshotState.MIXED_ONLY),
    # Identities whose purity is not audited because their model license is still unresolved.
    CommonTracesTeacherSpec(teacher_id="anthropic-claude", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="openai-gpt-codex", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="google-gemini", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="cursor-composer", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="cognition-devin-swe", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="xai-grok", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="alibaba-qwen-max", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="sensetime-sensenova", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="meta-muse-proprietary", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="subquadratic-savant", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="moonshot-kimi", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="stepfun-step-5", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="zai-glm-5.3-5.4", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="minimax-m2.7-m3-m4", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="qwen3.8-flash-next", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="tencent-hunyuan-hy", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(teacher_id="mistral-5", snapshot_state=CommonTracesSnapshotState.UNAUDITED),
    CommonTracesTeacherSpec(
        teacher_id="excluded-synthetic-placeholder", snapshot_state=CommonTracesSnapshotState.UNAUDITED
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-ambiguous-deepseek-alias", snapshot_state=CommonTracesSnapshotState.UNAUDITED
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-ambiguous-glm-alias", snapshot_state=CommonTracesSnapshotState.UNAUDITED
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-ambiguous-qwen-or-finetune", snapshot_state=CommonTracesSnapshotState.UNAUDITED
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-unidentified-stealth-router", snapshot_state=CommonTracesSnapshotState.UNAUDITED
    ),
)

COMMONTRACES_TEACHER_CATALOG: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {spec.teacher_id: spec for spec in _TEACHER_SPECS}
)


def commontraces_teacher_is_registerable(spec: CommonTracesTeacherSpec, check: ModelLicenseCheck) -> bool:
    """Whether a teacher becomes an SFT source: its model license passes and conversations survive."""
    return (
        check.verdict is LicenseCheckVerdict.PASS and spec.snapshot_state is CommonTracesSnapshotState.PURE_CONVERSATIONS
    )


REGISTERABLE_COMMONTRACES_TEACHERS: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {spec.teacher_id: spec for spec in _TEACHER_SPECS if commontraces_teacher_is_registerable(spec, spec.license_check)}
)

# The snapshot's raw ``model`` strings that the shared records do not resolve to their own teacher.
# These win over record resolution: a router or family string can name a record of its own and still
# share one registration receipt. A string in neither place resolves through a record's ids and
# aliases, then falls back to an ambiguous or unidentified identity.
_RAW_MODEL_TO_TEACHER: Mapping[str, str] = MappingProxyType(
    {
        "deepseek/deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-1214": "deepseek-v4.1-flash",
        "june/cn:deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "commandcode/deepseek-deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-1017": "deepseek-v4.1-flash",
        "group/deepseek-v4.1f": "deepseek-v4.1-flash",
        "deepseek/deepseek-v4.1-flash-1214": "deepseek-v4.1-flash",
        "ct102/shihuang259/deepseek-v4-1-flash-261017": "deepseek-v4.1-flash",
        "commandcode/deepseek/deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash",
        "deepseek-v4-1-flash-1017": "deepseek-v4.1-flash",
        "deepseekv4.1-flash-1214": "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-fast": "deepseek-v4.1-flash",
        "dx-1catai/DeepSeek-V4.1-Flash": "deepseek-v4.1-flash",
        "deepseek-ai/deepseek-v4-flash-0731": "deepseek-v4-flash",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-64k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-128k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-160k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-256k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-100k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-200k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-w8a16": "qwen4-35b-a3b",
        "qwen3.8-27b-64k": "qwen3.8-27b",
        "qwen3.8-27b-400k": "qwen3.8-27b",
        "inkling-2-small-free": "inkling-2-small",
        "Inkling 2 Mini": "inkling-2-mini",
        "inkling2-mini": "inkling-2-mini",
    }
)


def classify_commontraces_model(raw_model: str | None) -> CommonTracesTeacherSpec:
    """Classify any raw CommonTraces ``model`` string into the cataloged teacher it names.

    The snapshot's own strings resolve first through :data:`_RAW_MODEL_TO_TEACHER`, then through
    the ids and aliases of the shared model-license records. Every other string falls through to
    the ambiguous, synthetic or unidentified identity whose record carries its own license state,
    so an unrecognized string never reaches a teacher whose record passes.
    """
    if raw_model is not None:
        teacher_id = _RAW_MODEL_TO_TEACHER.get(raw_model)
        if teacher_id is not None:
            return COMMONTRACES_TEACHER_CATALOG[teacher_id]
        record = find_model_license(raw_model)
        if record is not None and record.model_id in COMMONTRACES_TEACHER_CATALOG:
            return COMMONTRACES_TEACHER_CATALOG[record.model_id]
    if raw_model is None or raw_model in ("<synthetic>", "mixed", "default", "auto", "the requested model"):
        return COMMONTRACES_TEACHER_CATALOG["excluded-synthetic-placeholder"]
    lower = raw_model.lower()
    if "claude" in lower:
        return COMMONTRACES_TEACHER_CATALOG["anthropic-claude"]
    if "gpt-" in lower or "codex-auto-review" in lower:
        return COMMONTRACES_TEACHER_CATALOG["openai-gpt-codex"]
    if "gemini" in lower:
        return COMMONTRACES_TEACHER_CATALOG["google-gemini"]
    if lower.startswith("composer-"):
        return COMMONTRACES_TEACHER_CATALOG["cursor-composer"]
    if lower in ("swe-2", "devin/swe-2"):
        return COMMONTRACES_TEACHER_CATALOG["cognition-devin-swe"]
    if lower == "grok-bot":
        return COMMONTRACES_TEACHER_CATALOG["xai-grok"]
    if "qwen3.8-max" in lower or "qwen4-max" in lower:
        return COMMONTRACES_TEACHER_CATALOG["alibaba-qwen-max"]
    if "sensenova" in lower:
        return COMMONTRACES_TEACHER_CATALOG["sensetime-sensenova"]
    if "muse-spark" in lower or "muse-ember" in lower:
        return COMMONTRACES_TEACHER_CATALOG["meta-muse-proprietary"]
    if "subq-savant" in lower:
        return COMMONTRACES_TEACHER_CATALOG["subquadratic-savant"]
    if any(token in lower for token in ("kimi", "k2p5", "k2p6", "k2p7", "k3-256k", "k3.1-pro", "k3.2-flash")) or (
        lower == "k3"
    ):
        return COMMONTRACES_TEACHER_CATALOG["moonshot-kimi"]
    if "step-5" in lower:
        return COMMONTRACES_TEACHER_CATALOG["stepfun-step-5"]
    if lower in ("glm-5.4", "ai/glm-5.4", "glm-5.3"):
        return COMMONTRACES_TEACHER_CATALOG["zai-glm-5.3-5.4"]
    if "minimax" in lower and "deepseek" not in lower:
        return COMMONTRACES_TEACHER_CATALOG["minimax-m2.7-m3-m4"]
    if "qwen3.8-flash-next" in lower:
        return COMMONTRACES_TEACHER_CATALOG["qwen3.8-flash-next"]
    if any(token in lower for token in ("hy4-flash", "hy4flash", "hy3-")):
        return COMMONTRACES_TEACHER_CATALOG["tencent-hunyuan-hy"]
    if "mistral5" in lower or "mistral-5" in lower:
        return COMMONTRACES_TEACHER_CATALOG["mistral-5"]
    if "deepseek" in lower:
        return COMMONTRACES_TEACHER_CATALOG["excluded-ambiguous-deepseek-alias"]
    if "glm" in lower:
        return COMMONTRACES_TEACHER_CATALOG["excluded-ambiguous-glm-alias"]
    if "qwen" in lower or "unbound" in lower:
        return COMMONTRACES_TEACHER_CATALOG["excluded-ambiguous-qwen-or-finetune"]
    return COMMONTRACES_TEACHER_CATALOG["excluded-unidentified-stealth-router"]


def _load_pinned_index_bytes() -> bytes:
    snapshot_path = StoragePath(prefix_join(marin_prefix(), COMMONTRACES_SNAPSHOT_RELATIVE))
    if snapshot_path.exists():
        raw = snapshot_path.read_bytes()
    else:
        session = build_retrying_session()
        response = session.get(COMMONTRACES_INDEX_URL, headers={"User-Agent": _USER_AGENT}, timeout=_DOWNLOAD_TIMEOUT)
        response.raise_for_status()
        raw = response.content
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != COMMONTRACES_INDEX_SHA256:
        raise ValueError(f"CommonTraces index SHA-256 mismatch: expected {COMMONTRACES_INDEX_SHA256}, got {actual_sha}")
    return raw


def _fetch_trace_jsonl(url: str) -> str:
    session = build_retrying_session()
    response = session.get(url, headers={"User-Agent": _USER_AGENT}, timeout=_DOWNLOAD_TIMEOUT)
    response.raise_for_status()
    payload = response.content
    if payload[:2] == b"\x1f\x8b":
        payload = gzip.decompress(payload)
    return payload.decode("utf-8")


def _registerable_teacher(teacher_id: str) -> CommonTracesTeacherSpec:
    """Return the registerable spec for one teacher, or refuse with the state that withholds it."""
    spec = REGISTERABLE_COMMONTRACES_TEACHERS.get(teacher_id)
    if spec is not None:
        return spec
    cataloged = COMMONTRACES_TEACHER_CATALOG.get(teacher_id)
    if cataloged is None:
        raise ValueError(f"No CommonTraces teacher {teacher_id!r} in the pinned snapshot catalog")
    check = cataloged.license_check
    raise ValueError(
        f"CommonTraces teacher {teacher_id!r} is not registerable: model license "
        f"{check.verdict.value} ({check.rule_id.value}) for {COMMONTRACES_MODEL_USE.value} "
        f"at {check.evidence_url}; snapshot state {cataloged.snapshot_state.value}"
    )


def download_commontraces_teacher(teacher_id: str, output_path: str) -> dict[str, Any]:
    """Download all pinned CommonTraces traces for one registerable teacher into Parquet."""
    _registerable_teacher(teacher_id)
    index_bytes = _load_pinned_index_bytes()
    selected: list[dict[str, Any]] = []
    for line in gzip.decompress(index_bytes).decode("utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") != "trace":
            continue
        if classify_commontraces_model(entry.get("model")).teacher_id == teacher_id:
            selected.append(entry)
    if not selected:
        raise ValueError(f"Pinned CommonTraces snapshot has no traces for teacher {teacher_id!r}")

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(_DOWNLOAD_MAX_WORKERS, len(selected))) as pool:
        futures = {pool.submit(_fetch_trace_jsonl, entry["file"]): entry for entry in selected}
        for future in as_completed(futures):
            entry = futures[future]
            trace_jsonl = future.result()
            records.append(
                {
                    "id": str(entry["id"]),
                    "teacher_id": teacher_id,
                    "model": str(entry["model"]),
                    "harness": entry.get("harness"),
                    "title": entry.get("title"),
                    "outcome": entry.get("outcome"),
                    "steps": int(entry.get("steps") or 0),
                    "bytes": int(entry.get("bytes") or 0),
                    "url": str(entry["url"]),
                    "file": str(entry["file"]),
                    "trace_jsonl": trace_jsonl,
                }
            )
    records.sort(key=lambda item: item["id"])
    destination = StoragePath(prefix_join(output_path, RAW_TRACE_FILE))
    destination.parent.mkdirs()
    table = pa.Table.from_pylist(records, schema=RAW_TRACE_SCHEMA)
    with destination.open("wb") as stream:
        pq.write_table(table, stream)
    return {
        "teacher_id": teacher_id,
        "selected_traces": len(selected),
        "downloaded_traces": len(records),
    }


def _extract_text_content(content: object) -> tuple[str | None, bool]:
    """Return ``(text, has_multimodal)`` for a session-trace message content field."""
    if content is None:
        return None, False
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError(f"Unexpected content block: {type(block).__name__}")
            block_type = block.get("type")
            if block_type == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            else:
                return None, True
        return "\n".join(parts), False
    raise ValueError(f"Unsupported message content type: {type(content).__name__}")


def _json_schema_type(value: object) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _inferred_tool_definitions(observed_tools: dict[str, dict[str, set[str]]]) -> list[dict[str, Any]]:
    definitions: list[dict[str, Any]] = []
    for name in sorted(observed_tools):
        properties: dict[str, dict[str, Any]] = {}
        for arg_name, arg_types in sorted(observed_tools[name].items()):
            if len(arg_types) == 1:
                properties[arg_name] = {"type": next(iter(arg_types))}
            else:
                properties[arg_name] = {}
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "additionalProperties": True,
                    },
                },
            }
        )
    return definitions


def _parse_tool_calls(
    raw_calls: object,
    *,
    turn_index: int,
    seen_call_ids: set[str],
    id_remap: dict[str, str],
    observed_tools: dict[str, dict[str, set[str]]],
) -> list[dict[str, Any]]:
    if not raw_calls:
        return []
    if not isinstance(raw_calls, list):
        raise ValueError("toolCalls must be a list")
    parsed: list[dict[str, Any]] = []
    for call_index, call in enumerate(raw_calls):
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ValueError("Each toolCall requires a function object")
        function = call["function"]
        tool_name = function.get("name")
        if not isinstance(tool_name, str) or _SAFE_TOOL_NAME.fullmatch(tool_name) is None:
            raise ValueError(f"Invalid tool name: {tool_name!r}")
        raw_args = function.get("arguments")
        if raw_args is None or raw_args == "":
            args_dict: dict[str, Any] = {}
        elif isinstance(raw_args, str):
            loaded = json.loads(raw_args)
            if not isinstance(loaded, dict):
                raise ValueError("Tool call arguments must decode to a JSON object")
            args_dict = loaded
        elif isinstance(raw_args, dict):
            args_dict = raw_args
        else:
            raise ValueError("Unsupported tool call arguments type")
        raw_id = call.get("id")
        base_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{turn_index}_{call_index}"
        unique_id = base_id
        if unique_id in seen_call_ids:
            unique_id = f"{base_id}__{turn_index}_{call_index}"
        seen_call_ids.add(unique_id)
        if isinstance(raw_id, str) and raw_id:
            id_remap[raw_id] = unique_id
        tool_props = observed_tools.setdefault(tool_name, {})
        for key, value in args_dict.items():
            tool_props.setdefault(str(key), set()).add(_json_schema_type(value))
        parsed.append(
            {
                "id": unique_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": args_dict},
            }
        )
    return parsed


def _assistant_matches_teacher(msg: dict[str, Any], *, teacher_id: str, counter_prefix: str) -> bool:
    msg_model = msg.get("model")
    if isinstance(msg_model, str) and msg_model.strip():
        spec = classify_commontraces_model(msg_model)
        if spec.teacher_id != teacher_id or spec.license_check.verdict is not LicenseCheckVerdict.PASS:
            counters.pipeline.update_counter(f"{counter_prefix}/mixed_or_unresolved_model_filtered", 1)
            return False
    return True


def _merge_or_append_assistant(
    messages: list[dict[str, Any]],
    *,
    content_str: str,
    reasoning: str,
    calls: list[dict[str, Any]],
) -> list[str]:
    if messages and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls"):
        prev = messages[-1]
        if reasoning.strip():
            prev_reasoning = prev.get("reasoning_content") or ""
            prev["reasoning_content"] = f"{prev_reasoning}\n{reasoning.strip()}".strip()
        if content_str.strip():
            prev_content = prev.get("content") or ""
            prev["content"] = f"{prev_content}\n{content_str.strip()}".strip()
        if calls:
            prev["tool_calls"] = calls
            return [call["id"] for call in calls]
        return []
    assistant_turn: dict[str, Any] = {"role": "assistant", "content": content_str}
    if reasoning.strip():
        assistant_turn["reasoning_content"] = reasoning.strip()
    if calls:
        assistant_turn["tool_calls"] = calls
    messages.append(assistant_turn)
    return [call["id"] for call in calls]


def _trim_trailing_incomplete_turns(messages: list[dict[str, Any]]) -> None:
    while messages and messages[-1]["role"] in ("user", "tool"):
        messages.pop()
    while (
        messages
        and messages[-1]["role"] == "assistant"
        and not (messages[-1].get("content") or "").strip()
        and not messages[-1].get("tool_calls")
    ):
        messages.pop()
        while messages and messages[-1]["role"] == "user":
            messages.pop()


def _build_openai_messages(
    trace_lines: list[str], *, teacher_id: str, counter_prefix: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    events = [json.loads(line) for line in trace_lines if line.strip()]
    if not all(isinstance(event, dict) for event in events):
        counters.pipeline.update_counter(f"{counter_prefix}/malformed_event_filtered", 1)
        return None
    if not events or events[0].get("type") != "session":
        counters.pipeline.update_counter(f"{counter_prefix}/missing_session_header_filtered", 1)
        return None

    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []
    seen_user = False
    pending_call_ids: list[str] = []
    answered_call_ids: set[str] = set()
    seen_call_ids: set[str] = set()
    id_remap: dict[str, str] = {}
    observed_tools: dict[str, dict[str, set[str]]] = {}

    for index, event in enumerate(events[1:], start=1):
        if event.get("type") != "message":
            continue
        msg = event.get("message")
        if not isinstance(msg, dict):
            counters.pipeline.update_counter(f"{counter_prefix}/malformed_message_filtered", 1)
            return None
        role = msg.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            counters.pipeline.update_counter(f"{counter_prefix}/unsupported_role_filtered", 1)
            return None

        text, has_multimodal = _extract_text_content(msg.get("content"))
        if has_multimodal:
            counters.pipeline.update_counter(f"{counter_prefix}/multimodal_filtered", 1)
            return None

        if role in ("system", "developer"):
            if text and text.strip():
                if not seen_user:
                    system_parts.append(text.strip())
                elif pending_call_ids:
                    counters.pipeline.update_counter(f"{counter_prefix}/mid_session_system_filtered", 1)
                    return None
                elif messages and messages[-1]["role"] == "user":
                    messages[-1]["content"] = f"{messages[-1]['content']}\n\n{text.strip()}"
                else:
                    messages.append({"role": "user", "content": text.strip()})
            continue

        if role == "user":
            if not text or not text.strip():
                continue
            if pending_call_ids:
                break
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] = f"{messages[-1]['content']}\n\n{text.strip()}"
            elif messages and messages[-1]["role"] == "assistant" and not (messages[-1].get("content") or "").strip():
                break
            else:
                messages.append({"role": "user", "content": text.strip()})
            seen_user = True
            continue

        if role == "assistant":
            if not seen_user:
                counters.pipeline.update_counter(f"{counter_prefix}/missing_leading_user_filtered", 1)
                return None
            if not _assistant_matches_teacher(msg, teacher_id=teacher_id, counter_prefix=counter_prefix):
                return None
            if pending_call_ids:
                break
            reasoning = msg.get("reasoningContent") or msg.get("reasoning_content") or ""
            if not isinstance(reasoning, str):
                counters.pipeline.update_counter(f"{counter_prefix}/malformed_reasoning_filtered", 1)
                return None
            calls = _parse_tool_calls(
                msg.get("toolCalls") or msg.get("tool_calls"),
                turn_index=index,
                seen_call_ids=seen_call_ids,
                id_remap=id_remap,
                observed_tools=observed_tools,
            )
            content_str = text or ""
            if not content_str.strip() and not reasoning.strip() and not calls:
                continue
            new_pending = _merge_or_append_assistant(
                messages,
                content_str=content_str,
                reasoning=reasoning,
                calls=calls,
            )
            if new_pending:
                pending_call_ids = new_pending
                answered_call_ids.clear()
            continue

        if role == "tool":
            if not pending_call_ids:
                counters.pipeline.update_counter(f"{counter_prefix}/orphan_tool_observation_filtered", 1)
                return None
            raw_call_id = msg.get("toolCallId") or msg.get("tool_call_id")
            call_id = id_remap.get(raw_call_id, raw_call_id) if isinstance(raw_call_id, str) else None
            unanswered = [cid for cid in pending_call_ids if cid not in answered_call_ids]
            if call_id is None or call_id not in unanswered:
                if len(unanswered) == 1:
                    call_id = unanswered[0]
                else:
                    counters.pipeline.update_counter(f"{counter_prefix}/unmatched_tool_observation_filtered", 1)
                    return None
            messages.append({"role": "tool", "tool_call_id": call_id, "content": text or ""})
            answered_call_ids.add(call_id)
            if len(answered_call_ids) == len(pending_call_ids):
                pending_call_ids.clear()
                answered_call_ids.clear()

    _trim_trailing_incomplete_turns(messages)
    if not messages or messages[-1]["role"] != "assistant":
        counters.pipeline.update_counter(f"{counter_prefix}/no_assistant_reply_filtered", 1)
        return None
    if system_parts:
        messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return messages, _inferred_tool_definitions(observed_tools)


def row_to_chat_doc(row: dict[str, Any], *, teacher_id: str) -> list[dict[str, Any]]:
    """Convert one downloaded CommonTraces trace row into a validated Harmony chat document."""
    counter_prefix = f"{COUNTER_PREFIX}/{teacher_id}"
    trace_jsonl = row.get("trace_jsonl")
    if not isinstance(trace_jsonl, str) or not trace_jsonl.strip():
        counters.pipeline.update_counter(f"{counter_prefix}/empty_trace_filtered", 1)
        return []
    try:
        built = _build_openai_messages(
            trace_jsonl.splitlines(),
            teacher_id=teacher_id,
            counter_prefix=counter_prefix,
        )
    except (UnicodeError, ValueError) as error:
        counters.pipeline.update_counter(f"{counter_prefix}/parse_quarantined", 1)
        counters.pipeline.update_counter(f"{counter_prefix}/parse_quarantined/{type(error).__name__}", 1)
        return []
    if built is None:
        return []
    messages, tools = built
    kwargs = {"tools": tools} if tools else {}
    docs = checked_openai_chat_document(
        messages,
        f"{COMMONTRACES_REPOSITORY}/{teacher_id}",
        counter_prefix=counter_prefix,
        source_id=str(row["id"]),
        teacher=teacher_id,
        harness=row.get("harness"),
        **(dict(chat_template_kwargs=kwargs) if kwargs else {}),
    )
    if not docs:
        return []
    harmony_messages = [Message.from_dict(item) for item in docs[0]["messages"]]
    try:
        validate_chat_messages(harmony_messages)
        validate_tool_definitions(tools, harmony_messages)
    except ValueError as error:
        counters.pipeline.update_counter(f"{counter_prefix}/validation_quarantined", 1)
        counters.pipeline.update_counter(f"{counter_prefix}/validation_quarantined/{type(error).__name__}", 1)
        return []
    if has_stalled_tool_call(harmony_messages):
        counters.pipeline.update_counter(f"{counter_prefix}/repeated_tool_calls_filtered", 1)
        return []
    return docs


def transform_chat(input_path: str, output_path: str, *, teacher_id: str) -> ConvertedChatData:
    """Convert downloaded CommonTraces Parquet for one teacher into Harmony chat Parquet."""
    rows = (
        Dataset.from_list([prefix_join(input_path, RAW_TRACE_FILE)])
        .flat_map(load_parquet_batched)
        .flat_map(lambda row: row_to_chat_doc(row, teacher_id=teacher_id))
    )
    pipeline = rows.write_parquet(
        prefix_join(output_path, "data-{shard:05d}-of-{total:05d}.parquet"),
        schema=SOURCE_CHAT_SCHEMA,
        skip_existing=True,
    )
    outcome = ZephyrContext(
        name=f"commontraces-{teacher_id}-chat-transform",
        resources=ResourceConfig(cpu=1, ram="8g"),
    ).execute(pipeline)
    return ConvertedChatData(output_dir=output_path, counters=dict(outcome.counters))


def download_commontraces_teacher_step(teacher_id: str) -> StepSpec:
    """Return the pinned download step for one registerable CommonTraces teacher."""
    _registerable_teacher(teacher_id)
    return StepSpec(
        name=f"raw/{SOURCE_PREFIX}/{teacher_id}",
        fn=lambda output_path: download_commontraces_teacher(teacher_id, output_path),
        hash_attrs={
            # register_sft.registered_download and sft_registration match SftStage.DOWNLOAD via hf_dataset_id.
            "hf_dataset_id": COMMONTRACES_REPOSITORY,
            "revision": COMMONTRACES_INDEX_SHA256,
            "teacher": teacher_id,
        },
    )


def commontraces_chat_normalize_steps(teacher_id: str) -> tuple[StepSpec, ...]:
    """Return the conversion and chat-normalization steps for one registerable teacher."""
    spec = _registerable_teacher(teacher_id)
    download = download_commontraces_teacher_step(teacher_id)
    processed = StepSpec(
        name=f"processed-chat/{spec.source_name}",
        deps=[download],
        fn=lambda output_path: transform_chat(download.output_path, output_path, teacher_id=teacher_id),
        hash_attrs={"version": TRANSFORM_VERSION, "teacher": teacher_id},
    )
    normalized = StepSpec(
        name=f"normalized-chat/{spec.source_name}",
        deps=[processed],
        fn=lambda output_path: normalize_chat_source(
            source=read_artifact(processed.output_path, ConvertedChatData),
            output_path=output_path,
            output_schema=SOURCE_CHAT_SCHEMA,
        ),
        hash_attrs={"version": CHAT_NORMALIZE_VERSION, "output_schema": str(SOURCE_CHAT_SCHEMA)},
    )
    return processed, normalized
