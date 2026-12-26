# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CommonTraces (commontraces.org) teacher catalog and per-teacher SFT chat ingestion.

Every trace on commontraces.org is published under CC0-1.0 by its contributor, but
commontraces.org/terms section 4 makes clear that model-provider terms still govern
reuse. This module maintains the complete teacher-level license catalog for the
pinned index snapshot:

- Permissive teachers (unmodified MIT, Apache-2.0, or OpenMDW-1.1 verified on each
  model's primary Hugging Face repository) are registered as distinct per-teacher
  Datakit SFT chat sources under ``commontraces/<teacher_id>``.
- Non-permissive teachers (proprietary API ToS or custom open-weight licenses with
  commercial/MaaS/distillation/attribution restrictions) and missing/ambiguous/synthetic
  identifiers are tracked explicitly in :data:`EXCLUDED_COMMONTRACES_TEACHERS` and
  refused by the download and conversion stages.
"""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import StrEnum
import gzip
import hashlib
import json
import logging
import re
from types import MappingProxyType
from typing import Any

from fray.types import ResourceConfig
from openai_harmony import Message
import pyarrow as pa
import pyarrow.parquet as pq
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
    load_parquet_batched,
    openai_chat_document,
)
from marin.execution.artifact import read_artifact
from marin.execution.step_spec import StepSpec

logger = logging.getLogger(__name__)

COMMONTRACES_REPOSITORY = "commontraces.org"
COMMONTRACES_INDEX_URL = "https://files.commontraces.org/exports/index.jsonl.gz"
COMMONTRACES_INDEX_SHA256 = "7605007c08d12bff07d36c221be9c9e2ff4e5bb291406ee3b7d6d83ff745c8d5"
COMMONTRACES_SNAPSHOT_RELATIVE = f"raw/commontraces/snapshots/{COMMONTRACES_INDEX_SHA256[:12]}/index.jsonl.gz"
SOURCE_PREFIX = "commontraces"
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


class TeacherLicenseVerdict(StrEnum):
    """License and provenance verdict for a CommonTraces teacher group."""

    PERMISSIVE = "permissive"
    EXCLUDED_NON_PERMISSIVE = "excluded-non-permissive"
    EXCLUDED_LICENSE_MISSING = "excluded-license-missing"


@dataclass(frozen=True)
class CommonTracesTeacherSpec:
    """Catalog entry for one canonical CommonTraces teacher or excluded group."""

    teacher_id: str
    display_name: str
    provider: str
    verdict: TeacherLicenseVerdict
    license_id: str
    hf_repo: str | None
    hf_revision: str | None
    evidence_urls: tuple[str, ...]
    rationale: str
    rough_token_count_b: float = 0.0
    registerable: bool = True

    @property
    def source_name(self) -> str:
        return f"{SOURCE_PREFIX}/{self.teacher_id}"


# Complete catalog covering 100% of the 262 distinct raw model strings (12,354 entries)
# in the pinned snapshot (sha256 7605007c08d1...). Rough token weights use a 4-bytes-per-token
# estimate of uncompressed trace text (minimum 0.0001B for small slices).
_TEACHER_SPECS: tuple[CommonTracesTeacherSpec, ...] = (
    # --- Permissive teachers (unmodified MIT, Apache-2.0, OpenMDW-1.1) ---
    CommonTracesTeacherSpec(
        teacher_id="deepseek-v4.1-flash",
        display_name="DeepSeek-V4.1-Flash",
        provider="DeepSeek",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="deepseek-ai/DeepSeek-V4.1-Flash",
        hf_revision="314113f8a7dadb388215396ba5fbee2c610a04d6",
        evidence_urls=(
            "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/LICENSE",
            "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE",
            "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/LICENSE",
        ),
        rationale=(
            "Unmodified MIT License in primary HF repos (DeepSeek-V4.1-Flash, -1214, -1017); "
            "excludes unversioned deepseek-flash and auto/* router entries."
        ),
        rough_token_count_b=0.077,
    ),
    CommonTracesTeacherSpec(
        teacher_id="deepseek-v4-flash",
        display_name="DeepSeek-V4-Flash",
        provider="DeepSeek",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="deepseek-ai/DeepSeek-V4-Flash",
        hf_revision="60d8d70770c6776ff598c94bb586a859a38244f1",
        evidence_urls=(
            "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/LICENSE",
            "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/LICENSE",
        ),
        rationale="Unmodified MIT License in primary HF repos (DeepSeek-V4-Flash, -0731).",
        rough_token_count_b=0.004,
    ),
    CommonTracesTeacherSpec(
        teacher_id="deepseek-v4-pro",
        display_name="DeepSeek-V4-Pro",
        provider="DeepSeek",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="deepseek-ai/DeepSeek-V4-Pro",
        hf_revision="b5968e9190ef611bbf34a7229255be88a0e937c1",
        evidence_urls=(
            "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/LICENSE",
            "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/main/LICENSE",
        ),
        rationale="Unmodified MIT License in primary HF repos (DeepSeek-V4-Pro, -0813).",
        rough_token_count_b=0.0046,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen4-35b-a3b",
        display_name="Qwen4-35B-A3B",
        provider="Alibaba Qwen",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="Qwen/Qwen4-35B-A3B",
        hf_revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        evidence_urls=("https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE",),
        rationale=(
            "Unmodified Apache-2.0 License in primary HF repo Qwen/Qwen4-35B-A3B "
            "(includes context-length and W8A16 serving presets)."
        ),
        rough_token_count_b=0.052,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.8-27b",
        display_name="Qwen3.8-27B",
        provider="Alibaba Qwen",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="Qwen/Qwen3.8-27B",
        hf_revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        evidence_urls=("https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE",),
        rationale=(
            "Unmodified Apache-2.0 License in primary HF repo Qwen/Qwen3.8-27B "
            "(includes NVFP4 and context-length presets; excludes ambiguous aliases)."
        ),
        rough_token_count_b=0.0038,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.6-27b",
        display_name="Qwen3.6-27B",
        provider="Alibaba Qwen",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="Qwen/Qwen3.6-27B",
        hf_revision="1cda14dd71a3f47115850eb790f416f165da1cb5",
        evidence_urls=("https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/LICENSE",),
        rationale="Unmodified Apache-2.0 License in primary HF repo Qwen/Qwen3.6-27B (AWQ quant).",
        rough_token_count_b=0.0002,
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.5-9b",
        display_name="Qwen3.5-9B",
        provider="Alibaba Qwen",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="Qwen/Qwen3.5-9B",
        hf_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        evidence_urls=("https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE",),
        rationale="Unmodified Apache-2.0 License in primary HF repo Qwen/Qwen3.5-9B.",
        rough_token_count_b=0.0001,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-5.2",
        display_name="GLM-5.2",
        provider="Z.AI (Zhipu AI)",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="zai-org/GLM-5.2",
        hf_revision="cf457fa734ab149ffef225f80893eb38c6ff5cdc",
        evidence_urls=("https://huggingface.co/zai-org/GLM-5.2/blob/main/LICENSE",),
        rationale="Unmodified MIT License in primary HF repo zai-org/GLM-5.2; excludes auto/glm-5.2.",
        rough_token_count_b=0.0051,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-5.3-flash",
        display_name="GLM-5.3-Flash",
        provider="Z.AI (Zhipu AI)",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="zai-org/GLM-5.3-Flash",
        hf_revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        evidence_urls=("https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE",),
        rationale="Unmodified MIT License in primary HF repo zai-org/GLM-5.3-Flash.",
        rough_token_count_b=0.0075,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-4.7",
        display_name="GLM-4.7",
        provider="Z.AI (Zhipu AI)",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="zai-org/GLM-4.7",
        hf_revision="602d01efcdd332c5238ca4bcede555defbe83eb7",
        evidence_urls=("https://huggingface.co/zai-org/GLM-4.7/blob/main/README.md",),
        rationale="Unmodified MIT License declared in primary HF model card zai-org/GLM-4.7.",
        rough_token_count_b=0.0009,
    ),
    CommonTracesTeacherSpec(
        teacher_id="glm-4.7-flash",
        display_name="GLM-4.7-Flash",
        provider="Z.AI (Zhipu AI)",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="zai-org/GLM-4.7-Flash",
        hf_revision="7dd20894a642a0aa287e9827cb1a1f7f91386b67",
        evidence_urls=("https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/README.md",),
        rationale="Unmodified MIT License declared in primary HF model card zai-org/GLM-4.7-Flash.",
        rough_token_count_b=0.0001,
    ),
    CommonTracesTeacherSpec(
        teacher_id="inkling-2-small",
        display_name="Inkling-2-Small",
        provider="Thinking Machines Lab",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="thinkingmachines/Inkling-2-Small",
        hf_revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        evidence_urls=("https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/README.md",),
        rationale="Unmodified Apache-2.0 License declared in primary HF model card thinkingmachines/Inkling-2-Small.",
        rough_token_count_b=0.0005,
    ),
    CommonTracesTeacherSpec(
        teacher_id="inkling-2-mini",
        display_name="Inkling-2-Mini",
        provider="Thinking Machines Lab",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="thinkingmachines/Inkling-2-Mini",
        hf_revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        evidence_urls=("https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/README.md",),
        rationale="Unmodified Apache-2.0 License declared in primary HF model card thinkingmachines/Inkling-2-Mini.",
        rough_token_count_b=0.0001,
    ),
    CommonTracesTeacherSpec(
        teacher_id="inkling",
        display_name="Inkling",
        provider="Thinking Machines Lab",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="thinkingmachines/Inkling",
        hf_revision="828496eeae4c243ff1a22f7f28ff83694f2f7bc9",
        evidence_urls=("https://huggingface.co/thinkingmachines/Inkling/blob/main/README.md",),
        rationale=(
            "Unmodified Apache-2.0 License declared in primary HF model card thinkingmachines/Inkling; "
            "not registered in SFT sources for this snapshot because its single trace mixes z-ai/glm-5.2 turns "
            "(0 pure single-teacher conversations)."
        ),
        rough_token_count_b=0.0,
        registerable=False,
    ),
    CommonTracesTeacherSpec(
        teacher_id="muse-glimmer-1.5-30b",
        display_name="Muse-Glimmer-1.5-30B",
        provider="Meta",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="meta-models/Muse-Glimmer-1.5-30B",
        hf_revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        evidence_urls=("https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE",),
        rationale="Unmodified Apache-2.0 License in primary HF repo meta-models/Muse-Glimmer-1.5-30B.",
        rough_token_count_b=0.0004,
    ),
    CommonTracesTeacherSpec(
        teacher_id="nex-n2.6",
        display_name="Nex-N2.6",
        provider="Nex-AGI",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="nex-agi/Nex-N2.6",
        hf_revision="987472298e7867721576ac49a253a6f5b526013e",
        evidence_urls=("https://huggingface.co/nex-agi/Nex-N2.6/blob/main/README.md",),
        rationale="Unmodified Apache-2.0 License declared in primary HF model card nex-agi/Nex-N2.6.",
        rough_token_count_b=0.0001,
    ),
    CommonTracesTeacherSpec(
        teacher_id="dots3-note-prev",
        display_name="dots3-note-prev",
        provider="Dots Studio",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="dots-studio/dots3-note-prev",
        hf_revision="1e1e7b0cd37a3a48a6c8d7fa55d5f9d14377006b",
        evidence_urls=("https://huggingface.co/dots-studio/dots3-note-prev/blob/main/LICENSE",),
        rationale=(
            "Unmodified Apache-2.0 License in primary HF repo dots-studio/dots3-note-prev; "
            "not registered in SFT sources for this snapshot because all 3 indexed traces mix other models "
            "(glm-5.2, deepseek-v4-flash, qwen3.8-27b-anth; 0 pure single-teacher conversations)."
        ),
        rough_token_count_b=0.0,
        registerable=False,
    ),
    CommonTracesTeacherSpec(
        teacher_id="xing4.1-preview",
        display_name="Xing4.1-Preview",
        provider="China Telecom AI (XingChen-AGI)",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="Apache-2.0",
        hf_repo="XingChen-AGI/Xing4.1-Preview",
        hf_revision="0b056837dd19d4348e8d71395b340e7af0236382",
        evidence_urls=("https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/main/LICENSE",),
        rationale="Unmodified Apache-2.0 License in primary HF repo XingChen-AGI/Xing4.1-Preview.",
        rough_token_count_b=0.0003,
    ),
    CommonTracesTeacherSpec(
        teacher_id="nemotron-3.5-super-vl",
        display_name="NVIDIA-Nemotron-3.5-Super-VL",
        provider="NVIDIA",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="OpenMDW-1.1",
        hf_repo="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        hf_revision="fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe",
        evidence_urls=(
            "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/main/README.md",
            "https://openmdw.ai/license/1-1/",
        ),
        rationale="OpenMDW-1.1 License declared in primary HF model card.",
        rough_token_count_b=0.0001,
    ),
    CommonTracesTeacherSpec(
        teacher_id="nemotron-3.5-lightning",
        display_name="NVIDIA-Nemotron-3.5-Lightning",
        provider="NVIDIA",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="OpenMDW-1.1",
        hf_repo="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        hf_revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        evidence_urls=(
            "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/main/README.md",
            "https://openmdw.ai/license/1-1/",
        ),
        rationale="OpenMDW-1.1 License declared in primary HF model card.",
        rough_token_count_b=0.0001,
    ),
    CommonTracesTeacherSpec(
        teacher_id="mimo-v2.6-pro",
        display_name="MiMo-V2.6-Pro",
        provider="Xiaomi MiMo",
        verdict=TeacherLicenseVerdict.PERMISSIVE,
        license_id="MIT",
        hf_repo="XiaomiMiMo/MiMo-V2.6-Pro-RL",
        hf_revision="c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8",
        evidence_urls=("https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/README.md",),
        rationale="Unmodified MIT License declared in primary HF model card XiaomiMiMo/MiMo-V2.6-Pro-RL.",
        rough_token_count_b=0.0001,
    ),
    # --- Excluded: proprietary / closed API ToS ---
    CommonTracesTeacherSpec(
        teacher_id="anthropic-claude",
        display_name="Anthropic Claude (Opus/Sonnet/Haiku/Fable/Mythos)",
        provider="Anthropic",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-anthropic-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://www.anthropic.com/legal/consumer-terms",),
        rationale="Proprietary Anthropic Claude models; Anthropic ToS prohibits training competing models on outputs.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="openai-gpt-codex",
        display_name="OpenAI GPT / Codex (GPT-5.x / GPT-6.x / codex-auto-review)",
        provider="OpenAI",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-openai-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://openai.com/policies/terms-of-use/",),
        rationale="Proprietary OpenAI GPT/Codex models; OpenAI Terms of Use prohibit developing competing models.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="google-gemini",
        display_name="Google Gemini (Gemini 3 / 3.5-3.8 / 4 / Helium)",
        provider="Google",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-google-gemini-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://ai.google.dev/gemini-api/terms",),
        rationale="Proprietary Google Gemini models; Gemini API Terms prohibit training competing models on outputs.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="cursor-composer",
        display_name="Cursor Composer (composer-1.5 / 2 / 2-fast)",
        provider="Anysphere (Cursor)",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-cursor-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://www.cursor.com/terms-of-service",),
        rationale="Proprietary Cursor Composer models governed by commercial Cursor ToS.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="cognition-devin-swe",
        display_name="Cognition Devin SWE-2",
        provider="Cognition AI",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-cognition-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://cognition.ai/terms",),
        rationale="Proprietary Cognition Devin SWE-2 model with no permissive open-weight grant.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="xai-grok",
        display_name="xAI Grok (grok-bot)",
        provider="xAI",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-xai-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://x.ai/legal/terms-of-service",),
        rationale="Proprietary xAI Grok endpoint governed by xAI commercial ToS.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="alibaba-qwen-max",
        display_name="Alibaba Qwen Max (qwen3.8-max-preview / qwen4-max)",
        provider="Alibaba Cloud",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-alibaba-qwen-api",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://www.alibabacloud.com/help/en/model-studio/",),
        rationale="Closed proprietary Qwen Max API models with no open-weight permissive license.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="sensetime-sensenova",
        display_name="SenseTime SenseNova 6.8 Flash Lite",
        provider="SenseTime",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-sensetime-tos",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://platform.sensenova.cn/",),
        rationale="Closed proprietary SenseNova API model governed by SenseTime commercial ToS.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="meta-muse-proprietary",
        display_name="Meta Muse Spark / Muse Ember",
        provider="Meta",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-meta-muse",
        hf_repo="meta-models/Muse-Spark-Open-816B-A42B",
        hf_revision="a604fa753b672b5dca3304d8648cf756120e29db",
        evidence_urls=("https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B",),
        rationale="Proprietary Meta Model API (Muse Spark/Ember) and gated custom-licensed Muse-Spark-Open (license:other).",
    ),
    CommonTracesTeacherSpec(
        teacher_id="subquadratic-savant",
        display_name="Subquadratic SubQ Savant 1.4",
        provider="Subquadratic",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="proprietary-subquadratic-api",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=("https://commontraces.org/download-data",),
        rationale="Hosted proprietary API model with no permissive open-weight release.",
    ),
    # --- Excluded: custom / restricted open-weight licenses ---
    CommonTracesTeacherSpec(
        teacher_id="moonshot-kimi",
        display_name="Moonshot AI Kimi (K2-Thinking / K2.5-K2.7 / K3 / K3.1-Pro / K3.2-Flash)",
        provider="Moonshot AI",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="custom-kimi-license",
        hf_repo="moonshotai/Kimi-K3.1-Pro",
        hf_revision="c51ef0766d2cef8b78c972f97710245f9866c939",
        evidence_urls=(
            "https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE",
            "https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE",
            "https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/LICENSE",
        ),
        rationale=(
            "Custom non-permissive licenses (license:other): Kimi K3/K3.1-Pro Section 2 requires a separate "
            "commercial agreement for MaaS >$20M/yr + Section 3 UI attribution; K2/K2.5 Modified MIT carries "
            "100M MAU/$20M mo UI attribution condition; K3.2-Flash has no permissive grant."
        ),
    ),
    CommonTracesTeacherSpec(
        teacher_id="stepfun-step-5",
        display_name="StepFun Step-5 / Step-5-Preview",
        provider="StepFun AI",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="stepfun-model-license-1.0",
        hf_repo="stepfun-ai/Step-5-Preview",
        hf_revision="364b3b03fed2477aa0953fe855a2c4c8c48ee3cc",
        evidence_urls=("https://huggingface.co/stepfun-ai/Step-5-Preview/blob/main/LICENSE.txt",),
        rationale=(
            "StepFun Model License 1.0 (license:other): Section 1 deems models trained materially on outputs "
            "to be Derivative Works; Section 2(c) requires separate commercial license for hardware/MaaS >$20M/yr."
        ),
    ),
    CommonTracesTeacherSpec(
        teacher_id="zai-glm-5.3-5.4",
        display_name="Z.AI GLM-5.3 / GLM-5.4",
        provider="Z.AI (Zhipu AI)",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="custom-glm-5.3-5.4-license",
        hf_repo="zai-org/GLM-5.4",
        hf_revision="e123c583d8cea643b7fec941d9b4b925a4ca4c2b",
        evidence_urls=(
            "https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE",
            "https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE",
        ),
        rationale="Custom GLM-5.3/5.4 Licenses (license:other): Section 2 requires Z.AI security review for large MaaS.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="minimax-m2.7-m3-m4",
        display_name="MiniMax (M2.7 / M3 / M3.1-Flash / M4)",
        provider="MiniMax",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="minimax-community-noncommercial",
        hf_repo="MiniMaxAI/MiniMax-M3",
        hf_revision="8f11016727d9e05be3ca12d45ce8ad88ccb2bafe",
        evidence_urls=(
            "https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE",
            "https://huggingface.co/MiniMaxAI/MiniMax-M2.7/blob/main/LICENSE",
        ),
        rationale=(
            "MiniMax Community / Non-Commercial License (license:other): restricts commercial use "
            "(prior written authorization required) and imposes prohibited-use appendix."
        ),
    ),
    CommonTracesTeacherSpec(
        teacher_id="qwen3.8-flash-next",
        display_name="Qwen3.8-Flash-Next",
        provider="Alibaba Qwen",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="qwen-community-license-1.0",
        hf_repo="Qwen/Qwen3.8-Flash-Next",
        hf_revision="812d96e10a0dd82b69d749e68693698cf6c36daa",
        evidence_urls=("https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE",),
        rationale=(
            "Qwen Community License 1.0 (license:other): Section 2 requires a separate license for commercial "
            "MaaS or AI Work Assistant products."
        ),
    ),
    CommonTracesTeacherSpec(
        teacher_id="tencent-hunyuan-hy",
        display_name="Tencent Hy3 / Hy4-Flash",
        provider="Tencent",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="tencent-hy-license-1.0",
        hf_repo="tencent/Hy4-flash",
        hf_revision="2c4299ecfbd53930f020d0ce4068d6682bf6e41d",
        evidence_urls=("https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE",),
        rationale="Tencent Hy License 1.0 (license:other): modified Apache-2.0 with commercial MaaS terms in Section 10.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="mistral-5",
        display_name="Mistral 5 (Mistral5-Nano / mistral-5-flash)",
        provider="Mistral AI",
        verdict=TeacherLicenseVerdict.EXCLUDED_NON_PERMISSIVE,
        license_id="custom-mistral-5-other",
        hf_repo="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        hf_revision="001e8a39c5a0559a4da5683056bcc5547f0a2a18",
        evidence_urls=("https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview",),
        rationale="Custom Mistral 5 / NemoChonk preview license (license:other, no Apache-2.0 grant).",
    ),
    # --- Excluded: missing / synthetic / ambiguous / unidentified (doubt-means-ban) ---
    CommonTracesTeacherSpec(
        teacher_id="excluded-synthetic-placeholder",
        display_name="Missing / Synthetic / Mixed / Generic Placeholder",
        provider="Unknown",
        verdict=TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        license_id="missing",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=(COMMONTRACES_INDEX_URL,),
        rationale="Model is null, <synthetic>, mixed, default, auto, or 'the requested model'; banned under doubt-means-ban.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-ambiguous-deepseek-alias",
        display_name="Ambiguous DeepSeek / Cross-Provider Proxy Aliases",
        provider="Unknown / Proxy",
        verdict=TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        license_id="unknown",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=(COMMONTRACES_INDEX_URL,),
        rationale="Unversioned (deepseek-flash, deepseek_pro), minimax-code/DeepSeek-Flash, or auto/deepseek-* aliases.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-ambiguous-glm-alias",
        display_name="Ambiguous GLM Aliases (glm-flash, auto/glm-5.2, GLM-5.3-DevEco)",
        provider="Unknown / Z.AI",
        verdict=TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        license_id="unknown",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=(COMMONTRACES_INDEX_URL,),
        rationale="Unversioned glm-flash, auto-routed auto/glm-5.2, or unverified GLM-5.3-DevEco variant.",
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-ambiguous-qwen-or-finetune",
        display_name="Ambiguous Qwen Aliases & Unverified Third-Party Finetunes",
        provider="Unknown / Third-Party",
        verdict=TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        license_id="unknown",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=(COMMONTRACES_INDEX_URL,),
        rationale="Unversioned/ambiguous Qwen names or unverified third-party finetunes (heretic, Unbound v3).",
    ),
    CommonTracesTeacherSpec(
        teacher_id="excluded-unidentified-stealth-router",
        display_name="Unidentified Stealth / Router / Preset Endpoints",
        provider="Unknown / Router",
        verdict=TeacherLicenseVerdict.EXCLUDED_LICENSE_MISSING,
        license_id="missing",
        hf_repo=None,
        hf_revision=None,
        evidence_urls=(COMMONTRACES_INDEX_URL,),
        rationale="Stealth codenames, meta-routers, or preset aliases with no verified permissive model identity.",
    ),
)

COMMONTRACES_TEACHER_CATALOG: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {spec.teacher_id: spec for spec in _TEACHER_SPECS}
)
PERMISSIVE_COMMONTRACES_TEACHERS: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {
        spec.teacher_id: spec
        for spec in _TEACHER_SPECS
        if spec.verdict is TeacherLicenseVerdict.PERMISSIVE
    }
)
REGISTERABLE_COMMONTRACES_TEACHERS: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {
        spec.teacher_id: spec
        for spec in _TEACHER_SPECS
        if spec.verdict is TeacherLicenseVerdict.PERMISSIVE and spec.registerable
    }
)
EMPTY_AFTER_PURITY_COMMONTRACES_TEACHERS: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {
        spec.teacher_id: spec
        for spec in _TEACHER_SPECS
        if spec.verdict is TeacherLicenseVerdict.PERMISSIVE and not spec.registerable
    }
)
EXCLUDED_COMMONTRACES_TEACHERS: Mapping[str, CommonTracesTeacherSpec] = MappingProxyType(
    {
        spec.teacher_id: spec
        for spec in _TEACHER_SPECS
        if spec.verdict is not TeacherLicenseVerdict.PERMISSIVE
    }
)

# Exact allowlist mapping verified raw model strings to permissive teacher_ids.
_PERMISSIVE_RAW_MODEL_MAP: Mapping[str, str] = MappingProxyType(
    {
        # DeepSeek-V4.1-Flash (MIT)
        "deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "deepseek/deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-free": "deepseek-v4.1-flash",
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
        # DeepSeek-V4-Flash (MIT)
        "deepseek-v4-flash": "deepseek-v4-flash",
        "deepseek-ai/deepseek-v4-flash": "deepseek-v4-flash",
        "deepseek-v4-flash-free": "deepseek-v4-flash",
        "deepseek-ai/deepseek-v4-flash-0731": "deepseek-v4-flash",
        # DeepSeek-V4-Pro (MIT)
        "deepseek-ai/deepseek-v4-pro-0813": "deepseek-v4-pro",
        "deepseek-v4-pro": "deepseek-v4-pro",
        # Qwen4-35B-A3B (Apache-2.0)
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-64k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-128k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-160k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-256k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-100k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-200k": "qwen4-35b-a3b",
        "magpie-ct102/newapi-doescompute/qwen4-35b-a3b-w8a16": "qwen4-35b-a3b",
        "Qwen4-35B-A3B": "qwen4-35b-a3b",
        "qwen/qwen4-35b-a3b": "qwen4-35b-a3b",
        # Qwen3.8-27B (Apache-2.0)
        "qwen3.8-27b": "qwen3.8-27b",
        "swift-qwen3.8-27b-nvfp4": "qwen3.8-27b",
        "qwen3.8-27b-128k": "qwen3.8-27b",
        "qwen3.8-27b-64k": "qwen3.8-27b",
        "qwen3.8-27b-400k": "qwen3.8-27b",
        # Qwen3.6-27B (Apache-2.0)
        "qwen3.6-27b-awq": "qwen3.6-27b",
        # Qwen3.5-9B (Apache-2.0)
        "qwen3.5:9b": "qwen3.5-9b",
        # GLM-5.2 (MIT)
        "z-ai/glm-5.2": "glm-5.2",
        "glm-5.2": "glm-5.2",
        # GLM-5.3-Flash (MIT)
        "glm-5.3-flash": "glm-5.3-flash",
        "z-ai/glm-5.3-flash": "glm-5.3-flash",
        "glm-5.3-flash-free": "glm-5.3-flash",
        # GLM-4.7 / GLM-4.7-Flash (MIT)
        "glm-4.7-free": "glm-4.7",
        "glm-4.7": "glm-4.7",
        "glm-4.7-flash": "glm-4.7-flash",
        # Thinking Machines Inkling family (Apache-2.0)
        "inkling-2-small-free": "inkling-2-small",
        "Inkling 2 Mini": "inkling-2-mini",
        "inkling2-mini": "inkling-2-mini",
        "thinkingmachines/inkling": "inkling",
        # Meta Muse-Glimmer-1.5-30B (Apache-2.0)
        "meta/muse-glimmer-1.5-30b": "muse-glimmer-1.5-30b",
        # Nex-AGI Nex-N2.6 (Apache-2.0)
        "nex-agi/nex-n2.6": "nex-n2.6",
        # Dots Studio dots3-note-prev (Apache-2.0)
        "dots-studio/dots-3-note-preview:free": "dots3-note-prev",
        # China Telecom Xing4.1-Preview (Apache-2.0)
        "xing4.1-preview": "xing4.1-preview",
        # NVIDIA Nemotron 3.5 (OpenMDW-1.1)
        "nemotron-3.5-super-vl-free": "nemotron-3.5-super-vl",
        "nemotron-3.5-lightning-free": "nemotron-3.5-lightning",
        # Xiaomi MiMo-V2.6-Pro (MIT)
        "xiaomi/mimo-v2.6-pro": "mimo-v2.6-pro",
    }
)


def classify_commontraces_model(raw_model: str | None) -> CommonTracesTeacherSpec:
    """Classify any raw CommonTraces ``model`` string into its cataloged teacher or excluded group.

    Permissive classification uses an exact allowlist; everything else maps to a typed
    excluded group (failing closed to ``excluded-unidentified-stealth-router`` on unknown strings).
    """
    if raw_model in _PERMISSIVE_RAW_MODEL_MAP:
        return COMMONTRACES_TEACHER_CATALOG[_PERMISSIVE_RAW_MODEL_MAP[raw_model]]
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
        raise ValueError(
            f"CommonTraces index SHA-256 mismatch: expected {COMMONTRACES_INDEX_SHA256}, got {actual_sha}"
        )
    return raw


def _fetch_trace_jsonl(url: str) -> str:
    session = build_retrying_session()
    response = session.get(url, headers={"User-Agent": _USER_AGENT}, timeout=_DOWNLOAD_TIMEOUT)
    response.raise_for_status()
    payload = response.content
    if payload[:2] == b"\x1f\x8b":
        payload = gzip.decompress(payload)
    return payload.decode("utf-8")


def download_commontraces_teacher(teacher_id: str, output_path: str) -> dict[str, Any]:
    """Download all pinned CommonTraces traces for one verified permissive teacher into Parquet."""
    if teacher_id not in PERMISSIVE_COMMONTRACES_TEACHERS:
        raise ValueError(f"Refusing to download non-permissive or unknown CommonTraces teacher: {teacher_id!r}")
    index_bytes = _load_pinned_index_bytes()
    selected: list[dict[str, Any]] = []
    for line in gzip.decompress(index_bytes).decode("utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") != "trace":
            continue
        spec = classify_commontraces_model(entry.get("model"))
        if spec.verdict is TeacherLicenseVerdict.PERMISSIVE and spec.teacher_id == teacher_id:
            selected.append(entry)
    if not selected:
        raise ValueError(f"Pinned CommonTraces snapshot has no traces for teacher {teacher_id!r}")

    records: list[dict[str, Any]] = []
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=min(_DOWNLOAD_MAX_WORKERS, len(selected))) as pool:
        futures = {pool.submit(_fetch_trace_jsonl, entry["file"]): entry for entry in selected}
        for future in as_completed(futures):
            entry = futures[future]
            try:
                trace_jsonl = future.result()
            except Exception as error:
                logger.warning("Failed to download CommonTraces %s (%s): %s", entry["id"], entry["file"], error)
                failed.append(entry["id"])
                continue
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
    if not records:
        raise ValueError(f"All {len(selected)} trace downloads failed for CommonTraces teacher {teacher_id!r}")
    records.sort(key=lambda item: item["id"])
    destination = StoragePath(prefix_join(output_path, "traces.parquet"))
    destination.parent.mkdirs()
    table = pa.Table.from_pylist(records, schema=RAW_TRACE_SCHEMA)
    with destination.open("wb") as stream:
        pq.write_table(table, stream)
    return {
        "teacher_id": teacher_id,
        "selected_traces": len(selected),
        "downloaded_traces": len(records),
        "failed_traces": len(failed),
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


def _build_openai_messages(
    trace_lines: list[str], *, teacher_id: str, counter_prefix: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    events = [json.loads(line) for line in trace_lines if line.strip()]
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
                else:
                    # Mid-session harness reminders are folded into user context only when no tool calls are pending.
                    if pending_call_ids:
                        counters.pipeline.update_counter(f"{counter_prefix}/mid_session_system_filtered", 1)
                        return None
                    if messages and messages[-1]["role"] == "user":
                        messages[-1]["content"] = f"{messages[-1]['content']}\n\n{text.strip()}"
                    else:
                        messages.append({"role": "user", "content": text.strip()})
            continue

        if role == "user":
            if not text or not text.strip():
                continue
            if pending_call_ids:
                # Truncate cleanly at the last valid assistant turn before an interrupted tool call.
                break
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] = f"{messages[-1]['content']}\n\n{text.strip()}"
            elif messages and messages[-1]["role"] == "assistant" and not (messages[-1].get("content") or "").strip():
                # Assistant turn had only reasoning and no final answer before the next user message; truncate here.
                break
            else:
                messages.append({"role": "user", "content": text.strip()})
            seen_user = True
            continue

        if role == "assistant":
            if not seen_user:
                counters.pipeline.update_counter(f"{counter_prefix}/missing_leading_user_filtered", 1)
                return None
            msg_model = msg.get("model")
            if isinstance(msg_model, str) and msg_model.strip():
                spec = classify_commontraces_model(msg_model)
                if spec.verdict is not TeacherLicenseVerdict.PERMISSIVE or spec.teacher_id != teacher_id:
                    counters.pipeline.update_counter(f"{counter_prefix}/mixed_or_disallowed_teacher_filtered", 1)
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
            # Merge consecutive assistant chunks (e.g. separate reasoning/text/tool events in one turn).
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
                    pending_call_ids = [call["id"] for call in calls]
                    answered_call_ids.clear()
                continue
            assistant_turn: dict[str, Any] = {"role": "assistant", "content": content_str}
            if reasoning.strip():
                assistant_turn["reasoning_content"] = reasoning.strip()
            if calls:
                assistant_turn["tool_calls"] = calls
                pending_call_ids = [call["id"] for call in calls]
                answered_call_ids.clear()
            messages.append(assistant_turn)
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

    # Drop any trailing incomplete user turns or partial tool batches so the conversation ends cleanly.
    while messages and messages[-1]["role"] == "user":
        messages.pop()
    while messages and messages[-1]["role"] == "tool":
        # Partial parallel tool batch at EOF; drop trailing tool observations so we end on the tool calls.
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
    try:
        document = openai_chat_document(
            messages,
            f"{COMMONTRACES_REPOSITORY}/{teacher_id}",
            source_id=str(row["id"]),
            teacher=teacher_id,
            harness=row.get("harness"),
            **(dict(chat_template_kwargs=kwargs) if kwargs else {}),
        )
        harmony_messages = [Message.from_dict(item) for item in document["messages"]]
        validate_chat_messages(harmony_messages)
        validate_tool_definitions(tools, harmony_messages)
    except (UnicodeError, ValueError) as error:
        counters.pipeline.update_counter(f"{counter_prefix}/quarantined", 1)
        counters.pipeline.update_counter(f"{counter_prefix}/quarantined/{type(error).__name__}", 1)
        return []
    if has_stalled_tool_call(harmony_messages):
        counters.pipeline.update_counter(f"{counter_prefix}/repeated_tool_calls_filtered", 1)
        return []
    return [document]


def transform_chat(input_path: str, output_path: str, *, teacher_id: str) -> ConvertedChatData:
    """Convert downloaded CommonTraces Parquet for one teacher into Harmony chat Parquet."""
    rows = (
        Dataset.from_list([prefix_join(input_path, "traces.parquet")])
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
    """Return the pinned download step for one verified permissive CommonTraces teacher."""
    if teacher_id not in PERMISSIVE_COMMONTRACES_TEACHERS:
        raise ValueError(f"Cannot build download step for excluded or unknown teacher: {teacher_id!r}")
    return StepSpec(
        name=f"raw/{SOURCE_PREFIX}/{teacher_id}",
        fn=lambda output_path: download_commontraces_teacher(teacher_id, output_path),
        hash_attrs={
            "hf_dataset_id": COMMONTRACES_REPOSITORY,
            "revision": COMMONTRACES_INDEX_SHA256,
            "teacher": teacher_id,
        },
    )


def commontraces_chat_normalize_steps(teacher_id: str) -> tuple[StepSpec, ...]:
    """Return the download, chat conversion, and chat normalization steps for one permissive teacher."""
    spec = REGISTERABLE_COMMONTRACES_TEACHERS[teacher_id]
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
