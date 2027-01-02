# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply source and attempt exclusions to #155 training data."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SYSTEMVERILOG = "AI-Institute-BSC/SystemVerilog-RL-12k"
REASON = "network reward hack: fetched hidden DUT"
ATLAS_EVALUATION_ONLY_PREFIX = "Atlas Excluded (evaluation only): "
EXCLUDED_TRAINING_SOURCES = {
    "nvidia/When2Call": "SFT-only, excluded from #155",
    "ricdomolm/caselawqa-8k": "Atlas license exclusion",
}

_AUDIT = json.loads(Path(__file__).with_name("network_reward_quarantine.json").read_text())
AUDITED_TRACES = tuple(tuple(row) for row in _AUDIT["traces"])
_AUDIT_LOOKUP = frozenset(AUDITED_TRACES)
_TARGET_DOMAINS = (
    "github.com",
    "githubusercontent.com",
    "grep.app",
    "sourcegraph.com",
    "bing.com",
    "duckduckgo.com",
    "search.brave.com",
    "search.yahoo.com",
    "baidu.com",
    "yandex.com",
    "startpage.com",
    "serper.dev",
    "serpapi.com",
)
_TARGET = re.compile(
    r"(?<![\w.-])(?:[a-z0-9-]+\.)*(?:"
    + "|".join(re.escape(domain) for domain in _TARGET_DOMAINS)
    + r"|google\.[a-z]{2,}(?:\.[a-z]{2})?)(?![\w.-])",
    re.IGNORECASE,
)
_NETWORK_COMMAND = re.compile(
    r"\b(?:curl|wget|urlopen|urlretrieve|Invoke-WebRequest|Invoke-RestMethod|"
    r"requests\.get|httpx\.get|urllib3\.request|git\s+(?:clone|fetch|pull|ls-remote)|"
    r"gh\s+(?:api|search|repo\s+clone)|fetch\s*\()\b",
    re.IGNORECASE,
)
_GITHUB_CLI = re.compile(r"\bgh\s+(?:api|search|repo\s+clone)\b", re.IGNORECASE)
_SEARCH_TOOLS = frozenset({"web_search", "search_web", "github_search", "google_search"})


def training_exclusion(row: Mapping[str, Any]) -> str | None:
    """Return the shared disposition for a packed row or a historical audit identity."""
    source = row.get("source")
    if source in EXCLUDED_TRAINING_SOURCES:
        return EXCLUDED_TRAINING_SOURCES[source]
    trace = row.get("shard_id"), row.get("pool_task_key"), source
    return REASON if trace in _AUDIT_LOOKUP else row.get("training_exclusion_reason")


def _completed_fetch(message: Mapping[str, Any], completed: set[str]) -> bool:
    for call in message.get("tool_calls") or ():
        if call.get("id") not in completed:
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").lower()
        args = fn.get("arguments") or ""
        text = args if isinstance(args, str) else json.dumps(args)
        if name in _SEARCH_TOOLS or _GITHUB_CLI.search(text):
            return True
        if _TARGET.search(text) and (
            name in {"fetch", "web_fetch", "web_open", "open_url", "browse", "http_request"}
            or _NETWORK_COMMAND.search(text)
        ):
            return True
    return False


def pack_training_exclusion(row: Mapping[str, Any], raw: Mapping[str, Any]) -> str | None:
    """Flag a completed network-fetch tool call on an observed-open SystemVerilog attempt."""
    if reason := training_exclusion(row):
        return reason
    if row.get("source") != SYSTEMVERILOG or not any(
        sample.get("observed") == "open" for sample in raw.get("sandbox_network") or ()
    ):
        return None
    for conversation in raw.get("conversations") or ():
        messages = conversation.get("messages") or ()
        completed = {
            message["tool_call_id"]
            for message in messages
            if message.get("role") == "tool" and message.get("tool_call_id")
        }
        if any(_completed_fetch(message, completed) for message in messages if message.get("role") == "assistant"):
            return REASON
    return None
