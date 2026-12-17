# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the trace-repair pipeline: inputs, the DeepSeek client, and Mochi text handling."""

import base64
import gzip
import json
import logging
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from iris.client.client import iris_ctx
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

US_EAST = "s3://marin-us-east-02a/marin/users/benfeuer/bigmochi-trace-repair"
OUTPUT = "s3://marin-rno2a/marin/experiments/bigmochi-trace-repair"
POOL = f"{US_EAST}/pool.parquet"
TASKS = f"{OUTPUT}/tasks.jsonl.gz"
SPECS = f"{OUTPUT}/specs.jsonl.gz"
RELEASE_SPECS = f"{OUTPUT}/specs-release.jsonl.gz"
EXTRACT = f"{US_EAST}/extract"
COMPACT = f"{OUTPUT}/compact"
ENDPOINT_RECORD = f"{OUTPUT}/serving/endpoint.json"
TOKENIZER = f"{OUTPUT}/tokenizer/tokenizer.json"
TOKENIZER_CONFIG = f"{OUTPUT}/tokenizer/tokenizer_config.json"
MOCHI_TOKENIZER_REPO = "marin-community/marin-tokenizer-tools"
MOCHI_TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
START_THINK = "<|start_think|>"
END_THINK = "<|end_think|>"
REQUEST_TIMEOUT_SECONDS = 3600
MAX_ATTEMPTS = 6
TEXT_CANDIDATE_DEADLINE: ContextVar[float | None] = ContextVar("text_candidate_deadline", default=None)
TEXT_FAST_REQUEST_SECONDS = 90
TEXT_COMPLETION_REQUEST_SECONDS = 900


@contextmanager
def text_candidate_budget(seconds: float) -> Iterator[None]:
    """Bound every model call made on behalf of one text candidate."""
    token = TEXT_CANDIDATE_DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        TEXT_CANDIDATE_DEADLINE.reset(token)


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str | None = None


def read_endpoints() -> list[Endpoint]:
    """Every served endpoint record, preferring each one's in-cluster address."""
    names = sorted(str(path) for path in StoragePath(f"{OUTPUT}/serving/*.json").glob())
    if not names:
        raise FileNotFoundError("no serving endpoint records")
    endpoints = []
    for name in names:
        try:
            endpoints.append(read_endpoint_record(name))
        except Exception as error:
            logger.warning("skipping endpoint record %s: %s", name, error)
    if not endpoints:
        raise RuntimeError("no served endpoint is reachable")
    return endpoints


def read_endpoint() -> Endpoint:
    """Resolve the served endpoint, preferring the in-cluster address of a running job.

    The capability URL in the record passes the public proxy, which a worker pod's egress cannot
    authenticate against; the controller registry answers in-cluster callers directly.
    """
    return read_endpoint_record(ENDPOINT_RECORD)


def read_endpoint_record(url: str) -> Endpoint:
    record = json.loads(StoragePath(url).read_text())
    base_url = record["base_url"]
    name = record.get("endpoint_name")
    if name:
        client = iris_ctx().client
        if client is not None:
            base_url = client.resolve_endpoint(name).rstrip("/") + "/v1"
    return Endpoint(base_url=base_url, model=record["model"], api_key=record.get("api_key"))


def chat_body(
    messages: Sequence[dict[str, Any]],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    stop: Sequence[str] = (),
    continue_final_message: bool = False,
    tools: Sequence[dict[str, Any]] = (),
    enable_thinking: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if stop:
        body["stop"] = list(stop)
    if tools:
        body["tools"] = list(tools)
    if continue_final_message:
        body["continue_final_message"] = True
        body["add_generation_prompt"] = False
    return body


def post_chat(endpoint: Endpoint, body: dict[str, Any]) -> dict[str, Any]:
    """POST one chat completion, retrying transient failures with backoff."""
    return post_json(endpoint, f"{endpoint.base_url.rstrip('/')}/chat/completions", body)


def post_json(endpoint: Endpoint, url: str, body: dict[str, Any], *, deadline: float | None = None) -> dict[str, Any]:
    """Send a serving API request with transient-failure retries."""
    payload = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"
    text_deadline = TEXT_CANDIDATE_DEADLINE.get()
    if text_deadline is not None:
        raw_completion = url.endswith("/completions") and not url.endswith("/chat/completions")
        request_budget = TEXT_COMPLETION_REQUEST_SECONDS if raw_completion else TEXT_FAST_REQUEST_SECONDS
        deadline = min(text_deadline, time.monotonic() + request_budget, deadline or float("inf"))
    last: Exception | None = None
    attempts = 2 if text_deadline is not None else MAX_ATTEMPTS
    for attempt in range(attempts):
        remaining = REQUEST_TIMEOUT_SECONDS if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("continuation time budget exhausted") from last
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=min(REQUEST_TIMEOUT_SECONDS, remaining)) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:2000]
            last = RuntimeError(f"HTTP {error.code}: {detail}")
            if error.code < 500 and error.code != 429:
                raise last from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last = error
        delay = min(60.0, 2.0**attempt)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("continuation time budget exhausted") from last
            delay = min(delay, remaining)
        time.sleep(delay)
    raise RuntimeError(f"serving request failed after {attempts} attempts: {last}")


def chat_text(
    endpoint: Endpoint,
    messages: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
    max_tokens: int = 8192,
    stop: Sequence[str] = (),
    continue_final_message: bool = False,
    tools: Sequence[dict[str, Any]] = (),
    enable_thinking: bool = False,
) -> dict[str, Any]:
    body = chat_body(
        messages,
        model=endpoint.model,
        temperature=temperature,
        max_tokens=max_tokens,
        stop=stop,
        continue_final_message=continue_final_message,
        tools=tools,
        enable_thinking=enable_thinking,
    )
    response = post_chat(endpoint, body)
    choice = response["choices"][0]
    message = choice["message"]
    return {
        "finish_reason": choice.get("finish_reason"),
        "content": message.get("content") or "",
        "reasoning_content": message.get("reasoning_content") or "",
        "tool_calls": message.get("tool_calls") or [],
        "usage": response.get("usage") or {},
    }


@lru_cache(maxsize=1)
def mochi_tokenizer() -> Tokenizer:
    return Tokenizer.from_str(StoragePath(TOKENIZER).read_text())


@lru_cache(maxsize=1)
def mochi_hf_tokenizer() -> PreTrainedTokenizerFast:
    """A transformers tokenizer over the Mochi files, carrying the recording chat template."""
    directory = Path(tempfile.mkdtemp(prefix="mochi-tokenizer-"))
    (directory / "tokenizer.json").write_text(StoragePath(TOKENIZER).read_text())
    config = json.loads(StoragePath(TOKENIZER_CONFIG).read_text())
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json"),
        bos_token=config.get("bos_token"),
        eos_token=config.get("eos_token"),
    )
    template = config.get("chat_template")
    if not template:
        template = MARIN_CHAT_TEMPLATE
    tokenizer.chat_template = template
    return tokenizer


def tokenize(text: str) -> list[int]:
    return mochi_tokenizer().encode(text, add_special_tokens=False).ids


def decode(tokens: Sequence[int], *, skip_special_tokens: bool = True) -> str:
    return mochi_tokenizer().decode(list(tokens), skip_special_tokens=skip_special_tokens)


def read_table(
    url: str, *, columns: list[str] | None = None, filters: list[tuple[str, str, object]] | None = None
) -> Any:
    filesystem, path = url_to_fs(url)
    return pq.read_table(path, filesystem=filesystem, columns=columns, filters=filters)


def pool_family(family: str) -> list[dict[str, Any]]:
    return read_table(POOL, filters=[("family", "=", family)]).to_pylist()


def extraction_rows(family: str) -> Iterator[dict[str, Any]]:
    """Read every published extraction part for one family."""
    parts = sorted(path.name for path in StoragePath(f"{EXTRACT}/{family}/*.jsonl.gz").glob())
    for name in parts:
        with StoragePath(f"{EXTRACT}/{family}/{name}").open("rb") as handle:
            for line in gzip.decompress(handle.read()).decode().splitlines():
                if line.strip():
                    yield json.loads(line)


def jsonl_gz(url: str) -> Iterator[dict[str, Any]]:
    with StoragePath(url).open("rb") as handle:
        for line in gzip.decompress(handle.read()).decode().splitlines():
            if line.strip():
                yield json.loads(line)


def task_summaries() -> dict[str, dict[str, Any]]:
    return {row["task_id"]: row for row in jsonl_gz(TASKS)}


@lru_cache(maxsize=1)
def _spec_index() -> dict[str, bytes]:
    index = {row["task_id"]: base64.b64decode(row["spec_zlib"]) for row in jsonl_gz(SPECS)}
    try:
        for row in jsonl_gz(RELEASE_SPECS):
            index[row["task_id"]] = base64.b64decode(row["spec_zlib"])
    except FileNotFoundError:
        pass
    return index


def task_spec_blob(task_id: str) -> dict[str, Any]:
    if task_id not in _spec_index():
        raise KeyError(f"no task spec for {task_id}")
    return json.loads(zlib.decompress(_spec_index()[task_id]).decode())


def assistant_text(entry: dict[str, Any]) -> str:
    """The assistant turn's visible text: thinking body plus content, markers stripped."""
    generation = entry.get("generation") or {}
    response = generation.get("response_token_ids") or []
    if response:
        return decode(response, skip_special_tokens=True)
    return entry.get("content") or ""


def served_text(entry: dict[str, Any]) -> str:
    """Decode the turn's response tokens with markers kept, for exact cut offsets."""
    generation = entry.get("generation") or {}
    response = generation.get("response_token_ids") or []
    if not response:
        return ""
    return "".join(_token_text(token) for token in response)


@lru_cache(maxsize=200_000)
def _token_text(token: int) -> str:
    return mochi_tokenizer().decode([token], skip_special_tokens=False)


@lru_cache(maxsize=1)
def _assistant_specials() -> tuple[str, str]:
    """The assistant header and end-of-turn strings from the Mochi template, for joins."""
    header = "<|start_header_id|>assistant<|end_header_id|>\n"
    end = "<|eot_id|>"
    return header, end


def render_messages(conversation: list[dict[str, Any]], *, with_thinking: bool = True) -> list[dict[str, Any]]:
    """Render recorded messages as OpenAI chat messages for the DeepSeek client."""
    messages = []
    for entry in conversation:
        role = entry.get("role")
        if role == "assistant":
            content = assistant_text(entry) if with_thinking else (entry.get("content") or "")
            tool_calls = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments_json"]},
                }
                for call in entry.get("tool_calls") or []
            ]
            messages.append(
                {"role": "assistant", "content": content, "tool_calls": tool_calls}
                if tool_calls
                else {"role": "assistant", "content": content}
            )
        elif role == "tool":
            messages.append(
                {"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content") or ""}
            )
        else:
            messages.append({"role": role or "user", "content": entry.get("content") or entry.get("content_json") or ""})
    return messages
