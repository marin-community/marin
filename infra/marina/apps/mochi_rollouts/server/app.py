# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read rollout archives from Marina's configured object storage."""

import gzip
import json
import math
import os
import zipfile
from dataclasses import dataclass, replace
from typing import BinaryIO, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from marina.applets import AppletServices
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.paged_listing import is_child
from rltypes.grading import Outcome

MIB = 1024 * 1024
MAX_OBJECT_BYTES = 16 * MIB
MAX_RECORD_BYTES = 4 * MIB
RECORD_SUFFIXES = (".json", ".json.gz", ".jsonl", ".jsonl.gz")
ZIP_SUFFIX = ".zip"
ROLLOUT_SUFFIXES = (*RECORD_SUFFIXES, ZIP_SUFFIX)
INVALID_URL = "Enter an s3://bucket/path or gs://bucket/path URL."
_LEGACY_VERIFICATION_STATUS = {"verified": Outcome.GRADED.value, "error": Outcome.INFRA_ERROR.value}


@dataclass(frozen=True)
class ArchiveEntry:
    name: str
    url: str


@dataclass(frozen=True)
class ArchivePage:
    entries: list[ArchiveEntry]
    next_token: str | None


@dataclass(frozen=True)
class RolloutSummary:
    outcome: str
    stop_reason: str | None
    reward: float | None
    member_count: int


@dataclass(frozen=True)
class ArchiveIndex:
    members: list[str]
    preview: str | None = None
    summary: RolloutSummary | None = None
    kind: Literal["archive"] = "archive"


@dataclass(frozen=True)
class RecordPreview:
    text: str
    kind: Literal["record"] = "record"


def checked_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise HTTPException(400, INVALID_URL) from error
    if (
        parsed.scheme not in ("s3", "gs")
        or not parsed.netloc
        or not parsed.path.strip("/")
        or parsed.query
        or parsed.fragment
        or any(part in (".", "..") for part in parsed.path.split("/"))
        or any(char in parsed.netloc for char in "@:\\")
    ):
        raise HTTPException(400, INVALID_URL)
    return parsed.geturl()


def enforce_preview_limit(size: int, limit: int) -> None:
    if size > limit:
        raise HTTPException(413, f"Preview exceeds the {limit // MIB} MiB limit.")


def bounded_read(source: BinaryIO, limit: int) -> bytes:
    data = source.read(limit + 1)
    enforce_preview_limit(len(data), limit)
    return data


def document(name: str, source: BinaryIO) -> str:
    if name.endswith(".gz"):
        with gzip.GzipFile(fileobj=source) as decoded:
            data = bounded_read(decoded, MAX_RECORD_BYTES)
    else:
        data = bounded_read(source, MAX_RECORD_BYTES)
    text = data.decode("utf-8")
    if not name.removesuffix(".gz").endswith(".jsonl"):
        json.loads(text)
    return text


def zip_preview(source: BinaryIO, member: str | None) -> ArchiveIndex:
    enforce_preview_limit(source.seek(0, os.SEEK_END), MAX_OBJECT_BYTES)
    with zipfile.ZipFile(source) as archive:
        members = [
            item.filename
            for item in archive.infolist()
            if not item.is_dir() and item.filename.endswith(RECORD_SUFFIXES) and item.filename != "manifest.json"
        ]
        if member is None and not members:
            return ArchiveIndex(members=[])
        if member is None:
            member = members[0]
        if member not in members:
            raise HTTPException(404, "Rollout record was not found in this archive.")
        with archive.open(member) as record:
            text = document(member, record)
        return ArchiveIndex(members=members, preview=text)


def as_object(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def rollout_summary(archive: ArchiveIndex) -> RolloutSummary:
    if archive.preview is None:
        return RolloutSummary("unscored", None, None, len(archive.members))
    try:
        record = as_object(json.loads(archive.preview))
    except json.JSONDecodeError:
        # Multi-row JSONL has no single rollout outcome.
        return RolloutSummary("unscored", None, None, len(archive.members))
    response = as_object(record.get("response"))
    verification = as_object(record.get("verification_result") or record.get("verification"))
    raw_reward = record.get("reward")
    value = raw_reward.get("outcome") if isinstance(raw_reward, dict) else raw_reward
    reward = (
        float(value) if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) else None
    )
    stop = response.get("stop_reason") or record.get("stop_reason")

    has_response = bool(response.get("text") or response.get("token_ids") or record.get("output_response"))
    messages = response.get("messages") or record.get("messages")
    if not has_response and isinstance(messages, list):
        has_response = any(
            message.get("role") == "assistant"
            and (message.get("content") or message.get("reasoning") or message.get("tool_calls"))
            for message in map(as_object, messages)
        )
    raw_status = verification.get("status")
    verification_status = (
        _LEGACY_VERIFICATION_STATUS.get(raw_status, raw_status) if isinstance(raw_status, str) else None
    )
    if record and ("response" in record or "output_response" in record) and not has_response:
        outcome = "no_response"
    elif verification_status == Outcome.INFRA_ERROR:
        outcome = "verifier_error"
    elif reward is None or verification_status in (Outcome.UNAVAILABLE, Outcome.SKIPPED):
        outcome = "unscored"
    elif reward >= 1:
        outcome = "pass"
    elif reward > 0:
        outcome = "partial"
    else:
        outcome = "fail"
    return RolloutSummary(outcome, stop if isinstance(stop, str) else None, reward, len(archive.members))


def read_rollout(url: str, member: str | None = None) -> ArchiveIndex | RecordPreview:
    url = checked_url(url)
    if not url.endswith(ROLLOUT_SUFFIXES):
        raise HTTPException(415, "Open a rollout record or select a rollout from a directory.")
    try:
        fs, path = filesystem_for(url)
        with fs.open(path, "rb", block_size=256 * 1024, cache_type="readahead") as source:
            if path.endswith(ZIP_SUFFIX):
                return zip_preview(source, member)
            return RecordPreview(text=document(path, source))
    except (zipfile.BadZipFile, gzip.BadGzipFile, UnicodeError, json.JSONDecodeError, EOFError) as error:
        raise HTTPException(422, "The rollout could not be decoded.") from error


def create_api(_services: AppletServices) -> FastAPI:
    api = FastAPI()

    @api.exception_handler(MissingCredentials)
    async def missing_credentials(_request: Request, _error: MissingCredentials) -> JSONResponse:
        return JSONResponse({"detail": "Marina has no configured credentials for this bucket."}, status_code=503)

    @api.exception_handler(PermissionError)
    async def permission_denied(_request: Request, _error: PermissionError) -> JSONResponse:
        return JSONResponse({"detail": "Marina cannot read this bucket or object."}, status_code=403)

    @api.exception_handler(FileNotFoundError)
    async def missing_path(_request: Request, _error: FileNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "Rollout path was not found."}, status_code=404)

    @api.get("/archives")
    def list_archives(url: str, token: str | None = None) -> ArchivePage:
        url = checked_url(url)
        fs, path = filesystem_for(url)
        entries, next_token = fs.listing.page(path, token, "")
        scheme = urlsplit(url).scheme
        return ArchivePage(
            entries=[
                ArchiveEntry(item["name"].rsplit("/", 1)[-1], f"{scheme}://{item['name']}")
                for item in entries
                if item["type"] == "file" and item["name"].endswith(ZIP_SUFFIX) and is_child(path, item["name"])
            ],
            next_token=next_token,
        )

    @api.get("/open")
    def open_rollout(url: str, member: str | None = None) -> ArchiveIndex | RecordPreview:
        record = read_rollout(url, member)
        if isinstance(record, ArchiveIndex):
            return replace(record, summary=rollout_summary(record))
        return record

    @api.get("/summary")
    def summarize_rollout(url: str) -> RolloutSummary:
        if not url.endswith(ZIP_SUFFIX):
            raise HTTPException(415, "Choose a rollout from the training list.")
        archive = read_rollout(url)
        assert isinstance(archive, ArchiveIndex)
        return rollout_summary(archive)

    return api
