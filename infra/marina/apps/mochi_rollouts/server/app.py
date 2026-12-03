# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read rollout archives from Marina's configured object storage."""

import gzip
import io
import json
import zipfile
from dataclasses import dataclass
from typing import BinaryIO, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from marina.applets import AppletServices
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.paged_listing import is_child

MAX_OBJECT_BYTES = 16 * 1024 * 1024
MAX_RECORD_BYTES = 4 * 1024 * 1024
RECORD_SUFFIXES = (".json", ".json.gz", ".jsonl", ".jsonl.gz")
ZIP_SUFFIX = ".zip"
ROLLOUT_SUFFIXES = (*RECORD_SUFFIXES, ZIP_SUFFIX)
INVALID_URL = "Enter an s3://bucket/path or gs://bucket/path URL."


@dataclass(frozen=True)
class ArchiveEntry:
    name: str
    url: str


@dataclass(frozen=True)
class ArchivePage:
    entries: list[ArchiveEntry]
    next_token: str | None


@dataclass(frozen=True)
class ArchiveIndex:
    members: list[str]
    preview: str | None = None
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


def bounded_read(source: BinaryIO, limit: int) -> bytes:
    data = source.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Preview exceeds the {limit // (1024 * 1024)} MiB limit.")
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
    with zipfile.ZipFile(io.BytesIO(bounded_read(source, MAX_OBJECT_BYTES))) as archive:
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

    return api
