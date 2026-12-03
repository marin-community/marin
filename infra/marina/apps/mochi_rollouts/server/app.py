# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read rollout archives from Marina's configured object storage."""

import gzip
import io
import json
import zipfile
from dataclasses import dataclass
from typing import Any, BinaryIO, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from marina.applets import AppletServices
from rigging.filesystem.buckets import MissingCredentials, filesystem_for
from rigging.filesystem.paged_listing import is_child

MAX_OBJECT_BYTES = 16 * 1024 * 1024
MAX_RECORD_BYTES = 4 * 1024 * 1024
RECORD_SUFFIXES = (".json", ".json.gz", ".jsonl", ".jsonl.gz")
ROLLOUT_SUFFIXES = (*RECORD_SUFFIXES, ".zip")
INVALID_URL = "Enter an s3://bucket/path or gs://bucket/path URL."


@dataclass(frozen=True)
class FolderEntry:
    name: str
    url: str
    directory: bool


@dataclass(frozen=True)
class FolderPage:
    entries: list[FolderEntry]
    next_token: str | None
    kind: Literal["folder"] = "folder"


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


def folder_page(fs: Any, path: str, scheme: str, token: str | None, recursive: bool) -> FolderPage:
    entries, next_token = fs.listing.page(path, token, "" if recursive else "/")
    return FolderPage(
        entries=[
            FolderEntry(
                name=item["name"].rstrip("/").rsplit("/", 1)[-1],
                url=f"{scheme}://{item['name']}",
                directory=item["type"] == "directory",
            )
            for item in entries
            if is_child(path, item["name"])
            and (
                item["type"] == "file" and item["name"].endswith(".zip")
                if recursive
                else item["type"] == "directory" or item["name"].endswith(ROLLOUT_SUFFIXES)
            )
        ],
        next_token=next_token,
    )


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


def zip_preview(source: BinaryIO, member: str | None, include_index: bool) -> ArchiveIndex | RecordPreview:
    with zipfile.ZipFile(io.BytesIO(bounded_read(source, MAX_OBJECT_BYTES))) as archive:
        members = [
            item.filename
            for item in archive.infolist()
            if not item.is_dir() and item.filename.endswith(RECORD_SUFFIXES) and item.filename != "manifest.json"
        ]
        if member is None and include_index and members:
            member = members[0]
        if member is None:
            return ArchiveIndex(members=members)
        if member not in members:
            raise HTTPException(404, "Rollout record was not found in this archive.")
        with archive.open(member) as record:
            text = document(member, record)
        return ArchiveIndex(members=members, preview=text) if include_index else RecordPreview(text=text)


def create_api(_services: AppletServices) -> FastAPI:
    api = FastAPI()

    @api.get("/open")
    def open_rollouts(
        url: str,
        token: str | None = None,
        member: str | None = None,
        recursive: bool = False,
        include_index: bool = False,
    ) -> FolderPage | ArchiveIndex | RecordPreview:
        url = checked_url(url)
        try:
            fs, path = filesystem_for(url)
            if recursive or token is not None or url.endswith("/") or fs.isdir(path):
                return folder_page(fs, path, urlsplit(url).scheme, token, recursive)

            if not path.endswith(ROLLOUT_SUFFIXES):
                raise HTTPException(415, "Open a rollout ZIP, JSON, JSONL, or gzip-compressed JSON file.")
            with fs.open(path, "rb", block_size=256 * 1024, cache_type="readahead") as source:
                if path.endswith(".zip"):
                    return zip_preview(source, member, include_index)
                return RecordPreview(text=document(path, source))
        except MissingCredentials as error:
            raise HTTPException(503, "Marina has no configured credentials for this bucket.") from error
        except PermissionError as error:
            raise HTTPException(403, "Marina cannot read this bucket or object.") from error
        except FileNotFoundError as error:
            raise HTTPException(404, "Rollout path was not found.") from error
        except (zipfile.BadZipFile, gzip.BadGzipFile, UnicodeError, json.JSONDecodeError, EOFError) as error:
            raise HTTPException(422, "The rollout file could not be decoded.") from error

    return api
