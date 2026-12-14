# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project MASSIVE source coordinates from the pinned official locale archive."""

import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

import pyarrow as pa
import requests
from marin.datakit.download.massive import MASSIVE_TARBALL_URL, MASSIVE_VERSION

from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import MIB, require
from experiments.datakit.scripts.hero_row_locations.original_rows import PROVIDER_SCHEMA
from experiments.datakit.store.provider_reconstruction import (
    ProviderTransform,
    ReconstructionRecipe,
    provider_normalizer,
)

SOURCE = "massive_function_calling"
LOCALE_COUNT = 52
EXPECTED_ROWS = 859_092
MAX_ARCHIVE_BYTES = 40_251_390
MAX_MEMBER_BYTES = 16_000_000
MAX_LINE_BYTES = 64 * 1024
MAX_ARCHIVE_HEADERS = 128
MAX_OTHER_MEMBER_BYTES = 8 * MIB
COORDINATE_SCHEMA = PROVIDER_SCHEMA.append(pa.field("source_id", pa.string(), nullable=False))


def download_original(pin: dict, path: Path) -> str:
    """Stream exactly one conditional official archive into a temporary file."""
    require(
        pin["url"] == MASSIVE_TARBALL_URL
        and pin["size"] == MAX_ARCHIVE_BYTES
        and re.fullmatch(r'"[0-9a-f]{32}-[1-9][0-9]*"', pin["etag"]) is not None,
        "MASSIVE archive does not match the pinned official versioned object",
    )
    headers = {"If-Match": pin["etag"], "Accept-Encoding": "identity"}
    digest = hashlib.sha256()
    size = 0
    with requests.get(pin["url"], headers=headers, stream=True, timeout=(10, 60), allow_redirects=False) as response:
        require(
            response.status_code == 200
            and response.headers.get("ETag") == pin["etag"]
            and response.headers.get("Content-Length") == str(pin["size"])
            and response.headers.get("Content-Encoding", "identity") == "identity",
            "MASSIVE official archive response differs from its immutable object pin",
        )
        with path.open("xb") as stream:
            for block in response.raw.stream(MIB, decode_content=False):
                size += len(block)
                require(size <= pin["size"], "MASSIVE archive exceeded its original byte allowance")
                digest.update(block)
                stream.write(block)
    require(size == pin["size"], "MASSIVE official archive is truncated")
    return digest.hexdigest()


def project_archive(path: Path, historical: list[dict], recipe: ReconstructionRecipe) -> tuple[list[dict], pa.Table]:
    """Project normalized identity and original JSONL line ordinal for each ordered locale member."""
    names = [item["file"] for item in historical]
    require(names == sorted(set(names)) and len(names) == LOCALE_COUNT, "MASSIVE staged locale inventory differs")
    require(recipe.transform == ProviderTransform.MASSIVE, "Expected the MASSIVE production function-calling recipe")
    normalize = provider_normalizer(recipe)
    indexed = {item["file"]: (index, item) for index, item in enumerate(historical)}
    reports = {}
    tables = []
    expanded_other_bytes = 0
    with tarfile.open(path, mode="r|gz") as archive:
        for member_count, member in enumerate(archive, 1):
            require(member_count <= MAX_ARCHIVE_HEADERS, "Unexpected MASSIVE archive header count")
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix != ".jsonl":
                expanded_other_bytes += member.size
                require(expanded_other_bytes <= MAX_OTHER_MEMBER_BYTES, "Unexpected unrelated MASSIVE archive bytes")
                continue
            require(
                name.parts == (MASSIVE_VERSION, "data", name.name) and name.name in indexed and name.name not in reports,
                f"Unexpected original MASSIVE member {name}",
            )
            rank, frozen = indexed[name.name]
            require(0 < member.size == frozen["size"] <= MAX_MEMBER_BYTES, f"MASSIVE member size changed: {name}")
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                sha = hashlib.sha256()
                md5 = hashlib.md5(usedforsecurity=False)
                ids, source_ids, offsets = [], [], []
                line = stream.readline(MAX_LINE_BYTES + 1)
                while line:
                    require(len(line) <= MAX_LINE_BYTES, f"MASSIVE original row exceeds its byte allowance: {name}")
                    sha.update(line)
                    md5.update(line)
                    original = json.loads(line)
                    require(original["locale"] == name.stem, f"MASSIVE original row belongs to another locale: {name}")
                    (document,) = normalize([original])
                    ids.append(bytes.fromhex(document["id"]))
                    source_ids.append(document["source_id"])
                    offsets.append(len(offsets))
                    line = stream.readline(MAX_LINE_BYTES + 1)
            require(frozen["etag"] == f'"{md5.hexdigest()}"', f"MASSIVE member differs from frozen stage ETag: {name}")
            reports[name.name] = {
                "index": rank,
                "archive_member": str(name),
                "member_bytes": member.size,
                "member_sha256": sha.hexdigest(),
                "historical_stage_etag": frozen["etag"],
                "rows": len(ids),
            }
            tables.append(pa.Table.from_arrays([ids, [rank] * len(ids), offsets, source_ids], schema=COORDINATE_SCHEMA))
    require(set(reports) == set(indexed), "Official MASSIVE archive is missing historical locale members")
    rows = pa.concat_tables(tables).sort_by([("file_index", "ascending"), ("file_row", "ascending")])
    require(len(rows) == EXPECTED_ROWS, "Official MASSIVE physical rows differ from frozen producer counts")
    return [reports[name] for name in names], rows
