# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover frozen NSF award coordinates from version-pinned provider ZIPs."""

import json
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from marin.datakit.download.nsf_awards import NSF_LIST_FILES_HEADERS, NSF_LIST_FILES_URL, _award_to_record

from experiments.datakit.scripts.hero_row_locations import original_rows
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import MIB, download, require, sha256
from experiments.datakit.scripts.metadata_cluster_reconstruction import _recipe
from experiments.datakit.store.provider_reconstruction import provider_normalizer

SOURCE = "nsf_awards"
READ_MODE = "verified-nsf-award-zip"
ARCHIVE_HOST = "nsf-01-prod-edw-awardsearch.s3.amazonaws.com"
FROZEN_HISTORICAL_ROOT = "s3://marin-us-east-02a/marin/raw/nsf-awards_6d7f6004"
HISTORICAL_ARCHIVE = "s3://marin-na/marin/raw/nsf-awards_6d7f6004"
MAX_ZIP_BYTES = 192 * MIB
MAX_JSON_BYTES = 4 * MIB
MAX_ARCHIVE_FILES = 42
EXPECTED_HISTORICAL_ROWS = 422287


def validate_inventory(plan: dict) -> None:
    """Require every historical annual file and the current exact provider version."""
    files = plan["provider_files"]
    require(
        plan["source"] == SOURCE
        and plan["kind"] == "canonical-content"
        and plan["nsf_reader_sha256"] == sha256(Path(__file__).read_bytes())
        and len(files) == MAX_ARCHIVE_FILES
        and sum(file["archive"]["rows"] for file in files) == EXPECTED_HISTORICAL_ROWS,
        "NSF carrier differs from the frozen annual archive",
    )
    years = []
    for file in files:
        current = file["original_pin"]
        archived = file["archive"]
        year = current["year"]
        require(
            type(year) is int
            and 1960 <= year <= 2025
            and file["rows"] is None
            and file["read_mode"] == READ_MODE
            and file["uri"] == file["origin"] == f"https://{ARCHIVE_HOST}/{year}.zip?versionId={current['version_id']}"
            and 0 < current["size"] == file["pin"]["size"] == file["max_bytes"] <= MAX_ZIP_BYTES
            and re.fullmatch(r"[A-Za-z0-9_.-]+", current["version_id"]) is not None
            and re.fullmatch(r'"[a-f0-9]{32}(?:-[1-9][0-9]*)?"', current["etag"]) is not None
            and archived["path"] == f"{HISTORICAL_ARCHIVE}/{year}.parquet"
            and re.fullmatch(r"[a-f0-9]{64}", archived["sha256"]) is not None
            and 0 < archived["size"] <= MAX_ZIP_BYTES
            and 0 < archived["rows"],
            "NSF annual file lacks its exact archive and provider pins",
        )
        years.append(year)
    require(years == sorted(set(years)), "NSF annual archive list is missing or repeated")


def read_version(pin: dict) -> bytes:
    """Fetch the currently granted signed URL and verify the same object version."""
    listing = requests.get(NSF_LIST_FILES_URL, headers=NSF_LIST_FILES_HEADERS, timeout=30)
    require(listing.status_code == 200, f"NSF inventory request returned HTTP {listing.status_code}")
    name = f"{pin['year']}.zip"
    (item,) = (entry for entry in listing.json()["files"] if entry["fileName"] == name)
    url = urlsplit(item["downloadUrl"])
    require(
        url.scheme == "https"
        and url.hostname == ARCHIVE_HOST
        and url.path == f"/{name}"
        and int(item["size"]) == pin["size"]
        and item["lastModified"] == pin["last_modified"],
        f"NSF provider inventory changed for {name}",
    )
    try:
        with requests.get(
            item["downloadUrl"], headers={"If-Match": pin["etag"]}, stream=True, timeout=60, allow_redirects=False
        ) as response:
            require(response.status_code == 200, f"NSF original {name} returned HTTP {response.status_code}")
            require(
                response.headers.get("x-amz-version-id") == pin["version_id"]
                and response.headers.get("ETag") == pin["etag"]
                and int(response.headers.get("Content-Length", "0")) == pin["size"],
                f"NSF provider object changed for {name}",
            )
            body = response.raw.read(pin["size"] + 1)
    except requests.RequestException as exc:
        raise ValueError(f"NSF original {name} failed with {type(exc).__name__}") from None
    require(len(body) == pin["size"], f"NSF provider body size changed for {name}")
    return body


def validate_report(file: dict, report: dict) -> None:
    """Reconcile the version-bound scan with its full historical annual file."""
    proof = report["nsf_original"]
    missing = proof["historical_rows_without_unique_current_member"]
    require(
        re.fullmatch(r"[a-f0-9]{64}", proof["original_sha256"]) is not None
        and report["read_bytes"] == file["original_pin"]["size"]
        and proof["historical_rows"] == file["archive"]["rows"]
        and missing >= 0
        and report["projected_rows"] + missing == proof["historical_rows"],
        "NSF original projection failed to account for historical award matches",
    )


def archive_coordinates(body: bytes, archived_rows: pa.Table, index: int, recipe: dict) -> tuple[pa.Table, int, dict]:
    """Emit ZIP member ordinals supported by exact historical award and text witnesses."""
    replay = provider_normalizer(_recipe(recipe))

    def keys(records):
        for record in records:
            if record["awd_id"] is not None:
                for normalized in replay([record]):
                    yield (str(record["awd_id"]), bytes.fromhex(normalized["id"]))

    historic = Counter(keys(archived_rows.to_pylist()))
    current = Counter()
    positions = {}
    with ZipFile(BytesIO(body)) as archive:
        members = archive.infolist()
        for offset, member in enumerate(members):
            if member.is_dir() or not member.filename.endswith(".json"):
                continue
            require(0 < member.file_size <= MAX_JSON_BYTES, "NSF award JSON member exceeds its bound")
            with archive.open(member) as stream:
                record = _award_to_record(json.load(stream))
            if record is None:
                continue
            for key in keys([record]):
                current[key] += 1
                positions[key] = offset
    # A changed version can add, remove or repeat a historical award. Retain only
    # unique current member origins also witnessed in the archived input.
    coordinates = [(key[1], index, positions[key]) for key, count in historic.items() if count == current[key] == 1]
    table = (
        pa.Table.from_arrays(list(zip(*coordinates, strict=True)), schema=original_rows.PROVIDER_SCHEMA)
        if coordinates
        else pa.Table.from_batches([], schema=original_rows.PROVIDER_SCHEMA)
    )
    return (
        table,
        len(members),
        {
            "original_sha256": sha256(body),
            "historical_rows": len(archived_rows),
            "historical_rows_without_unique_current_member": len(archived_rows) - len(table),
        },
    )


def project_original(plan: dict, file: dict) -> tuple[pa.Table, int, int, dict]:
    """Verify archived normalization input bytes and scan one original ZIP once."""
    archived = file["archive"]
    with TemporaryDirectory(prefix="hero-nsf-awards-") as work:
        path = Path(work) / "archived.parquet"
        download(archived["path"], path, archived["size"], archived["sha256"], MAX_ZIP_BYTES)
        old = pq.ParquetFile(path).read(columns=["awd_id", "text"], use_threads=False)
    require(len(old) == archived["rows"], "Frozen NSF historical rows differ from their pinned count")
    raw = read_version(file["original_pin"])
    table, physical_rows, proof = archive_coordinates(raw, old, file["index"], plan["recipe"])
    return table, len(raw), physical_rows, proof
