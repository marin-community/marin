# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Digest and size checks shared by the CC Code row-location workers."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.datakit.store.upstream_locators import OffsetNamespace, SourceFile, SourceManifest, SourceRef

MIB = 1024**2
CONFIG_BYTES = 8 * MIB
MARKER_BYTES = MIB
STREAM_BLOCK_BYTES = 8 * MIB


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def config_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Local path or S3 URI of the stage JSON configuration")
    parser.add_argument("--config-sha256", required=True, help="SHA-256 of the exact configuration bytes")
    return parser


def read_bytes(uri: str, cap: int) -> bytes:
    fs, key = filesystem_for(uri)
    with fs.open(key, "rb") as stream:
        raw = stream.read(cap + 1)
    require(len(raw) <= cap, f"Object exceeds the read cap: {uri}")
    return raw


def load_config(uri: str, sha256: str) -> dict:
    require(re.fullmatch(r"[0-9a-f]{64}", sha256), "Provide a lowercase 64-digit SHA-256 configuration pin")
    raw = read_bytes(uri, CONFIG_BYTES)
    require(hashlib.sha256(raw).hexdigest() == sha256, f"Configuration checksum changed: {uri}")
    config = json.loads(raw)
    require(isinstance(config, dict), "Stage configuration must be a JSON object")
    return config


def read_marker(uri: str) -> tuple[dict, str]:
    raw = read_bytes(uri, MARKER_BYTES)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def exists(uri: str) -> bool:
    fs, key = filesystem_for(uri)
    return fs.exists(key)


def publish_marker(uri: str, marker: dict) -> None:
    fs, key = filesystem_for(uri)
    fs.makedirs(key.rsplit("/", 1)[0], exist_ok=True)
    data = json.dumps(marker, sort_keys=True).encode()
    with fs.open(key, "wb") as stream:
        stream.write(data)
    require(read_bytes(uri, len(data)) == data, f"Marker readback changed: {uri}")


def download(uri: str, destination: Path, size: int, sha256: str) -> None:
    fs, key = filesystem_for(uri)
    require(fs.size(key) == size, f"Object size changed: {uri}")
    digest = hashlib.sha256()
    remaining = size
    with fs.open(key, "rb") as source, destination.open("wb") as target:
        while remaining:
            block = source.read(min(remaining, STREAM_BLOCK_BYTES))
            require(block, f"Short object read: {uri}")
            target.write(block)
            digest.update(block)
            remaining -= len(block)
        require(not source.read(1), f"Object grew during read: {uri}")
    require(digest.hexdigest() == sha256, f"Object checksum changed: {uri}")


def publish_file(local: Path, uri: str, cap: int) -> str:
    require(local.stat().st_size <= cap, f"Output exceeds the file budget: {local}")
    fs, key = filesystem_for(uri)
    fs.makedirs(key.rsplit("/", 1)[0], exist_ok=True)
    digest = hashlib.sha256()
    with local.open("rb") as source, fs.open(key, "wb") as target:
        while block := source.read(STREAM_BLOCK_BYTES):
            target.write(block)
            digest.update(block)
    with fs.open(key, "rb") as stream:
        readback = hashlib.file_digest(stream, "sha256").hexdigest()
    require(readback == digest.hexdigest(), f"Output checksum differs after upload: {uri}")
    return readback


def parse_manifest(spec: dict, expected_sha256: str) -> SourceManifest:
    manifest = SourceManifest(
        SourceRef(**spec["source_ref"]),
        tuple(SourceFile(**record) for record in spec["files"]),
        spec["ordering_evidence"],
        OffsetNamespace(spec["offset_namespace"]),
    )
    require(manifest.sha256 == expected_sha256, "Ordered provider manifest checksum differs")
    return manifest


def check_text_proof(report: dict, recipe: dict) -> None:
    proof = report["original_text_verification"]
    require(
        proof["complete_file_text_check"]
        and proof["native_sha256"] == report["matches_sha256"]
        and proof["matching_physical_witnesses"] == report["matching_provider_rows"]
        and proof["provider_path"] == report["provider_path"]
        and proof["normalization_sha256"] == recipe["normalization_sha256"]
        and proof["transform_sha256"] == recipe["transform_sha256"],
        "First-file text proof differs",
    )
