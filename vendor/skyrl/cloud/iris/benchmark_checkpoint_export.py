"""Verify two HF exports across different safetensors shard layouts."""

import argparse
import hashlib
import json
from dataclasses import dataclass

from marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from marinskyrl.model_manifest import (
    HF_WEIGHT_INDEX_FILENAME,
    SAFETENSORS_LENGTH_PREFIX_BYTES,
    ModelManifest,
    build_safetensors_weight_index,
    read_safetensors_header,
)
from marinskyrl.resource_locator import join_resource_path
from skyrl_train.io import io

_READ_BYTES = 8 * 1024 * 1024
_CONFIG_FILES = ("config.json", "generation_config.json")


@dataclass(frozen=True)
class ExportDigests:
    tensors: dict[str, str]
    configs: dict[str, str]


def export_digests(root: str) -> ExportDigests:
    """Read the logical tensor and config digests of a completed export."""
    manifest_path = join_resource_path(root, MODEL_MANIFEST_FILENAME)
    with io.open_file(manifest_path) as source:
        manifest = ModelManifest.from_mapping(json.load(source), manifest_path)

    shards = {}
    tensors = {}
    for entry in manifest.files:
        if not entry.path.endswith(".safetensors"):
            continue
        path = join_resource_path(root, entry.path)
        with io.open_file(path) as source:
            header_bytes, keys = read_safetensors_header(source, path)
            header = json.loads(header_bytes[SAFETENSORS_LENGTH_PREFIX_BYTES:])
            data_start = len(header_bytes)
            offset = 0
            for name in sorted(keys, key=lambda name: header[name]["data_offsets"]):
                item = header[name]
                begin, end = item["data_offsets"]
                if begin != offset or end < begin or data_start + end > entry.size:
                    raise ValueError(f"Invalid offsets for {name!r} in {path}")
                if name in tensors:
                    raise ValueError(f"Duplicate tensor {name!r} in {root}")
                digest = hashlib.sha256(json.dumps([name, item["dtype"], item["shape"]]).encode())
                remaining = end - begin
                while remaining:
                    chunk = source.read(min(remaining, _READ_BYTES))
                    if not chunk:
                        raise ValueError(f"Truncated tensor {name!r} in {path}")
                    digest.update(chunk)
                    remaining -= len(chunk)
                offset = end
                tensors[name] = digest.hexdigest()
            if data_start + offset != entry.size or source.read(1):
                raise ValueError(f"Unexpected data after the tensors in {path}")
        shards[entry.path] = entry.size, keys

    with io.open_file(join_resource_path(root, HF_WEIGHT_INDEX_FILENAME)) as source:
        build_safetensors_weight_index(shards, root, existing=source.read())

    configs = {}
    for name in _CONFIG_FILES:
        with io.open_file(join_resource_path(root, name)) as source:
            configs[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return ExportDigests(tensors, configs)


def _verify_digests(reference: ExportDigests, actual: ExportDigests) -> int:
    for name in sorted(reference.tensors.keys() | actual.tensors.keys()):
        if reference.tensors.get(name) != actual.tensors.get(name):
            raise ValueError(f"Tensor differs from baseline: {name}")
    for name in _CONFIG_FILES:
        if reference.configs[name] != actual.configs[name]:
            raise ValueError(f"Config differs from baseline: {name}")
    return len(reference.tensors)


def verify_export(baseline: str, candidate: str) -> int:
    """Require identical logical tensors and configs, allowing different sharding."""
    return _verify_digests(export_digests(baseline), export_digests(candidate))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    verify = commands.add_parser("verify", help="Compare two completed HF exports")
    verify.add_argument("baseline")
    verify.add_argument("candidate")
    args = parser.parse_args()
    print(json.dumps({"tensors_verified": verify_export(args.baseline, args.candidate), "configs_verified": _CONFIG_FILES}))


if __name__ == "__main__":
    main()
