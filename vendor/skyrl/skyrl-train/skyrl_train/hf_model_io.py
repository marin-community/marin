"""Validation and ordered publication for Hugging Face safetensors models."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from loguru import logger
from marinskyrl.hf_model import (
    GENERATION_CONFIG_NAME,
    GenerationConfigTokenizer,
    export_generation_config,
    normalize_fast_tokenizer_metadata,
    write_generation_config,
)
from marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from marinskyrl.model_manifest import (
    HF_WEIGHT_INDEX_FILENAME,
    ModelManifest,
    ModelManifestFile,
    build_model_manifest,
    build_safetensors_weight_index,
    read_safetensors_header,
    sha256_file,
    write_local_model_manifest,
)
from marinskyrl.resource_locator import join_resource_path
from rigging.filesystem.conditional_object import conditional_object
from safetensors.torch import save, save_file
from torch import Tensor, contiguous_format
from transformers.utils import cached_file

from skyrl_train.io import io

HF_WEIGHT_FILENAME = "model.safetensors"
EXPORT_TIMINGS_FILENAME = "export-timings.json"


@dataclass(frozen=True)
class HfExportOptions:
    """Optional writer variants for standalone checkpoint export."""

    upload_max_concurrency: int | None = None
    parallel_writers: bool = False
    stream_weights: bool = False


@dataclass
class HfExportTiming:
    """Timing and size reported by the export writer."""

    bridge_export_seconds: float | None = None
    convert_and_gather_seconds: float | None = None
    safetensors_write_seconds: float | None = None
    index_and_config_seconds: float = 0.0
    upload_seconds: float = 0.0
    bytes_written: int = 0
    upload_max_concurrency: int | None = None


@dataclass(frozen=True)
class HfExportFragment:
    """Files and shard headers published by one experimental writer."""

    files: tuple[ModelManifestFile, ...]
    shards: dict[str, tuple[int, tuple[str, ...]]]
    timings: HfExportTiming


def claim_export_output(claim_path: str, checkpoint_path: str) -> None:
    """Reserve a fresh export path for this invocation."""
    claim = json.dumps({"checkpoint_path": checkpoint_path, "owner": uuid4().hex}).encode()
    conditional_object(claim_path).write(claim, expected_version=None)


def _time_weight_conversion(
    weights: Iterable[tuple[str, Tensor]], timings: HfExportTiming
) -> Iterable[tuple[str, Tensor]]:
    source = iter(weights)
    elapsed = 0.0
    while True:
        started = time.monotonic()
        weight = next(source, None)
        elapsed += time.monotonic() - started
        if weight is None:
            timings.convert_and_gather_seconds = elapsed
            return
        yield weight


def save_megatron_hf_model(
    bridge,
    model,
    output_dir: str,
    *,
    rank_zero: bool,
    local_state_source_type: type,
    save_configs: Callable[[str], None],
    upload_max_concurrency: int | None = None,
) -> HfExportTiming | None:
    """Export a Megatron model and publish its completed HF files on rank zero."""
    source = getattr(getattr(bridge.hf_pretrained, "state", None), "source", None)
    use_bridge_writer = isinstance(source, local_state_source_type) and bool(source.key_to_filename_map)
    weights = None if use_bridge_writer else bridge.export_hf_weights(model, cpu=True)
    timings = HfExportTiming(upload_max_concurrency=upload_max_concurrency) if rank_zero else None
    if rank_zero:
        model_dir = local_hf_model_dir(output_dir, timings=timings)
    elif weights is None:
        # Bridge's save is collective even when only rank zero publishes.
        model_dir = TemporaryDirectory() if io.is_cloud_path(output_dir) else nullcontext(output_dir)
    else:
        for _ in weights:
            pass
        return

    with model_dir as work_dir:
        started = time.monotonic()
        if weights is None:
            bridge.save_hf_weights(model, work_dir)
            if timings is not None:
                timings.bridge_export_seconds = time.monotonic() - started
        else:
            assert timings is not None
            write_hf_weight_shards(_time_weight_conversion(weights, timings), work_dir)
            assert timings.convert_and_gather_seconds is not None
            timings.safetensors_write_seconds = time.monotonic() - started - timings.convert_and_gather_seconds
        if timings is not None:
            started = time.monotonic()
            save_configs(work_dir)
            timings.index_and_config_seconds += time.monotonic() - started
    return timings


def write_hf_weight_shards(
    weights: Iterable[tuple[str, Tensor]],
    output_dir: str,
    *,
    shard_size_bytes: int = 5_000_000_000,
    filename_prefix: str = "model",
    save_shard: Callable = save_file,
) -> None:
    """Write a stream of CPU weights as Safetensors shards for the export finalizer."""
    directory = Path(output_dir)
    shard = {}
    size = 0
    shard_number = 1

    def flush():
        nonlocal size, shard_number
        save_shard(shard, directory / f"{filename_prefix}-{shard_number:05d}.safetensors", metadata={"format": "pt"})
        shard.clear()
        size = 0
        shard_number += 1

    for name, tensor in weights:
        tensor_bytes = tensor.numel() * tensor.element_size()
        if shard and size + tensor_bytes > shard_size_bytes:
            flush()
        shard[name] = tensor.clone(memory_format=contiguous_format)
        size += tensor_bytes
    if shard:
        flush()


def save_hf_export_fragment(
    weights: Iterable[tuple[str, Tensor]],
    output_dir: str,
    *,
    rank: int,
    writer_count: int,
    stream_weights: bool,
    save_configs: Callable[[str], None],
    upload_max_concurrency: int | None,
) -> HfExportFragment:
    """Write one rank's tensors and upload its files before finalization."""
    timings = HfExportTiming(upload_max_concurrency=upload_max_concurrency)
    files = []
    shards = {}
    selected = (weight for index, weight in enumerate(weights) if index % writer_count == rank)

    def stream_shard(shard, path, *, metadata):
        payload = save(shard, metadata=metadata)
        started = time.monotonic()
        with BytesIO(payload) as source:
            _, keys = read_safetensors_header(source, path.name)
        files.append(ModelManifestFile(path=path.name, size=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
        shards[path.name] = (len(payload), keys)
        timings.index_and_config_seconds += time.monotonic() - started
        started = time.monotonic()
        with io.open_file(join_resource_path(output_dir, path.name), "wb") as destination:
            content = memoryview(payload)
            for offset in range(0, len(content), 8 * 1024 * 1024):
                destination.write(content[offset : offset + 8 * 1024 * 1024])
        timings.upload_seconds += time.monotonic() - started

    with TemporaryDirectory() as work_dir:
        started = time.monotonic()
        write_hf_weight_shards(
            _time_weight_conversion(selected, timings),
            work_dir,
            shard_size_bytes=512 * 1024 * 1024 if stream_weights else 5_000_000_000,
            filename_prefix=f"model-rank-{rank:05d}",
            save_shard=stream_shard if stream_weights else save_file,
        )
        assert timings.convert_and_gather_seconds is not None
        timings.safetensors_write_seconds = (
            time.monotonic()
            - started
            - timings.convert_and_gather_seconds
            - timings.upload_seconds
            - timings.index_and_config_seconds
        )
        directory = Path(work_dir)
        if rank == 0:
            started = time.monotonic()
            save_configs(work_dir)
            normalize_fast_tokenizer_metadata(directory)
            timings.index_and_config_seconds += time.monotonic() - started
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            started = time.monotonic()
            name = path.relative_to(directory).as_posix()
            size = path.stat().st_size
            files.append(ModelManifestFile(path=name, size=size, sha256=sha256_file(path)))
            concurrency = None
            if path.suffix == ".safetensors":
                with path.open("rb") as source:
                    _, keys = read_safetensors_header(source, str(path))
                shards[name] = (size, keys)
                concurrency = upload_max_concurrency
            timings.index_and_config_seconds += time.monotonic() - started
            started = time.monotonic()
            io.upload_file(str(path), join_resource_path(output_dir, name), max_concurrency=concurrency)
            timings.upload_seconds += time.monotonic() - started
    timings.bytes_written = sum(entry.size for entry in files)
    return HfExportFragment(tuple(files), shards, timings)


def finish_hf_export_fragments(fragments: list[HfExportFragment], output_dir: str) -> HfExportTiming:
    """Publish completion metadata after the full set of shard uploads."""
    started = time.monotonic()
    files = [entry for fragment in fragments for entry in fragment.files]
    shards = {name: header for fragment in fragments for name, header in fragment.shards.items()}
    index = build_safetensors_weight_index(shards, output_dir)
    files.append(
        ModelManifestFile(path=HF_WEIGHT_INDEX_FILENAME, size=len(index), sha256=hashlib.sha256(index).hexdigest())
    )
    manifest = build_model_manifest(tuple(sorted(files, key=lambda entry: entry.path)), None, None)
    finalize_seconds = time.monotonic() - started
    started = time.monotonic()
    io.write_bytes_atomic(join_resource_path(output_dir, HF_WEIGHT_INDEX_FILENAME), index)
    io.write_bytes_atomic(
        join_resource_path(output_dir, MODEL_MANIFEST_FILENAME), (manifest.model_dump_json(indent=2) + "\n").encode()
    )
    # Writer phases overlap. These maxima describe the slowest rank in each phase.
    return HfExportTiming(
        convert_and_gather_seconds=max(part.timings.convert_and_gather_seconds or 0.0 for part in fragments),
        safetensors_write_seconds=max(part.timings.safetensors_write_seconds or 0.0 for part in fragments),
        index_and_config_seconds=max(part.timings.index_and_config_seconds for part in fragments) + finalize_seconds,
        upload_seconds=max(part.timings.upload_seconds for part in fragments) + time.monotonic() - started,
        bytes_written=sum(entry.size for entry in manifest.files),
        upload_max_concurrency=fragments[0].timings.upload_max_concurrency,
    )


def write_export_generation_config(
    work_dir: str, source_model: str | None, tokenizer: GenerationConfigTokenizer, chat_template: str | None
) -> None:
    """Write ``generation_config.json``, preserving explicit values from the source model's generation config."""
    source_config = None
    if source_model:
        source_path = cached_file(source_model, GENERATION_CONFIG_NAME, _raise_exceptions_for_missing_entries=False)
        if source_path is not None:
            source_config = json.loads(Path(source_path).read_text())
    config = export_generation_config(tokenizer, chat_template=chat_template, explicit=source_config)
    write_generation_config(work_dir, config)
    logger.info(f"Wrote {GENERATION_CONFIG_NAME} to {work_dir}: {config}")


def verify_hf_model_export(export_path: str) -> None:
    """Reject an HF export unless its safetensors weights are all present."""
    local_export = not io.is_cloud_path(export_path)
    if local_export:
        export_root = Path(export_path)
        export_files = {path.name for path in export_root.iterdir()} if export_root.is_dir() else set()
    else:
        try:
            export_files = {Path(path).name for path in io.list_dir(export_path)}
        except FileNotFoundError:
            export_files = set()

    index_path = join_resource_path(export_path, HF_WEIGHT_INDEX_FILENAME)
    if HF_WEIGHT_INDEX_FILENAME not in export_files:
        if HF_WEIGHT_FILENAME in export_files:
            return
        raise RuntimeError(f"HF export has no safetensors weights at {export_path}")

    try:
        source_context = Path(index_path).open() if local_export else io.open_file(index_path, "r")
        with source_context as source:
            index = json.load(source)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"HF export has an unreadable safetensors index at {index_path}: {error}") from error

    if not isinstance(index, dict):
        raise RuntimeError(f"HF export safetensors index must be a JSON object at {index_path}")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise RuntimeError(f"HF export safetensors weight_map must be a JSON object at {index_path}")
    if not weight_map:
        raise RuntimeError(f"HF export has an empty safetensors weight map at {index_path}")

    shard_values = list(weight_map.values())
    invalid_shards = [shard for shard in shard_values if not isinstance(shard, str) or Path(shard).name != shard]
    if invalid_shards:
        raise RuntimeError(f"HF export index contains invalid safetensors shard paths: {invalid_shards}")
    shards = sorted(set(shard_values))
    missing_shards = [shard for shard in shards if shard not in export_files]
    if missing_shards:
        raise RuntimeError(
            f"HF export is missing {len(missing_shards)} referenced safetensors shard(s): {missing_shards[:5]}"
        )


def verify_completed_hf_model_export(export_path: str) -> None:
    """Verify completion markers and each indexed shard header before reuse."""
    manifest_path = join_resource_path(export_path, MODEL_MANIFEST_FILENAME)
    index_path = join_resource_path(export_path, HF_WEIGHT_INDEX_FILENAME)
    if not io.exists(manifest_path) or not io.exists(index_path):
        raise RuntimeError(f"HF export lacks completion markers at {export_path}")
    verify_hf_model_export(export_path)
    with io.open_file(manifest_path, "r") as source:
        manifest = ModelManifest.from_mapping(json.load(source), manifest_path)
    with io.open_file(index_path, "rb") as source:
        index_bytes = source.read()
    weight_map = json.loads(index_bytes)["weight_map"]
    manifest_files = {entry.path: entry.size for entry in manifest.files}
    if missing := {
        path for path in manifest_files if not io.exists(join_resource_path(export_path, path))
    }:
        raise RuntimeError(f"HF export is missing manifest files at {export_path}: {sorted(missing)[:5]}")
    shards = set(weight_map.values())
    if not shards.issubset(manifest_files):
        raise RuntimeError(f"HF export manifest omits indexed shards at {export_path}")
    if HF_WEIGHT_INDEX_FILENAME not in manifest_files:
        raise RuntimeError(f"HF export manifest omits its index at {export_path}")
    shard_headers = {}
    for shard in sorted(shards):
        with io.open_file(join_resource_path(export_path, shard), "rb") as source:
            _header, keys = read_safetensors_header(source, shard)
            source.seek(0, 2)
            size = source.tell()
        if size != manifest_files[shard]:
            raise RuntimeError(f"HF export shard size differs from manifest at {export_path}: {shard}")
        shard_headers[shard] = (size, keys)
    build_safetensors_weight_index(shard_headers, export_path, existing=index_bytes)


def has_completed_hf_model_export(export_path: str) -> bool:
    """Return whether a published export can be reused without conversion."""
    if not io.exists(join_resource_path(export_path, MODEL_MANIFEST_FILENAME)):
        return False
    if not io.exists(join_resource_path(export_path, HF_WEIGHT_INDEX_FILENAME)):
        return False
    try:
        verify_completed_hf_model_export(export_path)
    except (RuntimeError, ValueError) as error:
        logger.warning(f"HF export at {export_path} is not reusable: {error}")
        return False
    return True


def _upload_hf_model_directory(local_path: str, cloud_path: str, *, timings: HfExportTiming | None = None) -> None:
    verify_hf_model_export(local_path)

    source_root = Path(local_path)
    files = sorted(path for path in source_root.rglob("*") if path.is_file())
    index_files = [path for path in files if path.relative_to(source_root).as_posix() == HF_WEIGHT_INDEX_FILENAME]
    manifest_files = [path for path in files if path.relative_to(source_root).as_posix() == MODEL_MANIFEST_FILENAME]
    weight_files = [path for path in files if path.suffix == ".safetensors"]
    other_files = [
        path for path in files if path not in weight_files and path not in index_files and path not in manifest_files
    ]

    def publish_file(path: Path) -> None:
        relative_path = path.relative_to(source_root).as_posix()
        destination_uri = join_resource_path(cloud_path, relative_path)
        if timings is not None and timings.upload_max_concurrency is not None and path.suffix == ".safetensors":
            io.upload_file(str(path), destination_uri, max_concurrency=timings.upload_max_concurrency)
        else:
            io.upload_file(str(path), destination_uri)

    upload_started = time.monotonic()
    for shard_index, path in enumerate(weight_files, start=1):
        relative_path = path.relative_to(source_root).as_posix()
        size = path.stat().st_size
        logger.info(f"Publishing HF weight shard {shard_index}/{len(weight_files)}: {relative_path} ({size} bytes)")
        started = time.monotonic()
        publish_file(path)
        logger.info(
            f"Published HF weight shard {shard_index}/{len(weight_files)}: {relative_path} "
            f"({size} bytes in {time.monotonic() - started:.1f}s)"
        )
    for path in [*other_files, *index_files, *manifest_files]:
        publish_file(path)
    if timings is not None:
        timings.upload_seconds = time.monotonic() - upload_started

    logger.info(f"Published HF model directory to {cloud_path}")


def _remove_completion_markers(output_path: str) -> None:
    for filename in (HF_WEIGHT_INDEX_FILENAME, MODEL_MANIFEST_FILENAME):
        path = join_resource_path(output_path, filename)
        if io.exists(path):
            io.remove(path)
            logger.info(f"Removed HF export completion marker: {path}")


@contextmanager
def local_hf_model_dir(output_path: str, *, timings: HfExportTiming | None = None):
    """Invalidate the prior index and yield a local directory for the completed export."""
    _remove_completion_markers(output_path)

    try:
        with io.local_output_dir(output_path, partial(_upload_hf_model_directory, timings=timings)) as work_dir:
            yield work_dir
            started = time.monotonic()
            normalize_fast_tokenizer_metadata(Path(work_dir))
            manifest = write_local_model_manifest(work_dir)
            if timings is not None:
                timings.index_and_config_seconds += time.monotonic() - started
                timings.bytes_written = sum(entry.size for entry in manifest.files)
    except BaseException as export_error:
        try:
            _remove_completion_markers(output_path)
        except Exception as cleanup_error:
            raise ExceptionGroup(
                f"HF export failed and its completion markers could not be removed: {output_path}",
                [export_error, cleanup_error],
            ) from export_error
        raise
