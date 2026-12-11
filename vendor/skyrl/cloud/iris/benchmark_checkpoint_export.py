"""Benchmark policy-only exports of one saved H100 checkpoint."""

import argparse
import hashlib
import json
import posixpath
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from cloud.iris.export_hf_checkpoint import (
    _export_job_spec,
    _run_export,
    _training_export_request,
    build_command,
    checkpoint_export_launch_config,
)
from cloud.iris.launch_config import load_launch_config
from marinskyrl.checkpoint_paths import policy_export_path
from marinskyrl.model_files import MODEL_MANIFEST_FILENAME
from marinskyrl.model_manifest import (
    HF_WEIGHT_INDEX_FILENAME,
    SAFETENSORS_LENGTH_PREFIX_BYTES,
    ModelManifest,
    build_safetensors_weight_index,
    read_safetensors_header,
)
from marinskyrl.resource_locator import join_resource_path
from omegaconf import DictConfig, OmegaConf
from rigging.filesystem.conditional_object import conditional_object
from skyrl_train.hf_export_schema import TRAINER_STATE_FILENAME
from skyrl_train.hf_model_io import EXPORT_TIMINGS_FILENAME, HfExportOptions
from skyrl_train.io import io

_READ_BYTES = 8 * 1024 * 1024
_CONFIG_FILES = ("config.json", "generation_config.json")
_WRITERS = {
    "parallel": HfExportOptions(parallel_writers=True),
    "stream": HfExportOptions(stream_weights=True),
    "parallel-multipart": HfExportOptions(parallel_writers=True, upload_max_concurrency=16),
    "parallel-stream": HfExportOptions(parallel_writers=True, stream_weights=True),
}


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


def load_benchmark_training(path: str) -> DictConfig:
    """Load a standalone launch document or the trainer's resolved config receipt."""
    document = OmegaConf.create(io.read_bytes(path).decode())
    with tempfile.TemporaryDirectory() as temporary:
        local_training_path = Path(temporary) / "training.yaml"
        OmegaConf.save(document.get("config", document), local_training_path)
        return load_launch_config(local_training_path)


def run_benchmark(
    training_path: str,
    step: int,
    output_root: str,
    job_name: str,
    upload_concurrencies: list[int],
    writers: list[str],
    model_source_uri: str | None = None,
    model_source_identity: str | None = None,
) -> None:
    training = load_benchmark_training(training_path)
    request = _training_export_request(training, step)
    if model_source_uri is not None:
        request = replace(
            request,
            model_path=model_source_uri,
            model_source_uri=model_source_uri,
            model_source_identity=model_source_identity,
        )
    spec = _export_job_spec(training, request)
    if spec.gpu_variant != "H100":
        raise ValueError("Use an H100 training launch for this benchmark")
    if not output_root.startswith("s3://") or io.exists(output_root):
        raise ValueError("Choose a fresh S3 output root for the benchmark")
    if not io.exists(join_resource_path(request.checkpoint_path, TRAINER_STATE_FILENAME)):
        raise ValueError(f"Checkpoint is not committed: {request.checkpoint_path}")
    claim = join_resource_path(output_root, "benchmark-claim")
    conditional_object(claim).write(request.checkpoint_path.encode(), expected_version=None)
    reference = None
    variants = [
        ("baseline", HfExportOptions()),
        *(
            (f"multipart-{concurrency}", HfExportOptions(upload_max_concurrency=concurrency))
            for concurrency in upload_concurrencies
        ),
        *((writer, _WRITERS[writer]) for writer in writers),
    ]
    rejected = []
    for name, options in variants:
        root = join_resource_path(output_root, name)
        variant_request = replace(request, export_path=join_resource_path(root, "exports"), hf_hub_repo_id=None)
        variant_spec = replace(spec, request=variant_request, job_name=f"{job_name}-{name}")
        config = checkpoint_export_launch_config(training, variant_request, variant_spec)
        config.artifacts.attempts_root = join_resource_path(root, "attempts")
        config.artifacts.resolved_config_uri = join_resource_path(root, "resolved.yaml")
        config.artifacts.terminal_manifest_uri = join_resource_path(root, "terminal.json")
        config.ray.rendezvous_dir = join_resource_path(root, "ray-rendezvous")
        config.skyrl.checkpoint_export.update(asdict(options))
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "export.yaml"
            OmegaConf.save(config, config_path, resolve=True)
            variant_spec = replace(variant_spec, launch_config_path=str(config_path))
            _run_export(variant_spec, build_command(variant_spec))
        policy = policy_export_path(variant_request.export_path, step)
        timing_path = join_resource_path(posixpath.dirname(policy), EXPORT_TIMINGS_FILENAME)
        with io.open_file(timing_path) as source:
            timings = {"variant": name, **json.load(source)}
        if name == "baseline":
            reference = export_digests(policy)
            timings["tensors_verified"] = len(reference.tensors)
        else:
            assert reference is not None
            try:
                timings["tensors_verified"] = _verify_digests(reference, export_digests(policy))
            except ValueError as error:
                timings["parity_error"] = str(error)
                rejected.append(name)
        print(json.dumps(timings), flush=True)
    if rejected:
        raise ValueError(f"Export variants failed byte parity: {', '.join(rejected)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("verify", help="Compare two completed HF exports")
    verify.add_argument("baseline", help="HF policy directory from the baseline export")
    verify.add_argument("candidate", help="HF policy directory from the candidate export")
    run = commands.add_parser("run", help="Export a fixed checkpoint using the saved launch geometry")
    run.add_argument("--launch-config", required=True, help="Saved training launch config path or URI")
    run.add_argument("--step", required=True, type=int)
    run.add_argument("--output-root", required=True)
    run.add_argument("--job-name", required=True)
    run.add_argument("--model-source-uri", help="Use an immutable object-store mirror of the input model")
    run.add_argument("--model-source-identity", help="Manifest identity of the input model mirror")
    run.add_argument("--upload-concurrency", action="append", type=int, default=[])
    run.add_argument("--writer", action="append", choices=tuple(_WRITERS), default=[])
    args = parser.parse_args()
    if args.action == "verify":
        count = verify_export(args.baseline, args.candidate)
        print(json.dumps({"tensors_verified": count, "configs_verified": _CONFIG_FILES}))
    else:
        if any(value < 1 for value in args.upload_concurrency):
            parser.error("--upload-concurrency must be positive")
        if len(set(args.upload_concurrency)) != len(args.upload_concurrency):
            parser.error("--upload-concurrency values must be unique")
        if len(set(args.writer)) != len(args.writer):
            parser.error("--writer values must be unique")
        if bool(args.model_source_uri) != bool(args.model_source_identity):
            parser.error("--model-source-uri and --model-source-identity must be supplied together")
        run_benchmark(
            args.launch_config,
            args.step,
            args.output_root,
            args.job_name,
            args.upload_concurrency,
            args.writer,
            model_source_uri=args.model_source_uri,
            model_source_identity=args.model_source_identity,
        )


if __name__ == "__main__":
    main()
