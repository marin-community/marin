# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Request, shard naming, and completion metadata for Hero exports."""

import re
from dataclasses import asdict
from datetime import UTC, datetime
from enum import StrEnum

from levanter.compat.hf_export import HFShardRecord, HFShardResume, write_export_json
from levanter.compat.hf_generation_config import GENERATION_CONFIG_FILENAME, GenerationConfigDict
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.model import GrugModelConfig
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from vendor.skyrl.marinskyrl.resource_locator import validate_export_source_revision

MANIFEST_FILENAME = "export-manifest.json"
REQUEST_FILENAME = "export-request.json"
INDEX_FILENAME = "model.safetensors.index.json"
EXPORT_VERSION = 4
EXECUTION_CONFIG_KEYS = frozenset(
    {
        "read_host_budget_bytes",
        "request_concurrency",
        "export_host_budget_bytes",
        "max_concurrent_shards",
        "expert_axis_size",
        "replica_axis_size",
    }
)
# Model fields added after exports were pinned that do not change the exported weights or HF config. Export
# identity omits them, so exports pinned before a field existed stay valid. Older fields that only affect
# training, such as `capacity_factor`, stay in the identity.
POST_PIN_MODEL_KEYS = frozenset({"shadow_experts", "overflow_rounds"})
EXPERT_BANK = re.compile(r"^(.*\.mlp\.experts)\.(gate_proj|up_proj|down_proj)\.weight$")


class ExportImplementation(StrEnum):
    """Which executor writes the export; recorded in the request and completion metadata."""

    DEVICE = "device"
    CPU = "cpu"


def export_identity(config: dict) -> dict:
    """An encoded export configuration without the model fields added after exports were pinned."""
    model = {key: value for key, value in config["model"].items() if key not in POST_PIN_MODEL_KEYS}
    identity = {**config, "model": model}
    if not identity.get("stored_router_bias"):
        identity.pop("stored_router_bias", None)
    return identity


def artifact_config(config: dict) -> dict:
    """Keep output-defining inputs in an encoded export configuration."""
    return {key: value for key, value in export_identity(config).items() if key not in EXECUTION_CONFIG_KEYS}


def execution_config(config: dict) -> dict:
    """Extract resource and concurrency settings for completion metadata."""
    return {key: value for key, value in config.items() if key in EXECUTION_CONFIG_KEYS}


def bf16_hf_config(model: GrugModelConfig) -> dict:
    config = model.to_hf_config(model.vocab_size).to_dict()
    config["dtype"] = "bfloat16"
    return config


def split_expert_names(name: str, num_experts: int) -> tuple[str, ...]:
    match = EXPERT_BANK.fullmatch(name)
    if match is None:
        return (name,)
    return tuple(f"{match[1]}.{i}.{match[2]}.weight" for i in range(num_experts))


def export_request(implementation: ExportImplementation, config: dict, hf_config: dict) -> dict:
    """Build the pinned request whose digest defines the export identity.

    The configuration embeds the generation config the export writes; it must
    carry the base model's end-of-turn stop ids. vLLM reads them from
    ``generation_config.json`` and stops the turn there, so an export without
    them decodes past the turn end.
    """
    generation_config: GenerationConfigDict | None = config.get("generation_config")
    ids = generation_config.get("eos_token_id") if isinstance(generation_config, dict) else None
    vocab_size = hf_config["vocab_size"]
    in_vocab = (
        isinstance(ids, list)
        and bool(ids)
        and all(
            isinstance(token_id, int) and not isinstance(token_id, bool) and 0 <= token_id < vocab_size
            for token_id in ids
        )
    )
    if not in_vocab:
        raise ValueError(
            f"Export generation config must pin eos_token_id ids within [0, {vocab_size}): {generation_config}"
        )
    return {
        "export_version": EXPORT_VERSION,
        "implementation": implementation,
        "config": config,
        "hf_config": hf_config,
    }


def prepare_export(destination: str, request: dict) -> HFShardResume:
    """Write or verify the artifact request, rejecting completed or unrelated output."""
    validate_export_source_revision(request["config"]["source_revision"])
    root = StoragePath(destination)
    if (root / MANIFEST_FILENAME).exists():
        raise FileExistsError(f"Export already complete: {root}")
    if not (root / REQUEST_FILENAME).exists() and root.exists() and root.ls():
        raise FileExistsError(f"Export requires a fresh destination: {root}")
    write_export_json(root / REQUEST_FILENAME, request)
    return HFShardResume(root, digest(request))


def write_export_metadata(
    resume: HFShardResume, request: dict, records: list[HFShardRecord], payload_size: int, execution: dict
) -> None:
    """Commit the config, generation config and index, then publish the completion manifest last."""
    write_export_json(resume.root / "config.json", request["hf_config"])
    write_export_json(
        resume.root / INDEX_FILENAME,
        {
            "metadata": {"total_size": payload_size},
            "weight_map": {name: record.filename for record in records for name in record.tensor_names},
        },
    )
    write_export_json(resume.root / GENERATION_CONFIG_FILENAME, request["config"]["generation_config"])
    write_export_json(
        resume.root / MANIFEST_FILENAME,
        {
            "export_id": resume.export_id,
            "created_at": datetime.now(UTC).isoformat(),
            "request": request,
            "shards": [asdict(record) for record in records],
            **execution,
        },
    )
