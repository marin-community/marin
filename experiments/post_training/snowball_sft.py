# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball chat SFT presets for four-node OpenThoughts, the 32-node mixtures, and the packed 16-node run."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import yaml
from fray.types import ResourceConfig
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import OUT, ArtifactStep, apply
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.grug.moe.optimizer import GrugMoeMuonHConfig, ParameterGrouping
from experiments.post_training.sft_mixes import SERIALIZED_CHAT_FORMAT, SFT_MIX_TOKENIZER, V10_1, V10_1_SEQUENCES
from experiments.sft.launcher import (
    LLAMA3_CHAT_EOS_TOKEN_IDS,
    DatasetSpec,
    HFModel,
    PreparedData,
    SFTPreset,
    SFTSpec,
    main,
)

HF_MODEL = "open-athena/snowball-67b-a2b-base-262k-qk175-skew8"
HF_REVISION = "058ecaf27b9e4f37219df221a51e7d490d58ec3d"
DATASET_REVISION = "45fb28fcc38d352133cb28a1c8a43a2f14fea97b"
OPENTHOUGHTS_NODES = 4
# One H100 per device, eight per node; the local-expert mesh keeps its context axis inside a node.
DEVICES_PER_NODE = 8


def snowball_resources(nodes: int) -> ResourceConfig:
    """Allocate eight H100s per Snowball training node."""
    return ResourceConfig.with_gpu(
        "H100",
        count=DEVICES_PER_NODE,
        cpu=32,
        ram="512g",
        disk="256g",
        replicas=nodes,
        preemptible=False,
    )


def snowball_mesh(nodes: int) -> MeshConfig:
    """Shard sequence positions across nodes and experts within each node."""
    return MeshConfig(
        axes={"data": 1, "replica": 1, "model": 1, "expert": -1},
        dcn_axes={"context": nodes},
        compute_mapping={"batch": ["replica_dcn", "data", "expert"], "position": "context", "vocab": "model"},
    )


def snowball_local_expert_mesh(nodes: int) -> MeshConfig:
    """Keep experts local (strictly dropless) with intra-node context on every device and data across nodes."""
    return MeshConfig(
        axes={"context": DEVICES_PER_NODE, "replica": 1, "model": 1, "expert": 1},
        dcn_axes={"data": nodes},
        compute_mapping={"batch": ["replica_dcn", "data", "expert"], "position": "context", "vocab": "model"},
    )


_BASE_MODEL = HFModel(
    model_ref=f"{HF_MODEL}@{HF_REVISION}",
    # Keep the lossy capacity these presets were smoke-tested at; dropless grows each expert shard's dispatch
    # buffer to every assignment and needs an H100 smoke run first.
    model=SnowballConfig(moe_capacity_factor=1.0),
    eos_token_ids=(128001, 128009),
)

OPENTHOUGHTS_SPEC = SFTSpec(
    name="checkpoints/snowball-openthoughts-agent-sft",
    version="2026.11.19.1",
    model=_BASE_MODEL,
    chat_template=MARIN_CHAT_TEMPLATE,
    datasets=[
        DatasetSpec(
            slug="openthoughts-agent",
            hf_dataset_id="open-thoughts/OpenThoughts-Agent-SFT-100K",
            revision=DATASET_REVISION,
            adapter_kwargs={"conversation_column": "conversations"},
            weight=1.0,
        )
    ],
    optimizer=AdamConfig(
        learning_rate=5e-5,
        beta1=0.9,
        beta2=0.95,
        epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_schedule="cosine",
        warmup=0.0,
    ),
    mesh=snowball_mesh(OPENTHOUGHTS_NODES),
    seq_len=32768,
    pack=1,
    batch_size=8,
    num_train_steps=10,
    wandb_project="snowball-sft",
)
OPENTHOUGHTS_32K_4NODE = SFTPreset("openthoughts-32k-4node", OPENTHOUGHTS_SPEC, snowball_resources(OPENTHOUGHTS_NODES))

MIXTURE_NODES = 32
MIXTURE_RESOURCES = replace(
    snowball_resources(MIXTURE_NODES),
    cpu=64,
    ram="1500GB",
    disk="500GB",
    regions=("US-EAST-02A",),
    target_cluster="cw-us-east-02a",
)
MIXTURE_SEQ_LEN = 262_144
MIXTURE_BATCH_SIZE = 256

# The mixture uses the component and weight schedule from Snowball SFT Experiment 2.
_MIXTURE_NAME = "mixture-262k-32node"
_MANIFEST = f"{_MIXTURE_NAME}-data.json"
_MANIFEST_SHA256 = "cba9684f56fcaa686ee4d1832701ef20ebf343aeb0cf9a8963a85cc7bb535c0b"
_SFT_PACK = 256


def _publish_data_manifest(*, output: str, sha256: str) -> None:
    sources = Path(__file__).with_name("snowball_sft_data")
    data = yaml.safe_load((sources / "sft-data.yaml").read_text())["data"]
    data["components"] = json.loads((sources / "sft-components.json").read_text())
    data["train_weights"] = json.loads((sources / "sft-train_weights.json").read_text())
    for name, component in data["components"].items():
        if name.startswith("sft/"):
            children = component["children"].values() if component["type"] == "concat" else (component,)
            for child in children:
                child["format"] = SERIALIZED_CHAT_FORMAT
                child["pack"] = _SFT_PACK
    contents = (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if hashlib.sha256(contents).hexdigest() != sha256:
        raise ValueError(f"{_MIXTURE_NAME} data manifest does not match its SHA-256 pin")
    directory = StoragePath(output)
    directory.mkdirs()
    (directory / _MANIFEST).write_bytes(contents)


_DATA = apply(
    f"documents/snowball/{_MIXTURE_NAME}",
    _publish_data_manifest,
    version="2026.11.19.1",
    output=OUT,
    sha256=_MANIFEST_SHA256,
)
MIXTURE_SPEC = replace(
    OPENTHOUGHTS_SPEC,
    name=f"checkpoints/snowball/{_MIXTURE_NAME}",
    version="2026.11.19.1",
    model=replace(_BASE_MODEL, tokenizer_path=SFT_MIX_TOKENIZER, task_timeout_seconds=72_000),
    datasets=(),
    prepared_data=PreparedData(_DATA, _MANIFEST, SFT_MIX_TOKENIZER),
    mesh=snowball_mesh(MIXTURE_NODES),
    seq_len=MIXTURE_SEQ_LEN,
    num_train_steps=204,
    batch_size=MIXTURE_BATCH_SIZE,
    hf_save_dtype="float32",
    per_device_parallelism=1,
    xla_flags=("--xla_gpu_shard_autotuning=false",),
)
MIXTURE_262K_32NODE = SFTPreset(_MIXTURE_NAME, MIXTURE_SPEC, MIXTURE_RESOURCES)
# 360 updates of 256 sequences, about 17 h at Exp4's 172 s/update. The deadline leaves room for
# startup and the HF export.
V10_1_262K_32NODE = SFTPreset(
    "v10-1-262k-32node",
    replace(
        MIXTURE_SPEC,
        name="checkpoints/snowball/v10-1-262k-32node",
        version="2026.12.01",
        model=replace(MIXTURE_SPEC.model, task_timeout_seconds=86_400),
        prepared_data=V10_1,
        num_train_steps=V10_1_SEQUENCES // MIXTURE_BATCH_SIZE,
    ),
    MIXTURE_RESOURCES,
)
VLLM_PARITY_SPEC = replace(
    OPENTHOUGHTS_SPEC,
    name="checkpoints/snowball-openthoughts-agent-sft-vllm-parity",
    model=replace(
        _BASE_MODEL,
        model=SnowballConfig(
            moe_capacity_factor=8.0,
            router_dot_fp32=True,
            fp32_activations=True,
            router_combine_fp32=True,
        ),
    ),
    field_dtype_overrides={"router_bias": "float32"},
)
VLLM_PARITY_32K_4NODE = SFTPreset("vllm-parity-32k-4node", VLLM_PARITY_SPEC, OPENTHOUGHTS_32K_4NODE.resources)

# Packed Snowball (CC BY-NC 4.0 non-commercial): 655 updates x 256 x 262,144 = 44.0B positions
# initialized from the 10/05 Snowball SFT (open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05) with
# Exp1 GrugMoeMuonHConfig on 128 H100 (16 nodes), 80/10/10 mix, no LM-head reseeding.
PACKED_SNOWBALL_NODES = 16
PACKED_SNOWBALL_RESOURCES = replace(
    snowball_resources(PACKED_SNOWBALL_NODES),
    cpu=64,
    ram="1500GB",
    disk="500GB",
)
_SNOWBALL_1005_MODEL = HFModel(
    model_ref="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05@ac60d9401820953943f5a56e06f36e13c86b12d6",
    model=SnowballConfig(moe_implementation="sonic", moe_capacity_factor=None),
    tokenizer_path=SFT_MIX_TOKENIZER,
    eos_token_ids=LLAMA3_CHAT_EOS_TOKEN_IDS,
)
# Built by experiments/sft_new_mix/build_packed_snowball_manifest.py in the marin-community/marin-logbooks
# repository at commit 698d61ca13. The builder stays in that research repository because it reads the
# research run's phase-3 decontamination ledger and its 1005 store manifests.
_PACKED_SNOWBALL_DATA = ArtifactStep.adopt(
    "documents/snowball/packed-snowball-v1",
    "2026.12.16.2",
    "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/manifest-v2",
    kind=Artifact,
    read_only=True,
)
# Exp1 trained the chat control tokens of the SFT tokenizer (role, message, think, answer, tool, end, eot)
# at sqrt(32) times the base learning rate.
_EXP1_TOKEN_LR_MULTIPLIERS = dict.fromkeys((128006, 128007, 128002, 128003, 128005, 128011, 128009), math.sqrt(32))
_EXP1_MUONH = GrugMoeMuonHConfig(
    learning_rate=5e-5,
    adam_lr=5e-5,
    momentum=0.95,
    nesterov=True,
    backend_steps=5,
    beta1=0.9062,
    beta2=0.95,
    epsilon=3.8339433005718795e-15,
    muon_epsilon=1e-8,
    weight_decay=0.0,
    max_grad_norm=None,
    coefficient_type="quintic",
    use_syrk=False,
    lr_schedule="constant",
    warmup=0.0,
    min_lr_ratio=1.0,
    parameter_grouping=ParameterGrouping.EXP1_HISTORICAL,
)
_PACKED_PROD_XLA_FLAGS = (
    "--xla_gpu_shard_autotuning=true",
    "--xla_gpu_enable_command_buffer=",
    "--xla_gpu_executable_terminate_timeout=300",
    "--xla_gpu_enable_latency_hiding_scheduler=true",
    "--xla_gpu_experimental_parallel_collective_overlap_limit=4",
    "--xla_gpu_memory_limit_slop_factor=85",
)
_PACKED_PROD_ENV_VARS = (
    ("NCCL_ALGO", "NVLS,Ring"),
    ("NCCL_NVLS_ENABLE", "1"),
)
PACKED_SNOWBALL_SPEC = replace(
    MIXTURE_SPEC,
    name="checkpoints/snowball/packed-snowball-262k-16node",
    version="2026.12.17.2",
    model=_SNOWBALL_1005_MODEL,
    optimizer=_EXP1_MUONH,
    prepared_data=PreparedData(_PACKED_SNOWBALL_DATA, "data.json", SFT_MIX_TOKENIZER),
    mesh=snowball_local_expert_mesh(PACKED_SNOWBALL_NODES),
    num_train_steps=655,
    mp="p=bfloat16,c=bfloat16,o=bfloat16",
    hf_save_dtype="bfloat16",
    per_device_parallelism=2,
    z_loss_weight=1e-4,
    token_weighted_accumulation=True,
    token_lr_multipliers=_EXP1_TOKEN_LR_MULTIPLIERS,
    env_vars=_PACKED_PROD_ENV_VARS,
    xla_flags=_PACKED_PROD_XLA_FLAGS,
    wandb_project="snowball-sft-scaling",
)
PACKED_SNOWBALL_262K_16NODE = SFTPreset("packed-snowball-262k-16node", PACKED_SNOWBALL_SPEC, PACKED_SNOWBALL_RESOURCES)
SNOWBALL_SFT = (
    OPENTHOUGHTS_32K_4NODE,
    MIXTURE_262K_32NODE,
    V10_1_262K_32NODE,
    VLLM_PARITY_32K_4NODE,
    PACKED_SNOWBALL_262K_16NODE,
)


if __name__ == "__main__":
    main(SNOWBALL_SFT)
