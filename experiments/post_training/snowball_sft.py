# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball chat SFT presets for four-node OpenThoughts and the 32-node mixtures."""

import hashlib
import json
import math
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import yaml
from fray.types import ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text.datasets import LmDataConfig
from levanter.grug._moe.common import MoEExpertMlpPspecs
from levanter.main.train_lm import TrainLmConfig
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.lazy import OUT, StepContext, apply
from marin.training.training import TrainLmOnPodConfig
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.sft_mixes import SERIALIZED_CHAT_FORMAT, SFT_MIX_TOKENIZER, V10_1
from experiments.post_training.snowball_sft_optimizer import SnowballSftMuonHConfig
from experiments.sft.launcher import DatasetSpec, HFModel, PreparedData, PreparedModel, SFTPreset, SFTSpec, main
from experiments.sft.prepare_checkpoint import AnchorRowInit, CheckpointDir, prepare_checkpoint_step

HF_MODEL = "open-athena/snowball-67b-a2b-base-262k-qk175-skew8"
HF_REVISION = "058ecaf27b9e4f37219df221a51e7d490d58ec3d"
DATASET_REVISION = "45fb28fcc38d352133cb28a1c8a43a2f14fea97b"
OPENTHOUGHTS_NODES = 4


def snowball_resources(nodes: int) -> ResourceConfig:
    """Allocate eight H100s per Snowball training node."""
    return ResourceConfig.with_gpu("H100", count=8, cpu=32, ram="512g", disk="256g", replicas=nodes, preemptible=False)


def snowball_mesh(nodes: int) -> MeshConfig:
    """Shard sequence positions across nodes and experts within each node."""
    return MeshConfig(
        axes={"data": 1, "replica": 1, "model": 1, "expert": -1},
        dcn_axes={"context": nodes},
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
# 360 updates match the SFT exposure of long-loop round 4 (Exp4 in #11337): 360 x 256 x 262,144
# = 24.16B positions, about 17 h at that run's 172 s/update. The deadline leaves room for startup and the HF export.
V10_1_262K_32NODE = SFTPreset(
    "v10-1-262k-32node",
    replace(
        MIXTURE_SPEC,
        name="checkpoints/snowball/v10-1-262k-32node",
        version="2026.12.01",
        model=replace(MIXTURE_SPEC.model, task_timeout_seconds=86_400),
        prepared_data=V10_1,
        num_train_steps=360,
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

# Experiment 7 trains one epoch of V10.1 with the controls Experiment 6's SFT (long-loop round 6,
# SFT157 in #11337) ran with. One epoch at batch 256 and 262,144 positions is 1,680 updates.
EXP7_UPDATES = 1680
# Each chat control token's LM-head row starts from an ordinary token's row.
EXP7_ANCHORS = {128006: 3560, 128007: 1984, 128002: 1781, 128003: 4320, 128005: 5507, 128011: 842, 128009: 128001}
_EXP6_INITIALIZER = "s3://marin-us-east-08a/marin/users/benfeuer/long-loop-exp3/evidence/initializer-hf/2026.11.15.39"
EXP7_INITIALIZER = prepare_checkpoint_step(
    name="checkpoints/snowball/exp7-initializer",
    version="2026.12.04",
    source=CheckpointDir(_EXP6_INITIALIZER),
    token_renames={},
    row_init=AnchorRowInit(EXP7_ANCHORS),
)


@dataclass(frozen=True)
class _Exp7Model(PreparedModel):
    """The seeded initializer on the mix tokenizer, with Experiment 6's loss and optimizer-memory settings."""

    def tokenizer_cache_key(self) -> str:
        return SFT_MIX_TOKENIZER

    def resolve_tokenizer(self, ctx: StepContext) -> str:
        return SFT_MIX_TOKENIZER

    def build_train_config(
        self,
        ctx: StepContext,
        spec: SFTSpec,
        data_config: LmDataConfig,
        resources: ResourceConfig,
        num_train_steps: int,
    ) -> TrainLmOnPodConfig:
        pod = super().build_train_config(ctx, spec, data_config, resources, num_train_steps)
        train = pod.train_config
        assert isinstance(train, TrainLmConfig)
        return replace(
            pod,
            train_config=replace(
                train,
                z_loss_weight=1e-4,
                # Weight each accumulated microbatch by its loss-weighted token count.
                token_weighted_accumulation=True,
                # Keep optimizer state in pinned host memory between steps.
                trainer=replace(train.trainer, offload_opt_state=True),
            ),
        )


EXP7_SPEC = replace(
    MIXTURE_SPEC,
    name="checkpoints/snowball/exp7-262k-32node",
    version="2026.12.04",
    model=_Exp7Model(
        EXP7_INITIALIZER,
        model=SnowballConfig(
            max_seq_len=MIXTURE_SEQ_LEN,
            moe_capacity_factor=1.0,
            moe_implementation="ring_gather_combine",
            # Each node's eight GPUs carry both the sequence and the experts.
            expert_weight_sharding=MoEExpertMlpPspecs(expert=("expert", "context"), hidden=("data",)),
        ),
        eos_token_ids=_BASE_MODEL.eos_token_ids,
    ),
    prepared_data=V10_1,
    # Experiment 6 cooled down over the last 15% of its wall-clock budget; this is the last 15% of updates.
    optimizer=SnowballSftMuonHConfig(
        learning_rate=5e-5,
        adam_lr=1.153846153846154e-5,
        beta1=0.9062,
        beta2=0.95,
        epsilon=3.8339433005718795e-15,
        weight_decay=0.1,
        warmup=30,
        decay=0.15,
        min_lr_ratio=0.1,
        lr_schedule="linear",
        global_gradient_clip=1.0,
        special_token_ids=tuple(EXP7_ANCHORS),
        special_token_multiplier=math.sqrt(32),
    ),
    mesh=MeshConfig(
        axes={"context": 8, "expert": 1, "model": 1, "replica": 1},
        dcn_axes={"replica_dcn": 1, "data": -1},
        compute_mapping={},
        param_mapping={"embed": "data"},
        shared_mapping={},
    ),
    checkpointer=CheckpointerConfig(save_interval=timedelta(hours=2), keep=None, keep_last_temporary_checkpoints=3),
    num_train_steps=EXP7_UPDATES,
    hf_save_dtype="bfloat16",
    wandb_project="marin-long-loop",
)
EXP7_262K_32NODE = SFTPreset(
    "exp7-262k-32node", EXP7_SPEC, replace(MIXTURE_RESOURCES, disk="512GB", target_cluster="cw-rno2a", regions=())
)
# Scratch smoke: Experiment 7's configuration at 4 nodes and 2 updates. The batch stays at 256 because the
# V10.1 mixture's stage boundaries must fall on its 64,000-sequence blocks.
EXP7_SMOKE_NODES = 4
EXP7_SMOKE_4NODE = SFTPreset(
    "exp7-smoke-262k-4node",
    replace(
        EXP7_SPEC,
        name="checkpoints/snowball/exp7-smoke-262k-4node",
        version="2026.12.04.1",
        num_train_steps=2,
    ),
    replace(EXP7_262K_32NODE.resources, replicas=EXP7_SMOKE_NODES),
)
SNOWBALL_SFT = (
    OPENTHOUGHTS_32K_4NODE,
    MIXTURE_262K_32NODE,
    V10_1_262K_32NODE,
    EXP7_262K_32NODE,
    EXP7_SMOKE_4NODE,
    VLLM_PARITY_32K_4NODE,
)


if __name__ == "__main__":
    main(SNOWBALL_SFT)
