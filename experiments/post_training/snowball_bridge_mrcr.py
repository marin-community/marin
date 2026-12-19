# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowball SFT on the Bridge mixture with MRCR anti-recency pillars left out one at a time.

Five arms share the base model, the 199 Bridge stores of 2026-12-08, the filtered Harrier replay and the
Mochi Bridge optimizer: a Bridge-only control, all three MRCR pillars, and each pair of pillars. Every MRCR
arm draws its pillars to 9.9% of the SFT sequences, keeping the active pillars' ratio from the Mochi Bridge
run, and each arm's mixture blocks hold replay at the control's 13.47%. Each arm trains the first 1,500
updates of its epoch at 64 sequences of 262,144 tokens.
"""

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import click
import draccus
from levanter.data.mixture import StopStrategy
from levanter.data.text.datasets import DatasetComponentBase, LmDataConfig
from levanter.models.snowball import SnowballConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, lower
from marin.execution.step_runner import StepRunner
from marin.processing.tokenize.final_turn_pack import FinalTurnCache
from marin.rl.skyrl import ArtifactHfModel
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.harrier_long_context_mix import harrier_long_context_data_config
from experiments.grug.moe_hero_ep.launch_hero_sft import (
    REPLAY_COMPONENT_PREFIX,
    SFT_TOKENIZER,
    SftMixturePlan,
    SftStore,
    load_sft_stores,
    one_epoch_weight_stages,
    sft_components,
)
from experiments.post_training.snowball_sft import (
    _EXP1_SPECIAL_TOKEN_IDS,
    _PACKED_PROD_ENV_VARS,
    _PACKED_PROD_XLA_FLAGS,
    HF_MODEL,
    HF_REVISION,
    MIXTURE_SEQ_LEN,
    MIXTURE_SPEC,
    PACKED_SNOWBALL_RESOURCES,
    snowball_local_expert_mesh,
)
from experiments.sft.launcher import LLAMA3_CHAT_EOS_TOKEN_IDS, HFModel, PreparedData, SFTPreset

STORES_MANIFEST = Path(__file__).with_name("snowball_bridge_stores_2026_12_08.json")
NODES = 8
BATCH_SIZE = 64
UPDATES = 1500
DECAY_UPDATES = 150
REPLAY_FRACTION = 0.1347
REPLAY_TOLERANCE = 0.001
VERSION = "2026.12.19"
_DATA_FILE = "data.json"
# Every output of this ablation, its rolling resume checkpoints and its compile cache live in 02a scratch.
CLUSTER = "cw-us-east-02a"
RUN_PREFIX = "s3://marin-us-east-02a/tmp/ttl=30d/task-1013"
SMOKE_PREFIX = "s3://marin-us-east-02a/tmp/ttl=7d/task-1013-smoke"
SCRATCH_PREFIX = "s3://marin-us-east-02a"
COMPILATION_CACHE = f"{RUN_PREFIX}/compilation-cache"

# Read-only handles on the published inputs, all in cw-us-east-02a.
HARRIER_REPLAY_FILTERED = ArtifactStep.adopt(
    "grug/moe-hero/harrier-replay-filtered",
    "2026.12.10",
    source="s3://marin-us-east-02a/marin/grug/moe-hero/harrier-replay-filtered/2026.12.10",
    read_only=True,
)
HARRIER_REPLAY_FILTERED_LENGTH_STATS = ArtifactStep.adopt(
    "grug/moe-hero/harrier-replay-filtered-length-stats",
    "2026.12.10",
    source="s3://marin-us-east-02a/marin/grug/moe-hero/harrier-replay-filtered-length-stats/2026.12.10",
    read_only=True,
)
PILLAR1_DENOVO = ArtifactStep.adopt(
    "sft/mrcr-anti-recency/pillar1-denovo",
    "2026.12.12",
    source="s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/pillar1-denovo/2026.12.12",
    kind=FinalTurnCache,
    read_only=True,
)
PILLAR2_REAL_TRACE = ArtifactStep.adopt(
    "sft/mrcr-anti-recency/30k/pillar2",
    "2026.12.08",
    source="s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/30k/pillar2/2026.12.08",
    kind=FinalTurnCache,
    read_only=True,
)
PILLAR3_ACC = ArtifactStep.adopt(
    "sft/mrcr-anti-recency/30k/pillar3",
    "2026.12.08",
    source="s3://marin-us-east-02a/marin/sft/mrcr-anti-recency/30k/pillar3/2026.12.08",
    kind=FinalTurnCache,
    read_only=True,
)


@dataclass(frozen=True)
class PillarPasses:
    """A final-turn cache read ``passes`` times over the epoch; ``packed_sequences`` is checked at build."""

    name: str
    cache: ArtifactStep[FinalTurnCache]
    passes: int
    packed_sequences: int

    @property
    def draws(self) -> int:
        return self.passes * self.packed_sequences


@dataclass(frozen=True)
class BridgeArm:
    """One arm: its pillars and the mixture blocks that hold replay at the control's share."""

    name: str
    pillars: tuple[PillarPasses, ...]
    block_size: int
    num_blocks: int


def _p1(passes: int) -> PillarPasses:
    return PillarPasses("pillar1-denovo", PILLAR1_DENOVO, passes, 130)


def _p2(passes: int) -> PillarPasses:
    return PillarPasses("pillar2-real-trace", PILLAR2_REAL_TRACE, passes, 2776)


def _p3(passes: int) -> PillarPasses:
    return PillarPasses("pillar3-acc", PILLAR3_ACC, passes, 1178)


# The Mochi Bridge run reads 91,148 pillar sequences per epoch (32 x 130, 22 x 2,776, 22 x 1,178). A pair keeps
# that total by scaling its two pillars' passes in their Mochi ratio, rounded to whole passes.
ARMS = (
    BridgeArm("control", (), block_size=64_000, num_blocks=15),
    BridgeArm("all3", (_p1(32), _p2(22), _p3(22)), block_size=62_656, num_blocks=17),
    BridgeArm("p1-p2", (_p1(45), _p2(31)), block_size=62_720, num_blocks=17),
    BridgeArm("p1-p3", (_p1(97), _p3(67)), block_size=62_656, num_blocks=17),
    BridgeArm("p2-p3", (_p2(23), _p3(23)), block_size=62_656, num_blocks=17),
)


def arm_plan(arm: BridgeArm, stores: Mapping[str, SftStore]) -> SftMixturePlan:
    """The arm's epoch plan; refuses a block grid whose replay share misses the control's."""
    if arm.block_size % BATCH_SIZE:
        raise ValueError(f"{arm.name}: block size {arm.block_size} is not a whole number of steps")
    sft_sequences = sum(store.packed_sequences for store in stores.values()) + sum(p.draws for p in arm.pillars)
    plan = SftMixturePlan(
        batch_size=BATCH_SIZE, block_size=arm.block_size, num_blocks=arm.num_blocks, sft_sequences=sft_sequences
    )
    if abs(plan.replay_fraction - REPLAY_FRACTION) > REPLAY_TOLERANCE:
        raise ValueError(f"{arm.name}: replay is {plan.replay_fraction:.4f}, expected {REPLAY_FRACTION}")
    if plan.steps < UPDATES:
        raise ValueError(f"{arm.name}: the epoch has {plan.steps} updates, fewer than {UPDATES}")
    return plan


def bridge_data_config(
    stores: Mapping[str, SftStore],
    plan: SftMixturePlan,
    pillars: Mapping[str, tuple[DatasetComponentBase, int]],
    replay: LmDataConfig,
) -> LmDataConfig:
    """The arm's SFT epoch over the stores and pillar caches, with replay filling each block."""
    components, sft_counts = sft_components(stores, plan)
    for name, (component, draws) in pillars.items():
        if name in components:
            raise ValueError(f"{name} collides with an SFT store component")
        if draws < plan.num_blocks:
            raise ValueError(f"{name} has {draws} draws, fewer than the {plan.num_blocks} mixture blocks")
        components[name] = component
        sft_counts[name] = draws
    if sum(sft_counts.values()) != plan.sft_sequences:
        raise ValueError(
            f"the plan counts {plan.sft_sequences} SFT sequences, the components {sum(sft_counts.values())}"
        )
    replay_stage = replay.train_weights[0][1] if isinstance(replay.train_weights, list) else replay.train_weights
    assert replay_stage is not None
    replay_weights = {}
    for name, weight in replay_stage.items():
        if weight > 0:
            components[REPLAY_COMPONENT_PREFIX + name] = replay.components[name]
            replay_weights[REPLAY_COMPONENT_PREFIX + name] = weight
    return LmDataConfig(
        tokenizer=SFT_TOKENIZER,
        cache_dir=None,
        components=components,
        train_weights=one_epoch_weight_stages(sft_counts, replay_weights, plan),
        auto_build_caches=False,
        shuffle=True,
        block_cross_document_attention=True,
        mixture_block_size=plan.block_size,
        stop_strategy=StopStrategy.RESTART_STRATEGY,
        mixture_start_step=0,
    )


@dataclass(frozen=True)
class _ArmDataWrite:
    output_path: str
    data: dict | None
    summary: dict


def _drop_unset_loss_weight_transforms(node: object) -> object:
    """Drop ``loss_weight_transform: None``, which draccus encodes but cannot decode back into a callable."""
    if isinstance(node, dict):
        return {
            key: _drop_unset_loss_weight_transforms(value)
            for key, value in node.items()
            if not (key == "loss_weight_transform" and value is None)
        }
    if isinstance(node, list):
        return [_drop_unset_loss_weight_transforms(value) for value in node]
    return node


def encode_data_config(data: LmDataConfig) -> dict:
    """The JSON form of ``data`` that ``PreparedData.load`` decodes."""
    encoded = _drop_unset_loss_weight_transforms(draccus.encode(data))
    assert isinstance(encoded, dict)
    return encoded


def _write_arm_data(config: _ArmDataWrite) -> None:
    if config.data is None:
        raise ValueError("the arm data config was built for a fingerprint, not a run")
    directory = StoragePath(config.output_path)
    directory.mkdirs()
    (directory / _DATA_FILE).write_text(json.dumps(config.data, sort_keys=True) + "\n")


def arm_data(arm: BridgeArm, output_prefix: str) -> ArtifactStep[Artifact]:
    """Publish the arm's ``LmDataConfig`` as ``data.json``, checking every pillar cache it reads."""
    stores = load_sft_stores(STORES_MANIFEST)
    plan = arm_plan(arm, stores)
    summary = {
        "arm": arm.name,
        "stores": {name: dataclasses.asdict(store) for name, store in sorted(stores.items())},
        "pillars": [(p.name, p.passes, p.packed_sequences) for p in arm.pillars],
        "block_size": plan.block_size,
        "num_blocks": plan.num_blocks,
        "batch_size": plan.batch_size,
    }

    def build_config(ctx: StepContext) -> _ArmDataWrite:
        if ctx.is_fingerprint:
            return _ArmDataWrite(output_path=ctx.output_path, data=None, summary=summary)
        pillars = {}
        for pillar in arm.pillars:
            cache = ctx.resolved(pillar.cache)
            if cache.tokenizer != SFT_TOKENIZER:
                raise ValueError(f"{pillar.name} uses tokenizer {cache.tokenizer}, expected {SFT_TOKENIZER}")
            if cache.packed_sequences != pillar.packed_sequences:
                raise ValueError(
                    f"{pillar.name} holds {cache.packed_sequences} sequences, not {pillar.packed_sequences}"
                )
            pillars[f"sft/final_turn/{pillar.name}"] = (cache.as_component(), pillar.draws)
        replay = harrier_long_context_data_config(
            ctx=ctx,
            start_step=0,
            max_seq_len=MIXTURE_SEQ_LEN,
            validation=[],
            stats_path=ctx.artifact_path(HARRIER_REPLAY_FILTERED_LENGTH_STATS),
            store=ctx.artifact_path(HARRIER_REPLAY_FILTERED),
        )
        data = encode_data_config(bridge_data_config(stores, plan, pillars, replay))
        return _ArmDataWrite(output_path=ctx.output_path, data=data, summary=summary)

    return ArtifactStep(
        name=f"documents/snowball/bridge-mrcr-{arm.name}",
        version=VERSION,
        artifact_type=Artifact,
        run=_write_arm_data,
        build_config=build_config,
        deps=(HARRIER_REPLAY_FILTERED, HARRIER_REPLAY_FILTERED_LENGTH_STATS, *(p.cache for p in arm.pillars)),
        output_path_prefix=output_prefix,
    )


# The Mochi Bridge optimizer: MuonH at 3.2905e-5 with 10x on the routed expert banks, Adam at the same rate,
# the Mochi pretraining heuristic's beta2 and epsilon, no warmup, and a linear decay to 10% over the last
# 150 updates. Mochi clips the whole gradient at 1.0 and scales the seven chat tokens' rows by sqrt(32).
BRIDGE_MUONH = GrugMoeMuonHConfig(
    learning_rate=3.2905e-5,
    adam_lr=3.2905e-5,
    momentum=0.95,
    nesterov=True,
    backend_steps=5,
    beta1=0.9,
    beta2=0.95,
    epsilon=6.044604247506697e-15,
    muon_epsilon=1e-8,
    weight_decay=0.0,
    global_grad_norm=1.0,
    coefficient_type="quintic",
    use_syrk=True,
    lr_schedule="linear",
    warmup=0,
    decay=DECAY_UPDATES,
    min_lr_ratio=0.1,
    special_token_ids=_EXP1_SPECIAL_TOKEN_IDS,
    special_token_lr_multiplier=math.sqrt(32),
    expert_bank_lr_multiplier=10.0,
)
_BASE_MODEL = HFModel(
    model_ref=f"{HF_MODEL}@{HF_REVISION}",
    model=SnowballConfig(moe_implementation="sonic", moe_capacity_factor=None),
    tokenizer_path=SFT_TOKENIZER,
    eos_token_ids=LLAMA3_CHAT_EOS_TOKEN_IDS,
    # A leg ends inside the 12-hour lifetime of the storage keys the training job gets at launch.
    task_timeout_seconds=9 * 3600,
)


@dataclass(frozen=True)
class BridgeRun:
    """An arm's preset and the storage root for its data, checkpoints and export."""

    preset: SFTPreset
    output_prefix: str

    def model(self) -> ArtifactHfModel:
        """The export, launched from a coordinator already on the training cluster."""
        return self.preset.model(coordinator_cluster=CLUSTER, coordinator_prefix=self.output_prefix)


def arm_run(arm: BridgeArm, updates: int = UPDATES) -> BridgeRun:
    """The arm on eight H100 nodes in cw-us-east-02a; a shortened run writes to the smoke prefix."""
    output_prefix = RUN_PREFIX if updates == UPDATES else SMOKE_PREFIX
    suffix = "" if updates == UPDATES else f"-{updates}u"
    spec = replace(
        MIXTURE_SPEC,
        name=f"checkpoints/snowball/bridge-mrcr-{arm.name}{suffix}",
        version=VERSION,
        model=_BASE_MODEL,
        optimizer=BRIDGE_MUONH,
        prepared_data=PreparedData(arm_data(arm, output_prefix), _DATA_FILE, SFT_TOKENIZER),
        mesh=snowball_local_expert_mesh(NODES),
        batch_size=BATCH_SIZE,
        num_train_steps=updates,
        mp="p=bfloat16,c=bfloat16,o=bfloat16",
        hf_save_dtype="bfloat16",
        per_device_parallelism=2,
        z_loss_weight=1e-4,
        token_weighted_accumulation=True,
        env_vars=(
            *_PACKED_PROD_ENV_VARS,
            # The CoreWeave default puts rolling resume checkpoints in the shared 08a scratch bucket.
            ("MARIN_TEMP_PREFIX", SCRATCH_PREFIX),
            ("JAX_COMPILATION_CACHE_DIR", COMPILATION_CACHE),
            # A shortened run is a smoke submitted without secrets, so W&B logs offline.
            *((("WANDB_MODE", "offline"),) if updates != UPDATES else ()),
        ),
        xla_flags=_PACKED_PROD_XLA_FLAGS,
        wandb_project="snowball-sft-bridge-mrcr",
    )
    resources = replace(PACKED_SNOWBALL_RESOURCES, replicas=NODES, regions=("US-EAST-02A",), target_cluster=CLUSTER)
    return BridgeRun(SFTPreset(f"bridge-mrcr-{arm.name}{suffix}", spec, resources), output_prefix)


RUNS: Sequence[BridgeRun] = (
    *(arm_run(arm) for arm in ARMS),
    # The memory and throughput smoke: the all-pillar arm for five updates.
    arm_run(ARMS[1], updates=5),
)


@click.command()
@click.option("--preset", type=click.Choice([run.preset.name for run in RUNS]), required=True)
@click.option("--run", is_flag=True, help="Launch training and export the model.")
def _cli(preset: str, run: bool) -> None:
    model = next(r for r in RUNS if r.preset.name == preset).model()
    StepRunner().run([lower(model.step)], dry_run=not run)


if __name__ == "__main__":
    _cli()
