# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import draccus
import pytest
from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.formats import PrebuiltLmDatasetFormat, TextLmDatasetFormat

from experiments.grug.moe_hero_ep.launch_hero_sft import SftMixturePlan, SftStore, load_sft_stores
from experiments.post_training.snowball_bridge_mrcr import (
    ARMS,
    BATCH_SIZE,
    REPLAY_FRACTION,
    RUNS,
    STORES_MANIFEST,
    UPDATES,
    BridgeArm,
    BridgeRun,
    arm_plan,
    bridge_data_config,
    encode_data_config,
)

_MOCHI_PILLAR_DRAWS = {"pillar1-denovo": 32 * 130, "pillar2-real-trace": 22 * 2776, "pillar3-acc": 22 * 1178}


def _component(name: str) -> DatasetComponent:
    return DatasetComponent(cache_dir=f"s3://bucket/{name}", format=TextLmDatasetFormat(), flat_cache=True)


@pytest.mark.parametrize("arm", ARMS, ids=lambda arm: arm.name)
def test_arm_keeps_replay_and_the_mochi_pillar_dose(arm: BridgeArm):
    stores = load_sft_stores(STORES_MANIFEST)
    plan = arm_plan(arm, stores)

    assert abs(plan.replay_fraction - REPLAY_FRACTION) <= 0.001
    assert plan.steps >= UPDATES
    if not arm.pillars:
        return
    total = sum(p.draws for p in arm.pillars)
    # Every MRCR arm reads the Mochi Bridge run's pillar total, to rounding of whole passes.
    assert abs(total / sum(_MOCHI_PILLAR_DRAWS.values()) - 1) < 0.01
    # The active pillars keep their Mochi ratio.
    mochi = {p.name: _MOCHI_PILLAR_DRAWS[p.name] for p in arm.pillars}
    for pillar in arm.pillars:
        assert abs(pillar.draws / total - mochi[pillar.name] / sum(mochi.values())) < 0.005


def test_arm_plan_refuses_a_block_grid_off_the_control_replay_share():
    stores = load_sft_stores(STORES_MANIFEST)
    with pytest.raises(ValueError, match="replay is"):
        arm_plan(BridgeArm("bad", (), block_size=64_000, num_blocks=20), stores)


def test_data_config_reads_each_pillar_its_draws_and_round_trips_through_draccus():
    stores = {
        "a": SftStore(cache_path="s3://bucket/a", tokenizer="tok", max_length=8, packed_sequences=300),
        "b": SftStore(cache_path="s3://bucket/b", tokenizer="tok", max_length=8, packed_sequences=100),
    }
    pillar = DatasetComponent(
        cache_dir="s3://bucket/p",
        format=PrebuiltLmDatasetFormat(input_ids_key="input_ids", loss_weights_key="loss_weights"),
        flat_cache=True,
    )
    pillars = {"sft/final_turn/p": (pillar, 60)}
    plan = SftMixturePlan(batch_size=BATCH_SIZE, block_size=128, num_blocks=4, sft_sequences=460)
    replay = LmDataConfig(
        tokenizer="tok",
        components={"r1": _component("r1"), "r2": _component("r2")},
        train_weights={"r1": 3.0, "r2": 1.0},
    )

    data = bridge_data_config(stores, plan, pillars, replay)

    stages = data.train_weights
    assert len(stages) == plan.num_blocks
    draws = {name: sum(round(weights[name] * plan.block_size) for _, weights in stages) for name in stages[0][1]}
    assert draws["sft/final_turn/p"] == 60
    assert draws["sft/source/a"] == 300 and draws["sft/source/b"] == 100
    assert draws["replay/r1"] + draws["replay/r2"] == plan.run_sequences - plan.sft_sequences
    # PreparedData.load decodes the written JSON with draccus.
    decoded = draccus.decode(LmDataConfig, json.loads(json.dumps(encode_data_config(data))))
    assert decoded == data


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.preset.name)
def test_training_job_schedules_on_the_coordinators_cluster(run: BridgeRun):
    # The coordinator runs on the training cluster, whose controller has no federation peer by its own name.
    (resources,) = run.model().step.runtime_args.values()
    assert resources.target_cluster is None
    assert resources.replicas == 8
