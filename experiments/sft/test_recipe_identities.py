# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
from levanter.models.snowball import SnowballConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep import launch_hero_sft
from experiments.post_training.curriculum_sft import math_trial, trial
from experiments.post_training.iceball_micro import build_workflow
from experiments.post_training.mochi_sft import (
    MIXTURE_262K_176NODE,
    MIXTURE_1208_262K_64NODE,
    MIXTURE_1208_1500_262K_64NODE,
    MIXTURE_1210_262K_64NODE,
    MIXTURE_1210_1500_262K_64NODE,
    MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE,
    MIXTURE_1213_BRIDGE_MRCR_1500_262K_64NODE,
    V10_1_262K_176NODE,
)
from experiments.post_training.snowball_sft import MIXTURE_262K_32NODE, OPENTHOUGHTS_32K_4NODE, OPENTHOUGHTS_SPEC
from experiments.sft.configs import delphi_1e22
from experiments.sft.launcher import resources_from_accelerator, sft_step


def _stub_mochi_initializer(monkeypatch):
    monkeypatch.setattr("experiments.grug.moe_hero_ep.sft_recipe.checkpoint_step", lambda _: 393491)
    anchors = {
        text: [token_id]
        for (_, text), token_id in zip(
            launch_hero_sft.SPECIAL_TOKEN_ANCHORS, launch_hero_sft.EXPECTED_ANCHOR_IDS, strict=True
        )
    }
    tokenizer = SimpleNamespace(encode=lambda text, *, add_special_tokens: anchors[text])
    monkeypatch.setattr(launch_hero_sft, "load_tokenizer", lambda _: tokenizer)


def test_sft_recipe_identities(monkeypatch):
    def owned_name(name):
        return f"users/sft-fixture/{name}"

    monkeypatch.setattr(math_trial, "user_owned_name", owned_name)
    monkeypatch.setattr(trial, "user_owned_name", owned_name)
    monkeypatch.setattr("marin.experiment.checkpoints.resolve_lm_config", lambda *args: SnowballConfig(qk_mult=1.75))
    curriculum = math_trial.build_math_trial("2026.11.19.1", 1e-5, 10, "glm")["train"]
    [conversion] = [dep for dep in curriculum.deps if dep.name.startswith("checkpoints/hf-to-levanter/")]
    _stub_mochi_initializer(monkeypatch)
    monkeypatch.setenv("GIT_COMMIT", "0" * 40)
    production = MIXTURE_262K_176NODE
    mochi_export = production.model().step
    relocated = production.recipe.train_artifact(production.resources, prefix="/tmp/mochi-production")
    config = relocated.build_config(StepContext.for_fingerprint(relocated.runtime_args.keys(), relocated.deps))
    assert config.stop_step == 393491 + 6188
    assert config.trainer.save_checkpoints
    assert config.trainer.trainer.checkpointer.keep == [{"every": 500}]

    old_mesh = MeshConfig(
        axes={"data": 1, "replica": 1, "model": 1, "context": 4, "expert": -1},
        compute_mapping={"batch": ["replica_dcn", "data", "expert"], "position": "context"},
    )
    old_snowball = replace(OPENTHOUGHTS_SPEC, version="2026.09.23", mesh=old_mesh, pack=False)
    tpu = resources_from_accelerator("v6e-64")
    steps = (
        sft_step(old_snowball, OPENTHOUGHTS_32K_4NODE.resources),
        OPENTHOUGHTS_32K_4NODE.model().step,
        MIXTURE_262K_32NODE.model().step,
        sft_step(delphi_1e22.SPEC, tpu),
        sft_step(delphi_1e22.SPEC_WC50M, tpu),
        build_workflow(version="2026.11.19.1").sft,
        curriculum,
        conversion,
        *mochi_export.deps,
        mochi_export,
    )

    assert [(step.name, step.version, step.fingerprint()) for step in steps] == [
        ("checkpoints/snowball-openthoughts-agent-sft", "2026.09.23", "fa196db1"),
        ("checkpoints/snowball-openthoughts-agent-sft", "2026.11.19.1", "fff2b724"),
        ("checkpoints/snowball/mixture-262k-32node", "2026.11.19.1", "80452e82"),
        ("checkpoints/delphi-1e22-magpie-warmup-levanter-sft", "2026.07.15", "72dd9435"),
        ("checkpoints/delphi-1e22-wc50m-warmup-levanter-sft", "2026.07.15", "0b4d0e44"),
        ("checkpoints/iceball-micro-sft", "2026.11.19.1", "d7ef5765"),
        ("users/sft-fixture/checkpoints/curriculum-sft/1c980189d90b/snowball", "2026.11.19.1", "895d3bdf"),
        (
            "checkpoints/hf-to-levanter/open-athena--Grug-67B-A2B-Datakit-SFT-262K-2026-09-20-snowball",
            "2026.09.25.2",
            "c939e384",
        ),
        ("grug/mochi-sft", "2026.12.08", "450f3ffa"),
        ("grug/mochi-sft-hf", "2026.12.08", "afbb7097"),
    ]


def test_mochi_v10_1_rl_reuses_the_shared_full_run(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    monkeypatch.setenv("GIT_COMMIT", "0" * 40)
    standalone = V10_1_262K_176NODE.model().step
    from_rl = V10_1_262K_176NODE.model(coordinator_prefix="s3://bucket/tmp/ttl=3d/rl").step
    assert (from_rl.name, from_rl.output_path_prefix) == (standalone.name, standalone.output_path_prefix)
    assert standalone.name == "grug/mochi-sft-v10-1-hf"

    [training] = [dep for dep in standalone.deps if dep.name == "grug/mochi-sft-v10-1"]
    config = training.build_config(StepContext.for_fingerprint(training.runtime_args.keys(), training.deps))
    assert (config.trainer.trainer.num_train_steps, config.stop_step) == (393491 + 524, 393491 + 524)
    assert config.trainer.trainer.checkpointer.keep == [{"every": 500}]

    recipe = V10_1_262K_176NODE.recipe
    bounded = recipe.train_artifact(V10_1_262K_176NODE.resources, steps=3)
    config = bounded.build_config(StepContext.for_fingerprint(bounded.runtime_args.keys(), bounded.deps))
    assert (config.trainer.trainer.num_train_steps, config.stop_step) == (393491 + 524, 393491 + 3)


def test_mochi_four_rack_preset_trains_one_epoch_of_the_1208_stores(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    preset = MIXTURE_1208_262K_64NODE
    assert preset.recipe.stores_manifest == launch_hero_sft.SFT_STORES_MANIFEST_2026_12_08
    assert len(launch_hero_sft.load_sft_stores(preset.recipe.stores_manifest)) == 199

    full = preset.recipe.train_artifact(preset.resources)
    config = full.build_config(StepContext.for_fingerprint(full.runtime_args.keys(), full.deps))
    assert (config.trainer.trainer.train_batch_size, config.optimizer.decay) == (64, 1500)
    assert config.optimizer.expert_bank_lr_multiplier == 10.0
    assert config.stop_step == config.trainer.trainer.num_train_steps == 393491 + 15000
    assert "full-ab-2026.12.08" in config.trainer.trainer.tracker.tags
    assert (full.name, full.version, full.fingerprint()) == ("grug/mochi-sft-1208-4-rack", "2026.12.09", "30fc0431")

    bounded = preset.recipe.train_artifact(preset.resources, steps=1500)
    config = bounded.build_config(StepContext.for_fingerprint(bounded.runtime_args.keys(), bounded.deps))
    assert (config.trainer.trainer.num_train_steps, config.stop_step) == (393491 + 15000, 393491 + 1500)


def test_mochi_four_rack_1500_preset_decays_over_its_own_horizon(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    preset = MIXTURE_1208_1500_262K_64NODE
    step = preset.recipe.train_artifact(preset.resources)
    config = step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))
    assert (config.trainer.trainer.train_batch_size, config.optimizer.decay) == (64, 150)
    assert config.optimizer.expert_bank_lr_multiplier == 10.0
    assert config.stop_step == config.trainer.trainer.num_train_steps == 393491 + 1500
    assert "full-ab-2026.12.08" in config.trainer.trainer.tracker.tags
    assert (step.name, step.version, step.fingerprint()) == ("grug/mochi-sft-1208-4-rack-1500", "2026.12.09", "8d31dcc4")


@pytest.mark.parametrize(
    ("preset", "updates", "decay", "fingerprint"),
    [(MIXTURE_1210_262K_64NODE, 14224, 1422, "dc1af1b9"), (MIXTURE_1210_1500_262K_64NODE, 1500, 150, "646a318a")],
)
def test_mochi_1210_presets_replay_the_filtered_harrier_slice(monkeypatch, preset, updates, decay, fingerprint):
    _stub_mochi_initializer(monkeypatch)
    step = preset.recipe.train_artifact(preset.resources)
    config = step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))
    assert config.stop_step == config.trainer.trainer.num_train_steps == 393491 + updates
    assert (config.optimizer.decay, config.optimizer.expert_bank_lr_multiplier) == (decay, 10.0)

    assert "full-ab-2026.12.10" in config.trainer.trainer.tracker.tags
    replay = {name: component for name, component in config.data.components.items() if name.startswith("replay/")}
    assert len(replay) == 199
    assert all(
        component.child.cache_dir.startswith("grug/moe-hero/harrier-replay-filtered@2026.12.10/cluster=")
        for component in replay.values()
    )
    assert {component.stats_path for component in replay.values()} == {
        "grug/moe-hero/harrier-replay-filtered-length-stats@2026.12.10"
    }
    shares = [sum(weights[name] for name in replay) for _, weights in config.data.train_weights]
    assert sum(shares) / len(shares) == pytest.approx(0.1307, abs=1e-4)
    assert step.fingerprint() == fingerprint


def test_mochi_filtered_replay_preset_changes_only_the_replay(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    unfiltered, filtered = (
        preset.recipe.train_artifact(preset.resources)
        for preset in (MIXTURE_1208_1500_262K_64NODE, MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE)
    )
    old, new = (
        step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))
        for step in (unfiltered, filtered)
    )
    assert new.optimizer == old.optimizer
    assert new.stop_step == old.stop_step
    assert new.data.train_weights == old.data.train_weights
    assert new.data.components.keys() == old.data.components.keys()
    changed = {name for name, component in new.data.components.items() if component != old.data.components[name]}
    assert changed == {name for name in new.data.components if name.startswith("replay/")}
    assert {component.stats_path for name, component in new.data.components.items() if name in changed} == {
        "grug/moe-hero/harrier-replay-filtered-length-stats@2026.12.10"
    }
    assert new.trainer.trainer.tracker == replace(old.trainer.trainer.tracker, name=filtered.name.removeprefix("grug/"))
    assert (filtered.name, filtered.version, filtered.fingerprint()) == (
        "grug/mochi-sft-1212-filtered-replay-4-rack-1500",
        "2026.12.12",
        "458a83e5",
    )


def _first_updates_shares(config, updates: int) -> dict[str, float]:
    stages = config.data.train_weights
    shares: dict[str, float] = {}
    for index, (start, weights) in enumerate(stages):
        end = stages[index + 1][0] if index + 1 < len(stages) else updates
        for name, weight in weights.items():
            shares[name] = shares.get(name, 0.0) + weight * max(0, min(end, updates) - start) / updates
    return shares


def test_mochi_bridge_mrcr_preset_adds_only_the_mrcr_caches(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    base, mrcr = (
        preset.recipe.train_artifact(preset.resources)
        for preset in (MIXTURE_1212_FILTERED_REPLAY_1500_262K_64NODE, MIXTURE_1213_BRIDGE_MRCR_1500_262K_64NODE)
    )
    old, new = (
        step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps)) for step in (base, mrcr)
    )
    assert new.optimizer == old.optimizer
    assert new.stop_step == old.stop_step
    assert new.trainer.trainer.tracker == replace(old.trainer.trainer.tracker, name=mrcr.name.removeprefix("grug/"))
    added = new.data.components.keys() - old.data.components.keys()
    # Seventeen blocks pool the three stores with fewer sequences than blocks; each is still read once.
    pooled = old.data.components.keys() - new.data.components.keys()
    assert pooled == {
        f"{launch_hero_sft.SFT_COMPONENT_PREFIX}penfever-traces/{name}"
        for name in (
            "qwen35-122b-131k-opencode/exp_rpt_pymethods2test-v3",
            "qwen35-122b-32k/exp_rpt_pymethods2test-v3",
            "qwen35-122b-32k/exp_rpt_unitsyn-python-v3",
        )
    }
    assert added == {
        f"{launch_hero_sft.FINAL_TURN_COMPONENT_PREFIX}mrcr/{name}"
        for name in ("pillar1-denovo", "30k/pillar2", "30k/pillar3")
    }
    assert all(
        new.data.components[name] == component
        for name, component in old.data.components.items()
        if name not in pooled and name != launch_hero_sft.SFT_POOLED_COMPONENT
    )
    assert (len(old.data.train_weights), len(new.data.train_weights)) == (15, 17)

    old_shares, new_shares = (_first_updates_shares(config, 1500) for config in (old, new))
    replay = sum(share for name, share in new_shares.items() if name.startswith("replay/"))
    assert replay == pytest.approx(
        sum(share for name, share in old_shares.items() if name.startswith("replay/")), abs=2e-4
    )
    sft = 1 - replay
    of_sft = {name.rsplit("/", 1)[-1]: new_shares[name] / sft for name in added}
    assert of_sft == pytest.approx({"pillar1-denovo": 0.0045, "pillar2": 0.0663, "pillar3": 0.0281}, abs=1e-4)
    assert (mrcr.name, mrcr.version, mrcr.fingerprint()) == (
        "grug/mochi-sft-1213-bridge-mrcr-4-rack-1500",
        "2026.12.13",
        "99b3ccb9",
    )


def test_replay_store_requires_its_length_stats(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    preset = MIXTURE_1210_262K_64NODE
    with pytest.raises(ValueError, match="set both or neither"):
        replace(preset.recipe, replay_length_stats=None).train_artifact(preset.resources)


def test_store_plan_updates_must_fit_the_epoch(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    preset = MIXTURE_1208_1500_262K_64NODE
    with pytest.raises(ValueError, match="within the 15000-update epoch"):
        replace(preset.recipe, updates=15001).train_artifact(preset.resources)
