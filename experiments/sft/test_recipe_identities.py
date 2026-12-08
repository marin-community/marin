# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

from levanter.models.snowball import SnowballConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep import launch_hero_sft
from experiments.grug.moe_hero_ep.hero_recipe import hero_rack_batch_size
from experiments.post_training.curriculum_sft import math_trial, trial
from experiments.post_training.iceball_micro import build_workflow
from experiments.post_training.mochi_sft import (
    MIXTURE_262K_176NODE,
    MOCHI_SFT_PRESETS,
    REPLAY10_262K_176NODE,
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
    production = MIXTURE_262K_176NODE
    mochi_export = production.model().step
    relocated = production.recipe.train_artifact(production.resources, prefix="/tmp/mochi-production")
    config = relocated.build_config(StepContext.for_fingerprint(relocated.runtime_args.keys(), relocated.deps))
    assert config.stop_step == 400407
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
        ("grug/hero-sft-fullab-step393k-v2", "2026.11.10", "1bcc36b0"),
        ("grug/hero-sft-fullab-step393k-v2-hf", "2026.11.10", "df950f55"),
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


def test_mochi_replay10_changes_only_the_replay_share(monkeypatch):
    _stub_mochi_initializer(monkeypatch)
    production = MIXTURE_262K_176NODE.recipe
    recipe = REPLAY10_262K_176NODE.recipe
    assert recipe.replay_fraction == 0.10
    assert (
        replace(
            recipe,
            run_id=production.run_id,
            replay_fraction=production.replay_fraction,
            source_revision=production.source_revision,
            version=production.version,
        )
        == production
    )
    assert REPLAY10_262K_176NODE.resources == MIXTURE_262K_176NODE.resources
    assert len({preset.name for preset in MOCHI_SFT_PRESETS}) == len(MOCHI_SFT_PRESETS)

    seq_len = launch_hero_sft.sft_model_config(recipe.capacity_factor, recipe.shadow_experts).max_seq_len
    batch_size = hero_rack_batch_size(seq_len) * recipe.dp_racks
    stores = launch_hero_sft.load_sft_stores()
    baseline = launch_hero_sft.plan_sft_mixture(
        stores, batch_size=batch_size, replay_fraction=production.replay_fraction
    )
    plan = launch_hero_sft.plan_sft_mixture(stores, batch_size=batch_size, replay_fraction=recipe.replay_fraction)
    # Whole mixture blocks put the closest plan at 11.06%; one block fewer would replay 5.5%.
    assert (plan.sft_sequences, plan.block_size) == (baseline.sft_sequences, baseline.block_size)
    assert (baseline.num_blocks, plan.num_blocks) == (19, 17)
    assert (plan.steps, plan.decay_steps) == (6188, 619)
    assert abs(plan.replay_fraction - 0.1106) < 1e-4

    training = recipe.train_artifact(REPLAY10_262K_176NODE.resources)
    config = training.build_config(StepContext.for_fingerprint(training.runtime_args.keys(), training.deps))
    assert training.name == "grug/mochi-sft-replay10"
    assert (config.trainer.trainer.num_train_steps, config.stop_step) == (393491 + 6188, 393491 + 6188)
    assert config.trainer.trainer.checkpointer.keep == [{"every": 500}]
