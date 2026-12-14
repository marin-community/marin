# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The MI355X old-mix ladder configs train with the same settings as the June-prep TPU runs of #6449.

Expected values are copied from the W&B configs of the three finished runs in ``marin-community/marin_moe``
(``june_prep_moe_may_d512_ep2_no_long_rope_seq8192_sw2k``, ``..._d768_...``, ``..._d1024_ep2_bs512_...``).
"""

import pytest

from experiments.amd.june_67b_a2b.model import check_supported
from experiments.amd.snowball_ladder.old_mix import (
    GPUS_PER_NODE,
    RUNGS,
    VALIDATION_SETS,
    Rung,
    build_run_config,
    phase_1_start_step,
    smoke_run_config,
)

# Shared by all three TPU runs.
TPU_MODEL_COMMON = {
    "max_seq_len": 8192,
    "vocab_size": 128256,
    "num_experts": 256,
    "num_experts_per_token": 4,
    "sliding_window": 2048,
    "disable_pko": True,
    "disable_long_rope": True,
    "qk_mult": 1.3,
    "layer_norm_eps": 1e-05,
    "router_z_loss_coef": 0,
    "head_dim": None,
    "remat_mode": "recompute_all",
}
TPU_OPTIMIZER_COMMON = {
    "beta1": 0.9062,
    "momentum": 0.95,
    "nesterov": True,
    "backend_steps": 5,
    "coefficient_type": "quintic",
    "muon_epsilon": 1e-08,
    "max_grad_norm": None,
    "warmup": 0.01,
    "lr_schedule": "linear",
    "min_lr_ratio": 0.05,
    "decay": None,
    "rewarmup": 0,
}

TPU_RUNS = {
    Rung.D512: {
        "model": {
            "hidden_dim": 512,
            "num_layers": 6,
            "num_heads": 4,
            "num_kv_heads": 1,
            "intermediate_dim": 256,
            "shared_expert_intermediate_dim": 512,
            "initializer_std": 0.022097086912079608,
        },
        "optimizer": {
            "learning_rate": 0.00531021298065282,
            "adam_lr": 0.0012254337647660356,
            "beta2": 0.992027944069944,
            "epsilon": 2.904766787036784e-15,
        },
        "batch_size": 128,
        "steps": 90122,
        "phase_1_start": 71808,
        "eval_batch_size": 64,
        "max_eval_batches": 8,
    },
    Rung.D768: {
        "model": {
            "hidden_dim": 768,
            "num_layers": 8,
            "num_heads": 6,
            "num_kv_heads": 1,
            "intermediate_dim": 384,
            "shared_expert_intermediate_dim": 768,
            "initializer_std": 0.018042195912175808,
        },
        "optimizer": {
            "learning_rate": 0.003274504088117046,
            "adam_lr": 0.0007556547895654722,
            "beta2": 0.992027944069944,
            "epsilon": 4.959712221420916e-15,
        },
        "batch_size": 128,
        "steps": 262737,
        "phase_1_start": 210048,
        "eval_batch_size": 64,
        "max_eval_batches": 8,
    },
    Rung.D1024: {
        "model": {
            "hidden_dim": 1024,
            "num_layers": 11,
            "num_heads": 8,
            "num_kv_heads": 2,
            "intermediate_dim": 512,
            "shared_expert_intermediate_dim": 1024,
            "initializer_std": 0.015625,
        },
        "optimizer": {
            "learning_rate": 0.004394876054490523,
            "adam_lr": 0.00101420216642089,
            "beta2": 0.9684910757595268,
            "epsilon": 3.890281496299207e-15,
        },
        "batch_size": 512,
        "steps": 161648,
        "phase_1_start": 129312,
        "eval_batch_size": 128,
        "max_eval_batches": 4,
    },
}


def _config(rung: Rung):
    return build_run_config(RUNGS[rung], data_root="/data", validation_root="/val", output_root="/out")


@pytest.mark.parametrize("rung", list(Rung))
def test_rung_matches_tpu_run(rung: Rung):
    expected = TPU_RUNS[rung]
    config = _config(rung)
    trainer = config.trainer.trainer

    model_expected = {**TPU_MODEL_COMMON, **expected["model"]}
    assert {key: getattr(config.model, key) for key in model_expected} == model_expected
    assert config.model.rope.theta == 10000
    assert config.model.rope.scaling_factor is None

    optimizer_expected = {**TPU_OPTIMIZER_COMMON, **expected["optimizer"]}
    assert {key: getattr(config.optimizer, key) for key in optimizer_expected} == optimizer_expected

    assert trainer.train_batch_size == expected["batch_size"]
    assert trainer.num_train_steps == expected["steps"]
    assert trainer.seed == 0
    assert config.trainer.data_seed is None
    assert str(trainer.mp.param_dtype.__name__) == "float32"
    assert str(trainer.mp.compute_dtype.__name__) == "bfloat16"
    assert config.trainer.z_loss_weight == 0.0
    assert config.trainer.ema_beta is None

    phase_step = expected["phase_1_start"]
    assert phase_1_start_step(RUNGS[rung]) == phase_step
    assert [stage for stage, _ in config.data.train_weights] == [0, phase_step]
    # As on TPU, the checkpoint at the phase switch is permanent; so are about ten milestones on eval steps.
    checkpointer = trainer.checkpointer.create(trainer.id)
    permanent = [
        step
        for step in range(1, expected["steps"] + 1)
        if step % checkpointer._get_current_step_save_interval(step) == 0
    ]
    assert phase_step in permanent
    assert 10 <= len(permanent) <= 12
    assert all(step % 1000 == 0 for step in permanent if step != phase_step)
    assert config.data.mixture_block_size == 49152
    assert config.data.tokenizer == "marin-community/marin-tokenizer"

    assert config.eval.eval_batch_size == expected["eval_batch_size"]
    assert config.eval.max_eval_batches == expected["max_eval_batches"]
    assert config.eval.steps_per_eval == 1000
    assert not config.eval.eval_ema


@pytest.mark.parametrize("rung", list(Rung))
def test_rung_trains_on_flat_old_mix_with_mi355x_kernels(rung: Rung):
    spec = RUNGS[rung]
    config = _config(rung)

    check_supported(config.model)
    assert config.model.moe_implementation == "ring_filtered"
    assert config.model.attention_implementation == "gpu_pallas_triton_flash"
    assert config.model.pooled_transport_capacity_factor == 1.1

    stage_0, stage_1 = (weights for _, weights in config.data.train_weights)
    assert {name for name, weight in stage_0.items() if weight > 0} == {"snowball_phase0"}
    assert {name for name, weight in stage_1.items() if weight > 0} == {"snowball_phase1"}
    assert config.data.components["snowball_phase0"].cache_dir == "/data/snowball_phase0"
    assert config.data.components["snowball_phase0"].flat_cache
    assert set(VALIDATION_SETS) <= set(config.data.components)
    assert len(VALIDATION_SETS) == 23

    # Every batch and eval batch splits evenly over the replica * expert batch shards.
    batch_shards = spec.nodes * GPUS_PER_NODE
    assert config.trainer.replica_axis_size * config.trainer.expert_axis_size == batch_shards
    assert spec.batch_size % batch_shards == 0
    assert spec.eval_batch_size % batch_shards == 0


def test_smoke_run_stops_early_on_the_full_schedule():
    spec = RUNGS[Rung.D512]
    config = smoke_run_config(
        spec, steps=40, run_id="smoke", data_root="/data", validation_root="/val", output_root="/out"
    )
    trainer = config.trainer.trainer

    assert trainer.num_train_steps == 40
    assert config.optimizer.schedule_num_train_steps_override == spec.steps
    assert config.optimizer.learning_rate == _config(Rung.D512).optimizer.learning_rate
    assert trainer.checkpointer.base_path == "/out/smoke/checkpoints"
    assert config.eval.steps_per_eval == 20
    assert trainer.checkpointer.create("smoke")._get_current_step_save_interval(20) == 20
