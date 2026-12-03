# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind closure objective parameters to the proven Mochi Doom FTPO recipe."""

from dataclasses import replace

from skyrlrecipe import ContextBudget, RecipePatch

from experiments.post_training.mochi_doom_ftpo.launch import TRAIN_LAYOUT, TRAIN_PLAN, training_config
from experiments.post_training.rl_presets import Layout, Training

DATA_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/data/2026.12.01.v1"
EVAL_SEEDS = (42, 43, 44)
EVAL_ADMISSION = 14_784


def closure_layout() -> Layout:
    """Use the qualified matched geometry through Doom's existing layout type."""
    return replace(
        TRAIN_LAYOUT,
        name="closure-ftpo-pp24-192",
        workload=Training(replace(TRAIN_PLAN, policy_num_nodes=24, num_inference_engines=6)),
        megatron=replace(TRAIN_LAYOUT.megatron, pipeline_model_parallel_size=24),
        host_memory="813GiB",
        host_disk="2TiB",
        priority="interactive",
        role_topology=None,
    )


def closure_config() -> RecipePatch:
    """Apply the closure protocol while retaining the established trainer and serving setup."""
    return training_config(1024, 1e-5).merge(
        RecipePatch.from_document(
            {
                "context_budget": (
                    ContextBudget(request_window_tokens=32768, max_new_tokens_per_turn=1024, max_turns=1).model_dump(
                        mode="json"
                    )
                ),
                "trainer": {
                    "project_name": "mochi-structure-closure",
                    "epochs": 1,
                    "micro_forward_batch_size_per_gpu": 1,
                    "eval_batch_size": 64,
                    "batch_builder": "driver",
                    "dump_data_batch": True,
                    "algorithm": {
                        "eps_clip_low": 0.2,
                        "eps_clip_high": 0.2,
                        "ftpo": {
                            "boundary": "verified_closure_and_continuation",
                            "margin": 2,
                            "lambda_mse": 0.4,
                            "lambda_mse_target": 0.05,
                            "tau_mse_target": 0.5,
                            "min_p": 0.01,
                            "max_chosen_tokens": 20,
                            "rejected_balance_strength": 0.3,
                            "chosen_balance_strength": 0.5,
                            "repair_sft_weight": 1.0,
                        },
                    },
                    "policy": {
                        "optimizer_config": {"optimizer_kwargs": {"adam_lr": 2.307692307692308e-6}},
                    },
                    "ref": {
                        "megatron_config": {
                            "moe_router_replay": True,
                            "transformer_config_kwargs": {"grug_checkpoint_cpu_offload": False},
                        }
                    },
                },
                "environment": {
                    "task_sessions": {
                        "task_spec": {
                            "harness_by_dataset": {"mochi-structure-closure": "structure_closure"},
                            "session": {
                                "max_turns": 1,
                                "model_turn_timeout": 900.0,
                                "total_turn_timeout": 960.0,
                                "attempt_timeout": 1020.0,
                            },
                        }
                    }
                },
                "generator": {"sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1}},
                # Feed serving while the serial retention sink drains, as the baseline did.
                "trajectory_runner": {"max_concurrent_tasks": EVAL_ADMISSION},
            }
        )
    )
