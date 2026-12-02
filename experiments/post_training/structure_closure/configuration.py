# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the marker objective to the existing Mochi campaign round."""

import copy
from dataclasses import replace

from experiments.post_training.long_loop.mochi_lr_steps import CONTROL
from experiments.post_training.long_loop.round_runner import AdoptedRlRound, load_round

MODEL_URI = "s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1"
MODEL_MANIFEST_SHA256 = "e3147f9f6d1ecd1b1aca40d9f8bf8a4a73eb161960f86beb5d96d1534c1d58ec"
MODEL_CONFIG_SHA256 = "1a05f3dbaddd2c1aa28064dc0d4140d53d80cf5c25a7c8418b0e013c91b1a43e"
MODEL_EXPORT_MANIFEST_SHA256 = "1a7886b05df25338a12642b25f25525c0eb6c5551384934a2f089d7ec5b4a88d"


def closure_round(version: str, pool_uri: str, *, marker_penalty: float) -> AdoptedRlRound:
    """Use a separately calibrated marker magnitude and the protected SFT initializer."""
    if marker_penalty not in (0.03, 0.10, 0.30):
        raise ValueError("Marker magnitude must come from the train-only calibration grid")
    control = load_round(CONTROL)
    if not isinstance(control, AdoptedRlRound):
        raise TypeError("The campaign control must be an adopted RL round")
    recipe = copy.deepcopy(control.rl.recipe)
    trainer = recipe["trainer"]
    trainer.update(
        project_name="mochi-structure-closure",
        epochs=1,
        update_epochs_per_batch=1,
        use_sample_packing=False,
        batch_builder="driver",
        eval_batch_size=64,
        micro_forward_batch_size_per_gpu=1,
        eval_interval=1,
        dump_data_batch=True,
        dump_eval_results=True,
        resume_mode="none",
        ckpt_interval=1,
    )
    trainer["algorithm"].update(
        policy_loss_type="regular",
        advantage_estimator="reward",
        advantage_batch_normalize=True,
        group_advantage_min_size=None,
        rloo_n_filter_zero_reward_groups=False,
        loss_reduction="token_mean",
        think_token_weight=1.0,
        eps_clip_low=0.2,
        eps_clip_high=0.2,
        use_kl_loss=False,
        use_kl_in_reward=False,
        use_entropy_loss=False,
        off_policy_correction="none",
        dynamic_sampling={"type": None},
    )
    trainer["policy"]["optimizer_config"].update(lr=1e-5, weight_decay=0.0, max_grad_norm=0.5, num_warmup_steps=0)
    trainer["policy"]["optimizer_config"]["optimizer_kwargs"]["adam_lr"] = 2.307692307692308e-6
    trainer["policy"]["megatron_config"].update(
        moe_router_replay=True,
        transformer_config_kwargs={"grug_checkpoint_cpu_offload": True},
    )
    trainer["ref"] = {
        "megatron_config": {
            "moe_router_replay": True,
            "transformer_config_kwargs": {"grug_checkpoint_cpu_offload": False},
        }
    }
    trainer["rollout_buffer"].update(
        max_staleness_steps=0,
        max_in_flight=64,
        batch_policy="full_batch",
        source_routes={"mochi-structure-closure": "nonagentic"},
    )
    recipe["context_budget"] = {"request_window_tokens": 32768, "max_new_tokens_per_turn": 1024, "max_turns": 1}
    generator = recipe["generator"]
    generator["gpu_memory_utilization"] = 0.75
    generator["sampling_params"].update(temperature=1.0, top_p=1.0, top_k=-1, logprobs=32)
    generator["eval_sampling_params"].update(temperature=1.0, top_p=1.0, top_k=-1, seed=42, max_generate_length=1024)
    generator["eval_n_samples_per_prompt"] = 1
    trainer["callbacks"] = [
        {"type": "checkpoint", "save_steps": 1, "save_on_train_end": True},
        {
            "type": "evaluation",
            "eval_steps": 1,
            "eval_before_train": True,
            "eval_on_train_end": False,
            "additional_evaluations": {
                f"closure_seed{seed}": {
                    "sampling_params": {**generator["eval_sampling_params"], "seed": seed},
                    "n_samples_per_prompt": 1,
                    "schedule": "every_evaluation",
                }
                for seed in (43, 44)
            },
        },
        {"type": "hf_model_save", "save_steps": 1, "save_on_train_end": True},
    ]
    generator["trajectory_reward_shaping"] = {
        "enabled": True,
        "overlong": {"penalty_scale": 0.0},
        "loop": {"advantage_penalty_per_token": 0.0, "max_advantage_penalty": 0.0},
        "non_termination": {"penalty": 0.0},
        "reasoning_span": {"target": "marker", "penalty": marker_penalty},
    }
    recipe["environment"]["task_sessions"]["task_spec"]["harness_by_dataset"] = {
        "mochi-structure-closure": "structure_closure"
    }
    recipe["environment"]["task_sessions"]["task_spec"]["session"].update(
        max_turns=1, model_turn_timeout=900.0, total_turn_timeout=960.0, attempt_timeout=1020.0
    )
    return replace(
        control,
        name="mochi-structure-closure/marker",
        slug="mochi-structure-closure-marker",
        version=version,
        storage=replace(
            control.storage,
            output_prefix="s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure",
        ),
        adopted_model=replace(
            control.adopted_model,
            name="models/mochi-structure-closure/400407",
            version="2026.11.24.400407",
            uri=MODEL_URI,
            config_sha256=MODEL_CONFIG_SHA256,
            checkpoint_step=400407,
            export_manifest_sha256=MODEL_EXPORT_MANIFEST_SHA256,
            model_manifest_sha256=MODEL_MANIFEST_SHA256,
            certification_seal=None,
        ),
        rl=replace(
            control.rl,
            recipe=recipe,
            max_steps=2,
            pools={"uri": pool_uri},
            retained_checkpoints=2,
            draft=None,
            role_plan={
                **control.rl.role_plan,
                "policy_num_nodes": 24,
                "num_inference_engines": 6,
                "n_samples_per_prompt": 1,
                "entrypoint": "taskcompendium",
            },
            megatron={**control.rl.megatron, "pipeline_model_parallel_size": 24, "context_parallel_size": 1},
            execution={
                **control.rl.execution,
                "priority": "interactive",
                "memory": "813GiB",
                "disk": "2TiB",
                "coordinator_name": f"mochi-structure-closure-marker-{version}",
            },
        ),
    )
