# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the actual rendered benchmark pair, including role-plan expansion and panel selection."""

import pytest
import yaml
from marin.execution.lazy import materialized_config
from marin.rl.skyrl import skyrl_step
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.mochi_levanter.launch import Mode, Workload, execution, experiment_spec
from experiments.post_training.mochi_levanter.qualification import Backend, Rollouts, matched_spec
from experiments.post_training.rl_gate import compose_configs
from experiments.post_training.skyrl_test_support import write_training_families


@pytest.mark.parametrize(
    "racks,updates,expected_steps",
    [(1, 2, [0, 2]), (1, 10, [0, 5, 10]), (1, 25, [0, 10, 20, 25]), (3, 10, [0, 5, 10])],
)
def test_rendered_backends_share_training_inputs_and_pre_post_evaluation(
    selection, tmp_path, racks, updates, expected_steps
):
    arms = []
    for backend in Backend:
        spec = matched_spec(f"rl/qualification-{backend}", "2026.12.13.1", backend, updates, racks=racks)
        mode = Mode.SMOKE if updates == 2 else Mode.TRAIN
        run = skyrl_step(spec, execution(mode, Workload.SINGLE_TURN), export_hf=False)
        config = yaml.safe_load(materialized_config(run, str(tmp_path)).launch_config_yaml)
        recipe = config["skyrl"]
        trainer = recipe["trainer"]
        assert trainer.pop("strategy") == config["runtime"]["profile"] == backend.value
        assert recipe.pop("entrypoint") == ("levanter_train" if backend is Backend.LEVANTER else "taskcompendium")
        assert trainer["placement"]["policy_strict_spread_pg"]
        policy = trainer["placement"]
        generator = recipe["generator"]
        learners = policy["policy_num_nodes"] * policy["policy_num_gpus_per_node"]
        engines = generator["num_inference_engines"]
        assert (learners, engines) == ((48, 1) if racks == 1 else (64, 8))
        assert (
            generator["inference_engine_data_parallel_size"] == generator["inference_engine_expert_parallel_size"] == 16
        )
        allocation = config["iris"]["allocation"]
        assert allocation["num_nodes"] * allocation["gpus_per_node"] == learners + engines * 16 == racks * 64
        assert trainer["training_metrics"]
        (evaluation,) = trainer["callbacks"]
        assert evaluation["type"] == "evaluation" and evaluation["eval_before_train"]
        steps = list(range(0, trainer["max_steps"] + 1, evaluation["eval_steps"]))
        if evaluation["eval_on_train_end"]:
            steps.append(trainer["max_steps"])
        assert steps == expected_steps
        (panel,) = config["inputs"]["validation_data"]
        (training,) = config["inputs"]["train_data"]
        assert panel["identity"] != training["identity"]
        arms.append((config["run"]["seed"], config["inputs"], recipe, config["iris"]["allocation"]))
    megatron, levanter = arms
    assert megatron == levanter


def test_pipelining_expands_generation_without_changing_the_optimizer_batch(selection, tmp_path):
    recipes = []
    for mode in Rollouts:
        spec = matched_spec("rl/qualification-levanter", "2026.12.13.2", Backend.LEVANTER, 20, racks=3, rollouts=mode)
        run = skyrl_step(spec, execution(Mode.TRAIN, Workload.SINGLE_TURN), export_hf=False)
        recipe = yaml.safe_load(materialized_config(run, str(tmp_path)).launch_config_yaml)["skyrl"]
        trainer = recipe["trainer"]
        assert trainer["train_batch_size"] == trainer["policy_mini_batch_size"] == 32
        assert recipe["generator"]["n_samples_per_prompt"] == 8
        buffer = trainer["rollout_buffer"]
        assert buffer["batch_policy"] == "full_batch"
        window = buffer.pop("max_staleness_steps") + 1
        assert buffer.pop("max_in_flight") == window * trainer["train_batch_size"]
        assert window == (4 if mode is Rollouts.PIPELINED else 1)
        recipes.append(recipe)
    synchronous, pipelined = recipes
    assert synchronous == pipelined


def test_score_centering_changes_only_behavior_capture_on_pipelined_run(selection, tmp_path):
    recipes = []
    for width in (0, 8):
        spec = matched_spec(
            "rl/qualification-levanter",
            "2026.12.13.1",
            Backend.LEVANTER,
            20,
            racks=3,
            rollouts=Rollouts.PIPELINED,
            score_top_k=width,
        )
        run = skyrl_step(spec, execution(Mode.TRAIN, Workload.SINGLE_TURN), export_hf=False)
        recipe = yaml.safe_load(materialized_config(run, str(tmp_path)).launch_config_yaml)["skyrl"]
        assert recipe["generator"]["sampling_params"].pop("logprobs") == width
        recipes.append(recipe)
    control, centered = recipes
    assert centered == control


def test_restart_uses_distinct_attempts_of_one_resumable_run(selection, tmp_path):
    workload = Workload.SINGLE_TURN
    spec = experiment_spec("2026.12.14.1", Mode.RESTART, top_k=0, workload=workload)
    resources = execution(Mode.RESTART, workload)
    paths = []
    for name in ("inject", "resume"):
        step = skyrl_step(spec, resources, export_hf=False)
        path = tmp_path / f"{name}.yaml"
        path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)
        paths.append(str(path))
    first, second = compose_configs(paths, validate_driver=True)
    assert first["run"]["id"] == second["run"]["id"] == "rl/mochi-levanter/restart-2026.12.14.1"
    assert first["run"]["attempt_id"] != second["run"]["attempt_id"]
    trainer = first["skyrl"]["trainer"]
    assert trainer["ckpt_path"] == second["skyrl"]["trainer"]["ckpt_path"]
    assert trainer["run_name"] == "mochi-levanter-restart-probe"
    assert trainer["resume_mode"] == "latest" and trainer["restore_dataloader_state"]
    assert not trainer["reset_global_step_on_resume"]
    assert trainer["max_steps"] == 2 and trainer["ckpt_interval"] == 1
    assert first["skyrl"]["generator"]["expert_block_sync"]["verify"]


def test_local_tools_bind_both_turn_limits_and_keep_balanced_batches(selection, tmp_path):
    spec = experiment_spec("2026.12.13.1", Mode.SMOKE, top_k=0, workload=Workload.LOCAL_TOOLS)
    resources = execution(Mode.SMOKE, Workload.LOCAL_TOOLS)
    run = skyrl_step(spec, resources, export_hf=False)
    path = tmp_path / "local-tools.yaml"
    path.write_text(materialized_config(run, str(tmp_path)).launch_config_yaml)
    (training,) = yaml.safe_load(path.read_text())["inputs"]["train_data"]
    root = StoragePath(training["uri"])
    root.mkdirs()
    write_training_families(root, {"agentic": 128, "nonagentic": 128})
    (document,) = compose_configs([str(path)], validate_driver=True)
    recipe = document["skyrl"]
    sessions = recipe["environment"]["task_sessions"]
    assert not resources.required_env_vars
    assert "DAYTONA_RL_API_KEY" in execution(Mode.SMOKE, Workload.AGENTIC_BALANCED).required_env_vars
    assert sessions["factory_order"] == ["shellsim"]
    assert sessions["task_spec"]["task_machine"]["network"] == "deny"
    assert sessions["task_spec"]["session"]["max_turns"] == recipe["generator"]["max_turns"] == 16
    assert recipe["generator"]["engine_init_kwargs"]["max_model_len"] == 262_144
    buffer = recipe["trainer"]["rollout_buffer"]
    assert buffer["batch_policy"] == "full_batch"
    assert buffer["groups_per_family"] == {"agentic": 16, "nonagentic": 16}


def test_frozen_draft_keeps_the_target_and_online_replay(selection, tmp_path):
    recipes = []
    for width in (0, 2, 4, 8):
        spec = matched_spec("rl/qualification-levanter", "2026.12.14.1", Backend.LEVANTER, 2, dspark_tokens=width)
        run = skyrl_step(spec, execution(Mode.SMOKE, Workload.SINGLE_TURN), export_hf=False)
        config = yaml.safe_load(materialized_config(run, str(tmp_path)).launch_config_yaml)
        recipe = config["skyrl"]
        generator = recipe["generator"]
        assert generator["engine_init_kwargs"]["enable_return_routed_experts"]
        draft = generator.pop("speculative_decoding", None)
        if width:
            assert draft["method"] == "dspark" and draft["num_speculative_tokens"] == width
            assert (
                draft["model"]["source_identity"]
                == "sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468"
            )
            assert not draft.get("training")
        else:
            assert draft is None
        recipes.append(recipe)
    assert all(recipe == recipes[0] for recipe in recipes[1:])


def test_extra_inference_rack_keeps_learner_and_admission_fixed(selection, tmp_path):
    recipes = []
    for racks, engines in [(3, 8), (4, 12)]:
        spec = matched_spec(
            "rl/qualification-levanter", "2026.12.14.1", Backend.LEVANTER, 20, racks=racks, rollouts=Rollouts.PIPELINED
        )
        run = skyrl_step(spec, execution(Mode.TRAIN, Workload.SINGLE_TURN), export_hf=False)
        config = yaml.safe_load(materialized_config(run, str(tmp_path)).launch_config_yaml)
        recipe = config["skyrl"]
        assert config["iris"]["allocation"]["num_nodes"] == 16 * racks
        assert recipe["trainer"]["placement"]["policy_num_nodes"] == 16
        assert recipe["generator"].pop("num_inference_engines") == engines
        recipes.append(recipe)
    assert recipes[0] == recipes[1]
