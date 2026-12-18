# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import yaml
from marin.execution.lazy import materialized_config
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.mochi_levanter.probes import Probe, probe_step
from experiments.post_training.rl_gate import compose_configs
from experiments.post_training.skyrl_test_support import write_training_families


def test_restart_uses_distinct_attempts_of_one_resumable_run(selection, tmp_path):
    paths = []
    for name in ("inject", "resume"):
        step = probe_step(Probe.RESTART, "2026.12.14.1")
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
    run = probe_step(Probe.LOCAL_TOOLS, "2026.12.13.1")
    path = tmp_path / "local-tools.yaml"
    path.write_text(materialized_config(run, str(tmp_path)).launch_config_yaml)
    (training,) = yaml.safe_load(path.read_text())["inputs"]["train_data"]
    root = StoragePath(training["uri"])
    root.mkdirs()
    write_training_families(root, {"agentic": 128, "nonagentic": 128})
    (document,) = compose_configs([str(path)], validate_driver=True)
    recipe = document["skyrl"]
    sessions = recipe["environment"]["task_sessions"]
    assert sessions["factory_order"] == ["shellsim"]
    assert sessions["task_spec"]["task_machine"]["network"] == "deny"
    assert sessions["task_spec"]["session"]["max_turns"] == recipe["generator"]["max_turns"] == 16
    assert recipe["generator"]["engine_init_kwargs"]["max_model_len"] == 262_144
    buffer = recipe["trainer"]["rollout_buffer"]
    assert buffer["batch_policy"] == "full_batch"
    assert buffer["groups_per_family"] == {"agentic": 16, "nonagentic": 16}
