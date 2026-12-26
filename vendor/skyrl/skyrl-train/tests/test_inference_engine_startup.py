"""Inference placement and staged-model gang recovery."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import ray
from hydra import compose, initialize_config_dir

from skyrl_train.entrypoints.main_base import create_ray_wrapped_inference_engines_from_config
from skyrl_train.inference_engines import placement, ray_wrapped_inference_engine


def test_staged_dp_engine_restarts_after_actor_death(monkeypatch):
    directory = Path(__file__).parents[1] / "skyrl_train" / "config"
    with initialize_config_dir(config_dir=str(directory.resolve()), version_base=None):
        config = compose(config_name="ppo_base_config")
    config.generator.model_loading = "stage_local"
    config.generator.inference_engine_data_parallel_size = 8
    config.trainer.model_load_retry.backoff_base_seconds = 0.001
    config.trainer.model_load_retry.backoff_cap_seconds = 0.001
    engines = [object()]
    first_attempt = True

    def allocate_gpu_gang(**kwargs):
        nonlocal first_attempt
        if first_attempt:
            first_attempt = False
            raise ray.exceptions.ActorDiedError()
        return engines

    monkeypatch.setattr(ray_wrapped_inference_engine, "create_ray_wrapped_inference_engines", allocate_gpu_gang)
    assert create_ray_wrapped_inference_engines_from_config(config, None) is engines


@pytest.mark.parametrize("second_host_gpus", [2, 1])
def test_host_joins_while_last_replica_waits_for_placement(monkeypatch, second_host_gpus):
    groups = [SimpleNamespace(node_id=n, ready=lambda n=n: n) for n in ("a", "b")]
    nodes = [{"NodeID": "a", "Alive": True, "NodeManagerHostname": "first", "Resources": {"GPU": 2}}]

    def wait_for_group(node_id, *, timeout):
        if node_id == "b":
            nodes.append(
                {"NodeID": "b", "Alive": True, "NodeManagerHostname": "second", "Resources": {"GPU": second_host_gpus}}
            )

    monkeypatch.setattr(ray, "get", wait_for_group)
    monkeypatch.setattr(ray, "nodes", lambda: list(nodes))
    monkeypatch.setattr(
        placement, "placement_group_table", lambda pg: {"bundles_to_node_id": {0: pg.node_id, 1: pg.node_id}}
    )

    hosts, capacities = placement.wait_for_inference_nodes(groups, timeout=60, verify_workers=True)
    assert hosts == {"a": "first", "b": "second"}
    if second_host_gpus == 1:
        with pytest.raises(ValueError, match="GPU capacity"):
            placement.inference_bundle_nodes(groups, data_parallel_size=2, node_gpu_capacities=capacities)
    else:
        assert placement.inference_bundle_nodes(groups, data_parallel_size=2, node_gpu_capacities=capacities) == [
            ["a", "a"],
            ["b", "b"],
        ]
