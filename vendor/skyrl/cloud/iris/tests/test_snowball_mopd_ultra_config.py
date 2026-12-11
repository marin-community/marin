"""Contract checks for the three-teacher Snowball MOPD smoke on the Nemotron Ultra blend."""

from omegaconf import OmegaConf
from pathlib import Path

import yaml

from cloud.iris.rl_config_translation import compose_skyrl_config, parse_rl_config
from cloud.iris.role_plan import derive_num_nodes, derive_role_plan
from infra.rl_data.nemotron_ultra_mopd_subset import TEACHER_ROUTES

CONFIG = Path(__file__).parents[1] / "configs" / "snowball_mopd_ultra_smoke.yaml"
STUDENT = "open-athena/Snowball-67B-A2B-10T-Mixed-RLVR-Sync-Step92"


class _HPCStub:
    gpus_per_node = 8


def test_snowball_mopd_smoke_needs_eight_nodes():
    config = yaml.safe_load(CONFIG.read_text())
    plan = derive_role_plan(config)

    assert derive_num_nodes(plan) == 8


def test_snowball_mopd_smoke_sampler_weights_match_the_hardcoded_routes():
    config = yaml.safe_load(CONFIG.read_text())
    route_keys = set(config["teacher_routing"]["opd"]["routes"])

    assert config["data"]["sampling"]["kind"] == "domain-weighted"
    assert set(config["data"]["sampling"]["domain_weights"]) == route_keys
    assert set(TEACHER_ROUTES.values()) == route_keys


def test_snowball_mopd_smoke_route_weights_survive_config_composition():
    """The base config declares domain_weights as an empty map, so route keys must be allowed in."""
    parsed = parse_rl_config(OmegaConf.load(CONFIG))
    cfg = compose_skyrl_config(
        parsed,
        {"job_name": "mopd-smoke-test", "experiments_dir": "/tmp/exp", "num_nodes": 8, "model_path": STUDENT},
        _HPCStub(),
    ).config

    assert cfg.data.sampling.kind == "domain-weighted"
    assert dict(cfg.data.sampling.domain_weights) == {"math": 1.0, "swe": 1.0, "terminal": 1.0}
