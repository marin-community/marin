"""Behavioral tests for the Iris RL context-budget contract."""

from __future__ import annotations

from omegaconf import OmegaConf

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloud.iris.rl_config_translation import (  # noqa: E402
    compose_skyrl_config,
    parse_rl_config,
)
from skyrl_train.config.driver_validation import validate_prompt_and_response_fit  # noqa: E402


@dataclass
class _HPCStub:
    gpus_per_node: int = 8


@pytest.fixture
def context_config_path(tmp_path):
    config = tmp_path / "context.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "context_budget": {
                    "request_window_tokens": 131072,
                    "max_new_tokens_per_turn": 16384,
                    "max_turns": 90,
                },
            }
        )
    )
    return config


def test_context_budget_derives_all_hydra_length_arguments(context_config_path):
    parsed = parse_rl_config(OmegaConf.load(context_config_path))
    cfg = compose_skyrl_config(parsed, {"job_name": "context-test", "num_nodes": 4}, _HPCStub()).config

    assert cfg.trainer.max_prompt_length == 114688
    assert cfg.generator.max_input_length == 114688
    assert cfg.generator.max_turns == 90
    assert cfg.generator.sampling_params.max_generate_length == 16384
    assert cfg.generator.engine_init_kwargs.max_model_len == 131072
    assert cfg.environment.task_sessions.session.max_turns == 90
    assert cfg.generator.trajectory_reward_shaping.overlong.l_max == 65536
    assert cfg.generator.trajectory_reward_shaping.overlong.l_cache == 16384


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_tokens": 131_072}, "max_tokens must be below 131072"),
        ({"max_turns": True}, "max_turns must be a supported positive rollout limit"),
        ({"attempt_timeout": 0}, "attempt_timeout must be a supported positive rollout limit"),
    ],
)
def test_invalid_dataset_rollout_limits_are_rejected(context_config_path, limits, message):
    from skyrl_train.config.driver_validation import validate_generator_cfg

    parsed = parse_rl_config(OmegaConf.load(context_config_path))
    cfg = compose_skyrl_config(parsed, {"job_name": "context-test", "num_nodes": 4}, _HPCStub()).config
    cfg.environment.task_sessions.task_spec.by_dataset = {"proofs": limits}

    with pytest.raises(ValueError, match=message):
        validate_generator_cfg(cfg, check_runtime_resources=False)


@pytest.mark.parametrize(
    ("max_turns", "expected_l_max", "expected_l_cache"),
    [(1, 4096, 1024), (30, 16384, 4096)],
)
def test_context_budget_derives_overlong_window_for_single_and_multi_turn(
    tmp_path, max_turns, expected_l_max, expected_l_cache
):
    config = tmp_path / "overlong.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "context_budget": {
                    "request_window_tokens": 32768,
                    "max_new_tokens_per_turn": 4096,
                    "max_turns": max_turns,
                },
                "generator": {"trajectory_reward_shaping": {"enabled": True}},
            }
        )
    )

    parsed = parse_rl_config(OmegaConf.load(config))

    assert parsed.generator["trajectory_reward_shaping"]["overlong"] == {
        "l_max": expected_l_max,
        "l_cache": expected_l_cache,
    }


def test_context_budget_allows_overlong_fraction_overrides(tmp_path):
    config = tmp_path / "overlong.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "context_budget": {
                    "request_window_tokens": 32768,
                    "max_new_tokens_per_turn": 4096,
                    "max_turns": 30,
                    "generated_budget_fraction": 0.375,
                    "overlong_cache_fraction": 0.25,
                },
                "generator": {"trajectory_reward_shaping": {"overlong": {"penalty_scale": 0.0}}},
            }
        )
    )

    parsed = parse_rl_config(OmegaConf.load(config))

    cfg = compose_skyrl_config(parsed, {"job_name": "overlong-override", "num_nodes": 4}, _HPCStub()).config
    assert cfg.generator.trajectory_reward_shaping.overlong == {"l_max": 12288, "l_cache": 3072, "penalty_scale": 0.0}


def test_larger_serving_capacity_preserves_request_and_training_limits(tmp_path):
    config = tmp_path / "validation.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "context_budget": {
                    "request_window_tokens": 40960,
                    "max_new_tokens_per_turn": 8192,
                    "max_turns": 90,
                    "serving_window_tokens": 73728,
                },
            }
        )
    )
    parsed = parse_rl_config(OmegaConf.load(config))
    cfg = compose_skyrl_config(parsed, {"job_name": "validation-limits", "num_nodes": 4}, _HPCStub()).config
    assert cfg.generator.engine_init_kwargs.max_model_len == 73728
    assert cfg.generator.max_input_length == 32768
    assert cfg.trainer.max_prompt_length + cfg.generator.sampling_params.max_generate_length == 40960


@pytest.mark.parametrize("longest_prompt,fits", [(64_116, True), (126_976, True), (126_977, False)])
def test_near_window_response_cap_requires_only_the_authored_reserve(longest_prompt, fits):
    parsed = parse_rl_config(
        OmegaConf.create(
            {
                "context_budget": {
                    "request_window_tokens": 131_072,
                    "max_new_tokens_per_turn": 24_576,
                    "max_turns": 128,
                    "response_reserve_tokens": 4_096,
                }
            }
        )
    )
    cfg = compose_skyrl_config(parsed, {"job_name": "response-reserve", "num_nodes": 4}, _HPCStub()).config
    dataset = SimpleNamespace(longest_prompt_tokens=longest_prompt)

    if fits:
        # Near-window caps are per-request ceilings; the runtime clamps them to the remaining context.
        validate_prompt_and_response_fit(cfg, dataset, None)
    else:
        with pytest.raises(ValueError):
            validate_prompt_and_response_fit(cfg, dataset, None)
