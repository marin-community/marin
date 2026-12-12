"""CPU unit tests for single-turn math-RLVR launch configuration translation."""

from __future__ import annotations

from omegaconf import OmegaConf

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from skyrl_train.callbacks.base import CallbackHandler, TrainerControl, TrainerState
from skyrl_train.callbacks.builtin import create_default_callbacks

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloud.iris.rl_config_translation import (  # noqa: E402
    compose_skyrl_config,
    parse_rl_config,
)


@dataclass
class _HPCStub:
    gpus_per_node: int = 8


@pytest.fixture
def math_rl_config_path(tmp_path):
    config = tmp_path / "math.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "entrypoint": "standard",
                "context_budget": {
                    "request_window_tokens": 4096,
                    "max_new_tokens_per_turn": 3584,
                    "max_turns": 1,
                },
                "environment": {"env_class": "aime"},
                "trainer": {"algorithm": {"advantage_estimator": "grpo"}},
                "data": {"kind": "parquet"},
            }
        )
    )
    return config


def test_math_config_composes_environment_and_caps_into_hydra_config(math_rl_config_path):
    parsed = parse_rl_config(OmegaConf.load(math_rl_config_path))
    exp_args = {"job_name": "math-rl-test", "experiments_dir": "/tmp/exp", "num_nodes": 4}
    cfg = compose_skyrl_config(parsed, exp_args, _HPCStub()).config
    assert cfg.environment.env_class == "aime"
    assert cfg.generator.engine_init_kwargs.max_model_len == 4096
    assert cfg.trainer.algorithm.advantage_estimator == "grpo"
    assert "kind" not in cfg.data
    assert "policy_chat_template" not in cfg
    assert "model_num_attention_heads" not in cfg


def test_iris_derives_durable_training_trajectory_path(math_rl_config_path):
    parsed = parse_rl_config(OmegaConf.load(math_rl_config_path))
    cfg = compose_skyrl_config(
        parsed,
        {"job_name": "retained-run", "experiments_dir": "s3://bucket/iris/", "num_nodes": 4},
        _HPCStub(),
    ).config
    assert (
        cfg.generator.trajectory_retention.output_path
        == "s3://bucket/iris/retained-run/trace_jobs/training_trajectories"
    )


def test_iris_derives_durable_loop_judge_trace_root_when_enabled(math_rl_config_path):
    source = OmegaConf.load(math_rl_config_path)
    _enable_loop_judging(source)
    _add_remote_judge_session(source)
    parsed = parse_rl_config(source)
    # The Marin launcher supplies the pod-local /app/experiments as experiments_dir;
    # the durable root must come from the launch's trace_jobs_root, never that path.
    cfg = compose_skyrl_config(
        parsed,
        {
            "job_name": "judged-run",
            "experiments_dir": "/app/experiments",
            "trace_jobs_root": "s3://bucket/runs/judged-run/trace_jobs",
            "num_nodes": 4,
        },
        _HPCStub(),
    ).config
    assert cfg.generator.loop_judge.trace_root == "s3://bucket/runs/judged-run/trace_jobs/loop_judge_traces"


def _enable_loop_judging(source, *, judge_masked_timeouts: bool | None = False) -> None:
    """Enable judging with the launch's explicit masked-timeout policy."""
    OmegaConf.update(source, "generator.loop_judge.enabled", True, force_add=True)
    if judge_masked_timeouts is not None:
        OmegaConf.update(
            source,
            "generator.loop_judge.judge_masked_timeouts",
            judge_masked_timeouts,
            force_add=True,
        )


def _add_remote_judge_session(source) -> None:
    """Judging needs a judge endpoint configured before the fleet starts."""
    OmegaConf.update(
        source,
        "environment.task_sessions.remote_judge",
        {"base_url": "https://judge.internal", "api_key_env": "VERIFYIT_JUDGE_API_KEY"},
        force_add=True,
    )


def test_iris_requires_an_explicit_masked_timeout_policy_when_judging(math_rl_config_path):
    """A launch enabling the judge must state whether masked timeouts are judged."""
    source = OmegaConf.load(math_rl_config_path)
    _enable_loop_judging(source, judge_masked_timeouts=None)
    _add_remote_judge_session(source)
    parsed = parse_rl_config(source)
    with pytest.raises(ValueError, match="judge_masked_timeouts"):
        compose_skyrl_config(
            parsed,
            {
                "job_name": "judged-run",
                "experiments_dir": "/app/experiments",
                "trace_jobs_root": "s3://bucket/runs/judged-run/trace_jobs",
            },
            _HPCStub(),
        )


def test_iris_requires_a_trace_jobs_root_when_judging(math_rl_config_path):
    source = OmegaConf.load(math_rl_config_path)
    _enable_loop_judging(source)
    _add_remote_judge_session(source)
    parsed = parse_rl_config(source)
    with pytest.raises(ValueError, match="trace_jobs_root"):
        compose_skyrl_config(parsed, {"job_name": "judged-run", "experiments_dir": "/app/experiments"}, _HPCStub())


def test_iris_requires_a_judge_session_when_judging(math_rl_config_path):
    """A missing endpoint must fail the launch, not the first judged failure."""
    source = OmegaConf.load(math_rl_config_path)
    _enable_loop_judging(source)
    parsed = parse_rl_config(source)
    with pytest.raises(ValueError, match="remote_judge"):
        compose_skyrl_config(
            parsed,
            {
                "job_name": "judged-run",
                "experiments_dir": "/app/experiments",
                "trace_jobs_root": "s3://bucket/runs/judged-run/trace_jobs",
            },
            _HPCStub(),
        )


def test_iris_leaves_loop_judge_trace_root_unset_when_disabled(math_rl_config_path):
    parsed = parse_rl_config(OmegaConf.load(math_rl_config_path))
    cfg = compose_skyrl_config(
        parsed,
        {"job_name": "unjudged-run", "experiments_dir": "/app/experiments", "num_nodes": 4},
        _HPCStub(),
    ).config
    assert cfg.generator.loop_judge.enabled is False
    assert cfg.generator.loop_judge.trace_root == ""


def test_parse_rejects_bad_tp_against_declared_heads(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "entrypoint: standard\n"
        "model_num_attention_heads: 42\n"
        "context_budget:\n"
        "  request_window_tokens: 4096\n"
        "  max_new_tokens_per_turn: 3584\n"
        "  max_turns: 1\n"
        "generator:\n"
        "  inference_engine_tensor_parallel_size: 8\n"
    )
    with pytest.raises(ValueError, match="does not divide"):
        parse_rl_config(OmegaConf.load(bad))


@pytest.mark.parametrize("export_artifact", [False, True])
def test_artifact_only_launch_schedules_exports_on_the_requested_steps(math_rl_config_path, export_artifact):
    cfg = compose_skyrl_config(
        parse_rl_config(OmegaConf.load(math_rl_config_path)),
        {"job_name": "artifact-only", "num_nodes": 4, "export_hf_artifact": export_artifact, "hf_hub_repo_id": None},
        _HPCStub(),
    ).config
    cfg.trainer.hf_save_interval = 2
    cfg.trainer.ckpt_interval = 2
    handler = CallbackHandler(create_default_callbacks(cfg))
    exports = []
    for step in (1, 2, 3):
        state = TrainerState(global_step=step, epoch=0, total_steps=4, num_steps_per_epoch=4)
        control = handler.call_event("on_step_end", state, TrainerControl())
        exports.append(control.should_save_hf_model)

    assert exports == ([False, True, False] if export_artifact else [False, False, False])
