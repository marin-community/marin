import json
import logging
from types import SimpleNamespace

import pytest

from harbor.cli.main import app
from harbor.host_capabilities import HostCapabilities
from harbor.models.job.config import JobConfig
from harbor.models.task.config import MCPServerConfig, TaskConfig
from harbor.models.trial.config import AgentConfig
from harbor.trial.single_step import SingleStepTrial
from typer.testing import CliRunner

runner = CliRunner()


def _mcp_json(tmp_path):
    path = tmp_path / ".mcp.json"
    path.write_text(
        json.dumps({"mcpServers": {"api": {"type": "http", "url": "https://x/mcp"}}})
    )
    return path


def test_job_start_mcp_config_populates_agents(tmp_path, monkeypatch):
    captured = []

    async def create(config: JobConfig, *, host_capabilities, guest_environment):
        async def run():
            return SimpleNamespace(started_at=None, finished_at=None)

        captured.append(config)
        return SimpleNamespace(
            config=config,
            _task_configs=[],
            job_dir=tmp_path / "job",
            _job_result_path=tmp_path / "job" / "result.json",
            run=run,
        )

    monkeypatch.setattr("harbor.job.Job.create", create)
    monkeypatch.setattr(
        "harbor.environments.factory.EnvironmentFactory.run_preflight", lambda **_: None
    )
    monkeypatch.setattr(
        "harbor.cli.jobs.show_registry_hint_if_first_run", lambda _: None
    )
    monkeypatch.setattr("harbor.cli.jobs.print_job_results_tables", lambda _: None)

    result = runner.invoke(
        app,
        ["jobs", "start", "--agent", "pi", "--mcp-config", str(_mcp_json(tmp_path))],
    )

    assert result.exit_code == 0, result.output
    assert captured[0].agents[0].mcp_servers[0].name == "api"
    assert captured[0].agents[0].mcp_servers[0].transport == "streamable-http"


def test_trial_start_mcp_config_populates_agent(tmp_path, monkeypatch):
    captured = []
    task_dir = tmp_path / "task"
    task_dir.mkdir()

    async def create(config, *, host_capabilities, guest_environment):
        captured.append(config)

        async def run():
            return SimpleNamespace(
                trial_name=config.trial_name,
                task_name="task",
                started_at=None,
                finished_at=None,
                exception_info=None,
                verifier_result=None,
            )

        return SimpleNamespace(run=run)

    monkeypatch.setattr("harbor.trial.trial.Trial.create", create)

    result = runner.invoke(
        app,
        [
            "trial",
            "start",
            "--agent",
            "pi",
            "--path",
            str(task_dir),
            "--mcp-config",
            str(_mcp_json(tmp_path)),
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured[0].task.path == task_dir
    assert captured[0].agent.mcp_servers[0].name == "api"
    assert captured[0].agent.mcp_servers[0].transport == "streamable-http"


@pytest.mark.parametrize("runtime_setting", ["task", "conflicting"])
def test_trial_agent_merges_task_and_runtime_settings(tmp_path, runtime_setting):
    task_env = {"HOME": "/home/task-agent", "SETTING": "task"}
    runtime_env = {"SETTING": runtime_setting, "RUN_ONLY": "run-only"}
    task_server = MCPServerConfig(
        name="api", transport="streamable-http", url="https://task/mcp"
    )
    runtime_server = MCPServerConfig(
        name="api", transport="streamable-http", url="https://runtime-old/mcp"
    )
    runtime_override_server = MCPServerConfig(
        name="api", transport="streamable-http", url="https://runtime-new/mcp"
    )
    trial = object.__new__(SingleStepTrial)
    trial.config = SimpleNamespace(
        agent=AgentConfig(
            name="codex", env=runtime_env, mcp_servers=[runtime_server, runtime_override_server]
        )
    )
    trial.task = SimpleNamespace(
        config=TaskConfig.model_validate(
            {
                "agent": {"env": task_env},
                "environment": {"env": {"HOME": "/environment-home"}, "mcp_servers": [task_server]},
                "verifier": {"env": {"HOME": "/verifier-home"}},
            }
        )
    )
    trial.paths = SimpleNamespace(agent_dir=tmp_path / "agent")
    trial.logger = logging.getLogger(__name__)
    trial.guest_environment = {}
    trial.host_capabilities = HostCapabilities()
    trial._effective_skills_dir = None

    if runtime_setting != "task":
        with pytest.raises(ValueError, match="Agent environment contradicts task.toml: SETTING"):
            trial._init_agent()
        return

    trial._init_agent()

    assert trial.agent.extra_env == {"HOME": "/home/task-agent", "SETTING": "task", "RUN_ONLY": "run-only"}
    assert trial.agent.mcp_servers == [runtime_override_server]
    assert trial.task.config.environment.env == {"HOME": "/environment-home"}
    assert trial.task.config.verifier.env == {"HOME": "/verifier-home"}
    assert trial.task.config.agent.env == task_env
    assert trial.config.agent.env == runtime_env
