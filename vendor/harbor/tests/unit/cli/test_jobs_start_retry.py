import json
from dataclasses import asdict
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.cli.main import app
from harbor.environments.factory import EnvironmentFactory
from harbor.models.job.config import JobConfig
from harbor.models.task.config import EnvironmentConfig as TaskEnvironmentConfig
from harbor.models.trial.config import AgentConfig
from harbor.models.trial.paths import TrialPaths
from shellbox.backends.daytona.connection import DAYTONA_API_URL, DAYTONA_TARGET
from typer.testing import CliRunner
from tests.unit.environments.transport import TEST_LIFECYCLE

runner = CliRunner()


class _FakeJob:
    def __init__(self, config: JobConfig, tmp_path: Path):
        self.config = config
        self._task_configs = []
        self.job_dir = tmp_path / "job"
        self._job_result_path = self.job_dir / "result.json"

    async def run(self):
        return SimpleNamespace(started_at=None, finished_at=None)


def _capture_job_config(monkeypatch, tmp_path: Path) -> list[JobConfig]:
    captured: list[JobConfig] = []

    async def create(
        config: JobConfig, *, host_capabilities, guest_environment
    ) -> _FakeJob:
        captured.append(config)
        return _FakeJob(config, tmp_path)

    monkeypatch.setattr("harbor.job.Job.create", create)
    monkeypatch.setattr(
        "harbor.environments.factory.EnvironmentFactory.run_preflight",
        lambda **_: None,
    )
    monkeypatch.setattr(
        "harbor.cli.jobs.show_registry_hint_if_first_run", lambda _: None
    )
    monkeypatch.setattr("harbor.cli.jobs.print_job_results_tables", lambda _: None)

    return captured


def test_jobs_start_preserves_yaml_retry_exclude_without_cli_flag(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "job.yaml"
    config_path.write_text(
        "\n".join(
            [
                "agents: [{name: pi}]",
                "retry:",
                "  max_retries: 3",
                "  exclude_exceptions:",
                "    - AgentTimeoutError",
                "    - ContextLengthExceededError",
            ]
        )
    )
    captured = _capture_job_config(monkeypatch, tmp_path)

    result = runner.invoke(
        app,
        ["jobs", "start", "--agent", "pi", "--config", str(config_path)],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].retry.exclude_exceptions == {
        "AgentTimeoutError",
        "ContextLengthExceededError",
    }


def test_jobs_start_uses_model_retry_exclude_default_without_config(
    tmp_path: Path, monkeypatch
) -> None:
    captured = _capture_job_config(monkeypatch, tmp_path)

    result = runner.invoke(app, ["jobs", "start", "--agent", "pi"])

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert (
        captured[0].retry.exclude_exceptions
        == JobConfig(agents=[AgentConfig(name="pi")]).retry.exclude_exceptions
    )


def test_jobs_start_hugging_face_dataset_without_revision(
    tmp_path: Path, monkeypatch
) -> None:
    captured = _capture_job_config(monkeypatch, tmp_path)

    result = runner.invoke(
        app, ["jobs", "start", "--agent", "pi", "--dataset", "hf://example/tasks"]
    )

    assert result.exit_code == 0, result.output
    assert captured[0].datasets[0].name == "hf://example/tasks"
    assert captured[0].datasets[0].ref is None


def test_jobs_start_retry_exclude_cli_flag_overrides_yaml(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "job.yaml"
    config_path.write_text(
        "\n".join(
            [
                "agents: [{name: pi}]",
                "retry:",
                "  exclude_exceptions:",
                "    - AgentTimeoutError",
                "    - ContextLengthExceededError",
            ]
        )
    )
    captured = _capture_job_config(monkeypatch, tmp_path)

    result = runner.invoke(
        app,
        [
            "jobs",
            "start",
            "--agent",
            "pi",
            "--config",
            str(config_path),
            "--retry-exclude",
            "VerifierTimeoutError",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].retry.exclude_exceptions == {"VerifierTimeoutError"}


def test_jobs_start_sets_trial_attempt_deadline_and_cleanup_grace(
    tmp_path: Path, monkeypatch
) -> None:
    captured = _capture_job_config(monkeypatch, tmp_path)

    result = runner.invoke(
        app,
        [
            "jobs",
            "start",
            "--agent",
            "pi",
            "--trial-attempt-timeout",
            "120",
            "--trial-cleanup-grace",
            "15",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured[0].trial_attempt_timeout_sec == 120
    assert captured[0].trial_cleanup_grace_sec == 15


@pytest.mark.parametrize(
    "arguments",
    [
        ["--env", "docker"],
        ["--env", "modal"],
        ["--environment-import-path", "custom.environments:UnsafeEnvironment"],
    ],
)
def test_jobs_start_rejects_removed_execution_paths(arguments):
    result = runner.invoke(app, ["jobs", "start", "--agent", "pi", *arguments])
    assert result.exit_code == 2


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize(
    "command,use_env_file", [("start", False), ("start", True), ("resume", False)]
)
def test_cli_snapshots_private_backend_connection_after_dotenv_and_isolates_guest(
    tmp_path: Path, monkeypatch, fail, command, use_env_file
):
    monkeypatch.setenv("DAYTONA_API_KEY", "private-backend-canary")
    monkeypatch.setenv("DAYTONA_API_URL", "https://daytona.invalid/api")
    monkeypatch.setenv("DAYTONA_TARGET", "test-target")
    configurations = []
    connections = []

    class SessionRecorded(RuntimeError):
        pass

    class RecordingClient:
        def __init__(self, config):
            connections.append(config)

        async def __aenter__(self):
            raise SessionRecorded

    monkeypatch.setattr("daytona.AsyncDaytona", RecordingClient)
    _capture_job_config(monkeypatch, tmp_path)

    async def create(config, *, host_capabilities, guest_environment):
        configurations.append(config)
        monkeypatch.setenv("DAYTONA_API_KEY", "changed-after-snapshot")
        monkeypatch.setenv("DAYTONA_API_URL", "https://changed.invalid/api")
        monkeypatch.setenv("DAYTONA_TARGET", "changed-target")
        environment = EnvironmentFactory.create_environment_from_config(
            config.environment,
            environment_dir=tmp_path,
            environment_name="test",
            session_id="test",
            trial_paths=TrialPaths(tmp_path / "trial"),
            task_env_config=TaskEnvironmentConfig(
                docker_image="registry.invalid/task@sha256:" + "a" * 64
            ),
            host_capabilities=host_capabilities,
            guest_environment=guest_environment,
        )
        assert guest_environment == {}
        async with asyncio.TaskGroup() as service_tasks:
            with pytest.raises(SessionRecorded):
                await environment.start(False, service_tasks=service_tasks)
        if fail:
            raise RuntimeError("command failed after backend construction")
        return _FakeJob(config, tmp_path)

    monkeypatch.setattr("harbor.job.Job.create", create)
    arguments = [
        "jobs",
        "start",
        "--agent",
        "pi",
        "--env",
        "daytona",
        "--ek",
        "lifecycle=" + json.dumps(asdict(TEST_LIFECYCLE)),
    ]
    job_config = {
        "environment": {"type": "daytona", "kwargs": {"lifecycle": asdict(TEST_LIFECYCLE)}},
        "agents": [{"name": "pi"}],
    }
    if command == "resume":
        job_dir = tmp_path / "existing-job"
        job_dir.mkdir()
        (job_dir / "config.json").write_text(
            JobConfig.model_validate(job_config).model_dump_json()
        )
        arguments = ["jobs", "resume", "--job-path", str(job_dir)]
    if use_env_file:
        monkeypatch.setenv("DAYTONA_API_KEY", "ambient-backend-canary")
        env_file = tmp_path / "backend.env"
        env_file.write_text(
            "DAYTONA_API_KEY=private-backend-canary\n"
            "DAYTONA_API_URL=https://daytona.invalid/api\n"
            "DAYTONA_TARGET=test-target\n"
        )
        arguments.extend(["--env-file", str(env_file)])
    result = runner.invoke(app, arguments)

    assert result.exit_code == (1 if fail else 0), result.output
    assert len(connections) == 1
    assert connections[0].api_key == "private-backend-canary"
    # The API URL and target are constants; the ambient and dotenv values are ignored.
    assert connections[0].api_url == DAYTONA_API_URL == "https://app.daytona.io/api"
    assert connections[0].target == DAYTONA_TARGET == "us"
    assert "private-backend-canary" not in configurations[0].model_dump_json()
    assert configurations[0].environment.kwargs == {"lifecycle": asdict(TEST_LIFECYCLE)}
    monkeypatch.delenv("DAYTONA_API_KEY")
    disconnected = runner.invoke(app, ["jobs", "start", "--env", "daytona"])
    assert disconnected.exit_code == 1
