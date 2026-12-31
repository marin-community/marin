import asyncio

"""Trial-level tests for separate verifier environments."""

import contextlib
import re
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


import pytest
import pytest_asyncio

from harbor.environments.base import ExecResult
from harbor.metrics.mean import Mean
from harbor.models.job.result import JobStats
from harbor.models.trial.config import TaskConfig as TrialTaskConfig
from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    TrialConfig,
    VerifierConfig,
)
from harbor.models.trial.result import AgentInfo, TrialResult
from harbor.trial.queue import TrialQueue
from harbor.trial.trial import Trial
from rigging.task_errors import RetrySettings


@pytest.fixture
def short_environment_stop_timeout(monkeypatch):
    def apply():
        monkeypatch.setattr("harbor.trial.trial.ENVIRONMENT_STOP_TIMEOUT_SEC", 0.01)

    return apply


def _single_step_task_with_separate_verifier(tmp: Path) -> Path:
    task_dir = tmp / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        "[agent]\ntimeout_sec = 10.0\n"
        "[verifier]\ntimeout_sec = 10.0\n"
        "[verifier.environment]\n"  # implicit separate
        "[environment]\n"
    )
    (task_dir / "instruction.md").write_text("Do nothing.\n")
    env_dir = task_dir / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()
    # No test.sh on host — the verifier image owns it.
    (tests_dir / "Dockerfile").write_text(
        "FROM ubuntu:24.04\nRUN mkdir -p /tests\n"
        'RUN echo "#!/bin/bash\\necho 1 > /logs/verifier/reward.txt" > /tests/test.sh\n'
        "RUN chmod +x /tests/test.sh\n"
    )
    return task_dir


def _multi_step_task_mixed(tmp: Path) -> Path:
    task_dir = tmp / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        "[agent]\ntimeout_sec = 10.0\n"
        "[verifier]\ntimeout_sec = 10.0\n"
        "[environment]\n\n"
        # Step 1: shared (default).
        "[[steps]]\n"
        'name = "build"\n'
        # Step 2: separate verifier env.
        "[[steps]]\n"
        'name = "grade"\n'
        '[steps.verifier]\nenvironment_mode = "separate"\n'
    )
    env_dir = task_dir / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()
    (tests_dir / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n"
    )
    (tests_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    for step in ("build", "grade"):
        step_dir = task_dir / "steps" / step
        step_dir.mkdir(parents=True)
        (step_dir / "instruction.md").write_text(f"Do {step}.\n")
    return task_dir


def _make_factory_recorder(
    agent_env: MagicMock, verifier_envs: list[MagicMock]
) -> tuple[MagicMock, list[dict]]:
    """Returns (patched_factory_fn, captured_call_records).

    The first call returns ``agent_env``, subsequent calls cycle through
    ``verifier_envs`` (one per separate verify pass).
    """
    calls: list[dict] = []
    call_index = [0]

    def fake_create(**kwargs):
        calls.append(kwargs)
        idx = call_index[0]
        call_index[0] += 1
        if idx == 0:
            return agent_env
        if idx - 1 < len(verifier_envs):
            return verifier_envs[idx - 1]
        raise AssertionError(
            f"Unexpected factory call #{idx}: {kwargs.get('session_id')}"
        )

    return fake_create, calls


def _stock_mock_env() -> AsyncMock:
    """A mock env that won't fight the trial flow."""
    env = AsyncMock()
    env.verifier_model_access = lambda _: contextlib.nullcontext()
    env.default_user = None
    env.capabilities.mounted = True
    env.os.value = "linux"
    env.exec.return_value = ExecResult(stdout="/", stderr="", return_code=0)
    env.upload_dir.return_value = None
    env.upload_file.return_value = None
    env.download_dir.return_value = None
    env.start.return_value = None
    env.stop.return_value = None

    @contextlib.contextmanager
    def with_default_user(user: str | int | None):
        previous = env.default_user
        env.default_user = user
        try:
            yield
        finally:
            env.default_user = previous

    env.with_default_user = with_default_user

    @contextlib.contextmanager
    def with_agent_timeout(timeout_sec: float | None):
        previous = getattr(env, "agent_timeout_sec", None)
        env.agent_timeout_sec = timeout_sec
        try:
            yield
        finally:
            env.agent_timeout_sec = previous

    env.with_agent_timeout = with_agent_timeout
    return env


async def _run_trial(
    task_dir: Path,
    trials_dir: Path,
    fake_create,
    trial_name: str = "",
    environment: EnvironmentConfig | None = None,
):
    config = TrialConfig(
        task=TrialTaskConfig(path=task_dir),
        trial_name=trial_name,
        trials_dir=trials_dir,
        agent=AgentConfig(name="oracle"),
        environment=environment or EnvironmentConfig(type="local"),
        verifier=VerifierConfig(),
    )
    with (
        patch(
            "harbor.trial.trial.EnvironmentFactory.create_environment_from_config",
            side_effect=fake_create,
        ),
        patch(
            "harbor.trial.trial.AgentFactory.create_agent_from_config",
            return_value=MagicMock(
                name=lambda: "oracle",
                version=lambda: "1.0",
                SUPPORTS_ATIF=False,
                SUPPORTS_WINDOWS=True,
                setup=AsyncMock(),
                run=AsyncMock(),
                cleanup=AsyncMock(),
                to_agent_info=lambda: AgentInfo(name="oracle", version="1.0"),
            ),
        ),
    ):
        trial = await Trial.create(config)
        # Simulate the reward file being written into the verifier env's
        # mounted dir.
        trial.paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        trial.paths.reward_text_path.write_text("1.0")
        await trial.run()
        return trial


class TestSingleStepSeparateVerifierLifecycle:
    """A single-step trial with [verifier.environment] uses a separate env."""

    async def test_verifier_env_constructed_with_expected_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _single_step_task_with_separate_verifier(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            agent_env = _stock_mock_env()
            verifier_env = _stock_mock_env()
            fake_create, calls = _make_factory_recorder(agent_env, [verifier_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            assert len(calls) == 2  # agent + 1 verifier env
            verifier_kwargs = calls[1]
            assert verifier_kwargs["session_id"].endswith("__verifier__trial")
            assert verifier_kwargs["environment_dir"] == (task_dir / "tests").resolve()
            # mounts list should be present and exclude /logs/agent.
            mounts = verifier_kwargs["mounts"]
            targets = [m.get("target") for m in mounts]
            assert "/logs/agent" not in targets
            assert "/logs/verifier" in targets
            assert "/logs/artifacts" not in targets
            # Verifier env mounts list does not include user-supplied
            # additive mounts (mounts_json was consolidated into mounts).
            assert "mounts_json" not in verifier_kwargs

    async def test_verifier_env_stopped_immediately_after_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _single_step_task_with_separate_verifier(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            agent_env = _stock_mock_env()
            verifier_env = _stock_mock_env()
            fake_create, _calls = _make_factory_recorder(agent_env, [verifier_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            # The verifier env should have been started AND stopped before the
            # trial reaches its own cleanup (which stops the agent env).
            verifier_env.start.assert_awaited()
            verifier_env.stop.assert_awaited()

    @pytest.mark.parametrize("environment", ["agent", "verifier"])
    @pytest.mark.parametrize("stop_fails", ["raises", "times_out"])
    async def test_completed_grade_survives_environment_stop_failure(
        self, tmp_path, short_environment_stop_timeout, environment, stop_fails
    ):
        task_dir = _single_step_task_with_separate_verifier(tmp_path)
        trials_dir = tmp_path / "trials"
        trials_dir.mkdir()
        agent_env, verifier_env = _stock_mock_env(), _stock_mock_env()
        failed_env = agent_env if environment == "agent" else verifier_env
        release_stop = asyncio.Event()

        async def stop(*, delete):
            if stop_fails == "times_out":
                await release_stop.wait()
            else:
                raise RuntimeError("Machine cleanup failed: ['machine_close']")

        failed_env.stop.side_effect = stop
        if stop_fails == "times_out":
            short_environment_stop_timeout()
        fake_create, _ = _make_factory_recorder(agent_env, [verifier_env])
        trial = None
        try:
            trial = await _run_trial(task_dir, trials_dir, fake_create)
            result = TrialResult.model_validate_json(trial.paths.result_path.read_text())
            assert result.verifier_result is not None
            assert result.verifier_result.rewards == {"reward": 1.0}
            assert result.exception_info is None
            assert result.completion is None
            [cleanup_error] = result.secondary_exception_info
            assert cleanup_error.exception_type == "EnvironmentStopError"
            assert cleanup_error.cause_type == (
                "TimeoutError" if stop_fails == "times_out" else "RuntimeError"
            )
        finally:
            release_stop.set()
            if trial is not None:
                await asyncio.gather(*trial.pending_cleanup_tasks())

    async def test_agent_env_remains_alive_during_separate_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _single_step_task_with_separate_verifier(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            events: list[str] = []
            agent_env = _stock_mock_env()
            verifier_env = _stock_mock_env()

            async def stop_agent(delete: bool):
                events.append("agent_stop")

            async def verifier_start(
                force_build: bool, *, service_tasks: asyncio.TaskGroup
            ):
                events.append("verifier_start")

            agent_env.stop.side_effect = stop_agent
            verifier_env.start.side_effect = verifier_start
            fake_create, _calls = _make_factory_recorder(agent_env, [verifier_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            assert events.index("verifier_start") < events.index("agent_stop")


def _multi_step_task_with_step_tests(tmp: Path) -> Path:
    """Multi-step task where the grade step has its own verifier package."""
    task_dir = tmp / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        "[environment]\n\n"
        "[[steps]]\n"
        'name = "grade"\n'
        '[steps.verifier]\nenvironment_mode = "separate"\n'
    )
    env_dir = task_dir / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    step_dir = task_dir / "steps" / "grade"
    step_dir.mkdir(parents=True)
    (step_dir / "instruction.md").write_text("Grade.\n")
    (step_dir / "tests").mkdir()
    (step_dir / "tests" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    return task_dir


def _multi_step_task_inheriting_separate_with_step_tests(tmp: Path) -> Path:
    """Task-level separate mode where the step owns its verifier package."""
    task_dir = tmp / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        "[verifier]\n"
        'environment_mode = "separate"\n'
        "[environment]\n\n"
        "[[steps]]\n"
        'name = "grade"\n'
    )
    env_dir = task_dir / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    step_dir = task_dir / "steps" / "grade"
    step_dir.mkdir(parents=True)
    (step_dir / "instruction.md").write_text("Grade.\n")
    (step_dir / "tests").mkdir()
    (step_dir / "tests" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    return task_dir


def _multi_step_task_all_separate(tmp: Path) -> Path:
    task_dir = tmp / "task"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        "[environment]\n\n"
        "[[steps]]\n"
        'name = "build"\n'
        '[steps.verifier]\nenvironment_mode = "separate"\n'
        "[[steps]]\n"
        'name = "grade"\n'
        '[steps.verifier]\nenvironment_mode = "separate"\n'
    )
    env_dir = task_dir / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()
    (tests_dir / "test.sh").write_text(
        "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n"
    )
    (tests_dir / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    for step in ("build", "grade"):
        step_dir = task_dir / "steps" / step
        step_dir.mkdir(parents=True)
        (step_dir / "instruction.md").write_text(f"Do {step}.\n")
    return task_dir


class TestMultiStepMixedVerifierLifecycle:
    async def test_step_with_per_step_tests_uses_step_dir_as_build_context(self):
        """When steps/<name>/tests/ exists, the verifier env
        builds from that dir, not from top-level tests/."""
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _multi_step_task_with_step_tests(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            agent_env = _stock_mock_env()
            grade_env = _stock_mock_env()
            fake_create, calls = _make_factory_recorder(agent_env, [grade_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            verifier_call = calls[1]
            assert (
                verifier_call["environment_dir"]
                == (task_dir / "steps" / "grade" / "tests").resolve()
            )

    async def test_step_inheriting_task_separate_uses_step_tests_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _multi_step_task_inheriting_separate_with_step_tests(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            agent_env = _stock_mock_env()
            grade_env = _stock_mock_env()
            fake_create, calls = _make_factory_recorder(agent_env, [grade_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            assert len(calls) == 2
            verifier_call = calls[1]
            assert verifier_call["session_id"].endswith("__verifier__grade")
            assert (
                verifier_call["environment_dir"]
                == (task_dir / "steps" / "grade" / "tests").resolve()
            )

    async def test_final_separate_step_keeps_agent_env_until_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _multi_step_task_with_step_tests(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            events: list[str] = []
            agent_env = _stock_mock_env()
            grade_env = _stock_mock_env()

            async def stop_agent(delete: bool):
                events.append("agent_stop")

            async def verifier_start(
                force_build: bool, *, service_tasks: asyncio.TaskGroup
            ):
                events.append("verifier_start")

            agent_env.stop.side_effect = stop_agent
            grade_env.start.side_effect = verifier_start
            fake_create, _calls = _make_factory_recorder(agent_env, [grade_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            assert events.index("verifier_start") < events.index("agent_stop")

    async def test_non_final_separate_step_keeps_agent_env_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _multi_step_task_all_separate(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            events: list[str] = []
            agent_env = _stock_mock_env()
            build_env = _stock_mock_env()
            grade_env = _stock_mock_env()

            async def stop_agent(delete: bool):
                events.append("agent_stop")

            async def build_start(
                force_build: bool, *, service_tasks: asyncio.TaskGroup
            ):
                events.append("build_verifier_start")

            async def grade_start(
                force_build: bool, *, service_tasks: asyncio.TaskGroup
            ):
                events.append("grade_verifier_start")

            agent_env.stop.side_effect = stop_agent
            build_env.start.side_effect = build_start
            grade_env.start.side_effect = grade_start
            fake_create, _calls = _make_factory_recorder(
                agent_env,
                [build_env, grade_env],
            )

            await _run_trial(task_dir, trials_dir, fake_create)

            assert events.index("build_verifier_start") < events.index("agent_stop")
            assert events.index("grade_verifier_start") < events.index("agent_stop")

    async def test_each_separate_step_gets_its_own_env_with_step_keyed_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _multi_step_task_mixed(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            agent_env = _stock_mock_env()
            grade_verifier_env = _stock_mock_env()
            fake_create, calls = _make_factory_recorder(agent_env, [grade_verifier_env])

            await _run_trial(task_dir, trials_dir, fake_create)

            # 2 factory calls total: agent env + grade-step verifier env.
            # (build step is shared, so it reuses the agent env.)
            assert len(calls) == 2
            verifier_call = calls[1]
            assert verifier_call["session_id"].endswith("__verifier__grade")
            assert verifier_call["environment_dir"] == (task_dir / "tests").resolve()
            grade_verifier_env.start.assert_awaited()
            grade_verifier_env.stop.assert_awaited()

    async def test_long_step_verifier_session_id_is_provider_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = _multi_step_task_with_step_tests(Path(tmp))
            trials_dir = Path(tmp) / "trials"
            trials_dir.mkdir()

            agent_env = _stock_mock_env()
            grade_env = _stock_mock_env()
            fake_create, calls = _make_factory_recorder(agent_env, [grade_env])

            await _run_trial(
                task_dir,
                trials_dir,
                fake_create,
                trial_name="very-long-trial-name-for-modal-sandbox-validation__abcdefg",
            )

            verifier_session_id = calls[1]["session_id"]
            assert len(verifier_session_id) <= 63
            assert re.fullmatch(r"[A-Za-z0-9._-]+", verifier_session_id)
            assert verifier_session_id.startswith("very-long-trial-name")


@pytest_asyncio.fixture
async def interrupted_multi_step_result(tmp_path, short_environment_stop_timeout):
    task = _multi_step_task_all_separate(tmp_path)
    recipe = task / "task.toml"
    recipe.write_text(recipe.read_text().replace('name = "build"', 'name = "build"\nmin_reward = 1.0'))
    trials = tmp_path / "trials"
    trials.mkdir()
    agent, first, second = [_stock_mock_env() for _ in range(3)]
    release = asyncio.Event()

    async def stop(*, delete):
        await release.wait()

    first.stop.side_effect = stop
    short_environment_stop_timeout()
    factory, _ = _make_factory_recorder(agent, [first, second])
    trial = await _run_trial(task, trials, factory)
    try:
        result = TrialResult.model_validate_json(trial.paths.result_path.read_text())
        yield trial.config, result, second
    finally:
        release.set()
        await asyncio.gather(*trial.pending_cleanup_tasks())


@pytest.mark.asyncio
async def test_first_verifier_stop_timeout_blocks_next_step(interrupted_multi_step_result):
    _, result, second = interrupted_multi_step_result
    assert len(result.step_results) == 1
    assert result.step_results[0].verifier_result.rewards == {"reward": 1.0}
    [cleanup_error] = result.secondary_exception_info
    assert cleanup_error.exception_type == "EnvironmentStopError"
    assert cleanup_error.cause_type == "TimeoutError"
    assert result.completion is None
    assert result.verifier_result is None
    assert result.exception_info.exception_type == "EnvironmentStopError"
    second.start.assert_not_awaited()


@pytest.mark.asyncio
async def test_exhausted_intermediate_verifier_timeout_contributes_no_reward(
    interrupted_multi_step_result, monkeypatch
):
    config, result, _ = interrupted_multi_step_result
    attempts = []

    async def admitted_attempt(_config, attempt):
        attempts.append(attempt)
        return result

    queue = TrialQueue(
        n_concurrent=1,
        retry_config=RetrySettings(max_retries=1, min_wait_sec=0, max_wait_sec=0),
    )
    monkeypatch.setattr(queue, "_run_admitted_attempt", admitted_attempt)
    exhausted = await queue.submit(config)
    assert attempts == [0, 1]
    stats = JobStats.from_trial_results([exhausted], n_total_trials=1)
    assert stats.n_errored_trials == 1
    rewards = exhausted.verifier_result.rewards if exhausted.verifier_result is not None else None
    assert Mean().compute([rewards]) == {"mean": 0.0}
