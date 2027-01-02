# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest
from click.testing import CliRunner
from fray.types import JobTags
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.client.job_info import JobInfo, set_job_info
from iris.cluster.types import JobName
from iris.rpc import job_pb2
from marin.execution.artifact import Artifact
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import _coordinator_request, rl_build_options
from marin.rl.skyrl import IrisSkyRLExecution
from rigging.secrets import SecretBehavior
from rigging.timing import Duration


def _step(execution: IrisSkyRLExecution | None = None) -> ArtifactStep[Artifact]:
    runtime_args = {} if execution is None else {"skyrl_execution": execution}
    return ArtifactStep(
        name="checkpoints/test-rl",
        version="2026.09.21",
        artifact_type=Artifact,
        run=lambda _config: None,
        build_config=lambda _ctx: {},
        runtime_args=runtime_args,
    )


def _execution() -> IrisSkyRLExecution:
    return IrisSkyRLExecution(
        cluster="cw-rno2a",
        cluster_config="lib/iris/config/cw-rno2a.yaml",
        cpu=64,
        memory="128GB",
        disk="512GB",
        priority="interactive",
        max_retries=2,
        target_cluster="cw-rno2a",
        parent_cluster_config="lib/iris/config/marin.yaml",
        coordinator_timeout_hours=18,
    )


def test_coordinator_submission_without_execution_deadline():
    bounded = _execution()
    unbounded = dataclasses.replace(bounded, coordinator_timeout_hours=None)
    _, request = _coordinator_request(
        [_step(bounded), _step(unbounded)],
        "experiments.test_rl",
        ("--run",),
        Path("/workspace/marin"),
        {},
        JobTags(),
        None,
        secret_refs=("secret/tasks/users/me/rl",),
    )
    assert request.timeout is None


def test_coordinator_request_replays_the_experiment_main(tmp_path, monkeypatch) -> None:
    cluster_config, request = _coordinator_request(
        [_step(_execution())],
        "experiments.test_rl",
        ("--version", "2026.09.21", "--run", "--max-concurrent", "3"),
        Path("/workspace/marin"),
        {"DAYTONA_API_KEY": "secret"},
        JobTags(),
        None,
    )

    assert cluster_config == "lib/iris/config/marin.yaml"
    assert request.resources.target_cluster == "cw-rno2a"
    assert request.resources.cpu == 4
    assert request.resources.ram == "16GB"
    assert request.environment is not None
    assert request.environment.secrets["DAYTONA_API_KEY"] == "secret"
    assert request.timeout == Duration.from_hours(18)
    assert request.entrypoint.binary_entrypoint is not None
    assert request.entrypoint.binary_entrypoint.command == "python"
    assert request.entrypoint.binary_entrypoint.args == [
        "-m",
        "experiments.test_rl",
        "--version",
        "2026.09.21",
        "--run",
        "--max-concurrent",
        "3",
    ]

    def native(output):
        Path(output).mkdir(parents=True, exist_ok=True)
        Path(output, "result.txt").write_text("completed")
        return Artifact(path=output)

    step = apply("tests/direct-in-job", native, version="2026.09.21", output=OUT)
    step = dataclasses.replace(step, runtime_args={"skyrl_execution": _execution()})
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    monkeypatch.delenv("MARIN_RL_COORDINATOR_GRAPH", raising=False)
    monkeypatch.setattr(
        "marin.rl.cli.open_iris_client", lambda **kwargs: pytest.fail("Direct job submitted a coordinator")
    )

    @click.command()
    @rl_build_options
    def direct():
        return [step]

    info = JobInfo(task_id=JobName.from_wire("/test-user/manual-rl/0"))
    set_job_info(info)
    try:
        with iris_ctx_scope(IrisContext.from_job_info(info)):
            refused = CliRunner().invoke(direct, ["--version", "2026.09.21", "--run", "--description", "Made-up note."])
            assert refused.exit_code == 2, (refused.output, refused.exception)
            assert "Inside an Iris job it runs the graph in place and they would be ignored" in refused.output
            assert not Path(step.path(str(tmp_path)), "result.txt").exists()
            result = CliRunner().invoke(direct, ["--version", "2026.09.21", "--run"])
        assert result.exit_code == 0, (result.output, result.exception)
        assert Path(step.path(str(tmp_path)), "result.txt").read_text() == "completed"
    finally:
        set_job_info(None)


class _RecordingIris:
    """Stands in for the Iris client a launcher submits its coordinator through; records each submission."""

    def __init__(self) -> None:
        self.submissions: list[dict] = []

    def submit(self, **kwargs):
        self.submissions.append(kwargs)
        return SimpleNamespace(job_id=JobName.from_wire("/fixture/rl-coordinator"))


@pytest.mark.parametrize(
    ("decorator", "flags", "expected_tags", "expected_description"),
    [
        (rl_build_options, [], job_pb2.JobTags(category="rl"), None),
        (
            rl_build_options(tracking_category="evaluation"),
            [],
            job_pb2.JobTags(category="evaluation"),
            None,
        ),
        (
            rl_build_options(tracking_category="evaluation"),
            [
                "--tracking-category",
                "ci-testing",
                "--tracking-gh-issue",
                "Marin-Community/marin#7",
                "--description",
                "Canary run",
            ],
            job_pb2.JobTags(
                category="ci-testing",
                gh_issue="https://github.com/marin-community/marin/issues/7",
            ),
            "Canary run",
        ),
    ],
    ids=["default", "launcher-category", "flags-win"],
)
def test_the_coordinator_is_tagged_and_replays_the_launch_in_place(
    tmp_path, monkeypatch, decorator, flags, expected_tags, expected_description
) -> None:
    def native(output):
        Path(output).mkdir(parents=True, exist_ok=True)
        Path(output, "result.txt").write_text("completed")
        return Artifact(path=output)

    step = dataclasses.replace(
        apply("tests/tagged-coordinator", native, version="2026.09.21", output=OUT),
        runtime_args={"skyrl_execution": _execution()},
    )
    iris = _RecordingIris()
    monkeypatch.setattr("marin.rl.cli.open_iris_client", lambda **_kwargs: nullcontext(iris))
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.delenv("IRIS_NSYS_TASKS", raising=False)
    monkeypatch.delenv("MARIN_RL_COORDINATOR_GRAPH", raising=False)

    @click.command()
    @decorator
    def launch():
        return [step]

    argv = ["--version", "2026.09.21", "--run", *flags]
    monkeypatch.setattr(sys, "argv", ["launch", *argv])
    launched = CliRunner().invoke(launch, argv)

    assert launched.exit_code == 0, (launched.output, launched.exception)
    (coordinator,) = iris.submissions
    assert coordinator["tags"] == expected_tags
    assert coordinator["description"] == expected_description
    command = coordinator["entrypoint"].command
    assert command[:2] == ["python", "-m"] and command[3:] == argv
    assert not Path(step.path(str(tmp_path)), "result.txt").exists()

    # The coordinator re-enters the launcher with the arguments it was submitted with.
    replayed = command[3:]
    monkeypatch.setattr(sys, "argv", ["launch", *replayed])
    monkeypatch.setenv("MARIN_RL_COORDINATOR_GRAPH", coordinator["environment"].env_vars["MARIN_RL_COORDINATOR_GRAPH"])
    info = JobInfo(task_id=JobName.from_wire("/fixture/rl-coordinator/0"))
    set_job_info(info)
    try:
        with iris_ctx_scope(IrisContext.from_job_info(info)):
            in_place = CliRunner().invoke(launch, replayed)
    finally:
        set_job_info(None)

    assert in_place.exit_code == 0, (in_place.output, in_place.exception)
    assert len(iris.submissions) == 1
    assert Path(step.path(str(tmp_path)), "result.txt").read_text() == "completed"


def test_coordinator_request_requires_a_skyrl_step() -> None:
    with pytest.raises(ValueError, match="did not construct a SkyRL artifact step"):
        _coordinator_request(
            [_step()],
            "experiments.test_rl",
            ("--run",),
            Path("/workspace/marin"),
            {},
            JobTags(),
            None,
        )


@pytest.mark.parametrize("missing_name", [None, "JUDGE_KEY", "EVAL_KEY"])
def test_rl_launch_requires_and_forwards_credentials_before_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_name: str | None
) -> None:
    client = MagicMock(spec=IrisClient)
    client.submit.return_value.job_id = JobName.from_wire("/atqamar/submitted-coordinator")
    monkeypatch.setattr("marin.rl.cli.open_iris_client", lambda **_kwargs: nullcontext(client))
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    expected_env = {
        "DAYTONA_RL_API_KEY": "test-rl-key",
        "DAYTONA_EVAL_API_KEY": "test-eval-key",
        "DAYTONA_API_KEY": "test-other-key",
        "TOGETHER_API_KEY": "test-together-key",
        "JUDGE_KEY": "test-judge-key",
        "EVAL_KEY": "test-custom-eval-key",
    }
    for name, value in expected_env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    (tmp_path / "WANDB_API_KEY").write_text("file-only-wandb")
    (tmp_path / "DAYTONA_RL_API_KEY").write_text("mounted-daytona")
    expected_env["DAYTONA_RL_API_KEY"] = "mounted-daytona"
    monkeypatch.setenv("HF_TOKEN", "test-hf-token")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    if missing_name is not None:
        monkeypatch.delenv(missing_name)
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-forward")

    @click.command()
    @rl_build_options
    def main() -> list[ArtifactStep[Artifact]]:
        train = _step(dataclasses.replace(_execution(), required_env_vars=("WANDB_API_KEY", "JUDGE_KEY")))
        evaluate = dataclasses.replace(
            _step(dataclasses.replace(_execution(), required_env_vars=("EVAL_KEY",))),
            name="checkpoints/test-eval",
        )
        return [train, evaluate]

    result = CliRunner().invoke(main, ["--version", "2026.10.07", "--run"])

    if missing_name is not None:
        assert result.exit_code != 0
        assert isinstance(result.exception, KeyError)
        assert result.exception.args == (missing_name,)
        client.submit.assert_not_called()
        return

    assert result.exit_code == 0, result.output
    environment = client.submit.call_args.kwargs["environment"]
    assert expected_env.items() <= (environment.env_vars | environment.secrets).items()
    assert set(environment.secrets).isdisjoint(environment.env_vars)
    assert environment.secrets["WANDB_API_KEY"] == "file-only-wandb"
    assert {"HF_TOKEN", "WANDB_API_KEY", "UNRELATED_SECRET"}.isdisjoint(environment.env_vars)


def test_execution_requires_a_complete_federated_route() -> None:
    with pytest.raises(ValueError, match="target_cluster and parent_cluster_config"):
        dataclasses.replace(
            _execution(),
            parent_cluster_config=None,
        )


def test_rl_entrypoint_can_spawn_workers(tmp_path: Path) -> None:
    module = tmp_path / "spawnable_rl.py"
    module.write_text(
        textwrap.dedent(
            """\
        import multiprocessing
        import sys
        import click
        from marin.rl.cli import rl_build_options
        from experiments.post_training import rl

        assert "experiments.post_training.snowball_rl" not in sys.modules
        from experiments.post_training import snowball_rl

        assert "marin.processing.embeddings.harrier" not in sys.modules
        assert "levanter" not in sys.modules

        @click.command()
        @rl_build_options
        def main():
            return []

        def worker(queue):
            queue.put(42)

        if __name__ == "__main__":
            context = multiprocessing.get_context("spawn")
            queue = context.Queue()
            process = context.Process(target=worker, args=(queue,))
            process.start()
            try:
                assert queue.get(timeout=30) == 42
                process.join(timeout=10)
                assert process.exitcode == 0
            finally:
                if process.is_alive():
                    process.kill()
                    process.join()
                queue.close()
    """
        )
    )
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    result = subprocess.run(
        [sys.executable, "-m", "spawnable_rl"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("module", "args"),
    (
        ("experiments.post_training.cat_count_canary.launcher", ()),
        ("experiments.post_training.mochi_rl", ("--help",)),
        ("experiments.post_training.snowball_rl", ("--help",)),
    ),
)
def test_launcher_startup_keeps_training_dependencies_unloaded(module: str, args: tuple[str, ...]) -> None:
    program = textwrap.dedent(
        """
        import importlib, runpy, sys

        sys.argv = sys.argv[1:]
        module = sys.argv[0]
        if len(sys.argv) > 1:
            try:
                runpy.run_module(module, run_name="__main__")
            except SystemExit as error:
                assert error.code == 0, error
        else:
            importlib.import_module(module)
        heavy = {"levanter", "transformers", "torch", "wandb"}
        loaded = heavy.intersection(name.split(".")[0] for name in sys.modules)
        assert not loaded, sorted(loaded)
        assert not any(
            name.startswith(("experiments.sft.", "experiments.post_training.mochi_sft",
                             "experiments.post_training.snowball_sft"))
            for name in sys.modules
        )
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", program, module, *args],
        env={},
        timeout=30,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    if args:
        assert "Show this message and exit." in result.stdout


def test_coordinator_request_with_secret_refs_isolates_and_skips_plaintext_secrets(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    (tmp_path / "DAYTONA_API_KEY").write_text("mounted-daytona")
    cluster_config, request = _coordinator_request(
        [_step(_execution())],
        "experiments.test_rl",
        ("--version", "2026.09.21", "--run", "--secret-ref", "secret/tasks/users/me/rl"),
        Path("/workspace/marin"),
        {"DAYTONA_API_KEY": "env-daytona", "TOGETHER_API_KEY": "env-together", "GIT_COMMIT": "abc123"},
        JobTags(),
        None,
        secret_refs=("secret/tasks/users/me/rl",),
    )

    assert cluster_config == "lib/iris/config/marin.yaml"
    assert request.environment is not None
    assert request.environment.secret_behavior is SecretBehavior.ISOLATE
    assert list(request.environment.secret_refs) == ["secret/tasks/users/me/rl"]
    assert request.environment.secrets == {}
    assert request.environment.env_vars["GIT_COMMIT"] == "abc123"
    assert "DAYTONA_API_KEY" not in request.environment.env_vars
    assert "TOGETHER_API_KEY" not in request.environment.env_vars
