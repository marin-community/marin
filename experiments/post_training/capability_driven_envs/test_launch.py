# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capability_driven_envs import launch

REQUIRED = {"CW_KEY_ID": "cw-id-0123456789", "CW_KEY_SECRET": "cw-secret-0123456789", "GLM_API_KEY": "glm-0123456789"}


def _base_argv() -> list[str]:
    argv = ["--proposals", "s3://b/sample.json", "--output", "s3://b/out", "--policy", "s3://b/policy.json"]
    return [*argv, "--job-prefix", "tf", "--concurrency", "4", "--cpu", "8"]


def _commands(*flags: str, **environ: str) -> list[list[str]]:
    return launch.commands(launch.build_parser().parse_args([*_base_argv(), *flags]), {**REQUIRED, **environ})


def _values(command: list[str], flag: str) -> list[str]:
    return [command[i + 1] for i, arg in enumerate(command) if arg == flag]


def test_launcher_builds_iris_argv_with_secrets_by_reference_only() -> None:
    secrets = {**REQUIRED, "PARALLEL_API_KEY": "parallel-0123456789"}
    (command,) = _commands(
        "--drivers", "1", "--glm-relay-job", "/me/relay", PARALLEL_API_KEY=secrets["PARALLEL_API_KEY"]
    )
    sep = command.index("--")
    iris, driver = command[:sep], command[sep + 1 :]
    assert iris[:9] == "uv run --frozen iris --cluster=marin job run --no-wait --enable-extra-resources".split()
    assert driver[:4] == ["python", "-m", "taskforge.driver", "run"]
    iris_flags = {"--target-cluster", "--cpu", "--memory", "--disk", "--max-retries", "--job-name", "--secret", "-e"}
    assert iris_flags <= set(iris) and not (iris_flags & set(driver))
    assert _values(iris, "--max-retries") == ["3"] and _values(iris, "--sync-package") == ["marin-taskforge"]
    assert _values(iris, "--job-name") == ["tf-0"] and _values(iris, "--cpu") == ["8"]
    assert not [arg for arg in command for value in secrets.values() if value in arg]
    assert {iris[i + 1]: iris[i + 2] for i, arg in enumerate(iris) if arg == "--secret"} == {
        key: f"env:{key}" for key in secrets
    }
    assert {iris[i + 1]: iris[i + 2] for i, arg in enumerate(iris) if arg == "-e"} == {
        key: "8" for key in launch.THREAD_PINS
    }
    assert _values(driver, "--glm-relay-job") == ["/me/relay"]
    assert _values(driver, "--buckets") == ["4096"] and _values(driver, "--bucket-range") == ["0:4096"]
    for absent in ("--glm-base-url", "--resume-held", "--work-dir", "--probe", "--arm"):
        assert absent not in command


def test_launcher_forwards_direct_endpoint_ranks_and_resume_held() -> None:
    built = _commands("--drivers", "3", "--ranks", "0,1,2", "--resume-held", "--glm-base-url", "http://glm/v1")
    assert len(built) == 3
    for command in built:
        sep = command.index("--")
        driver = command[sep + 1 :]
        assert _values(driver, "--glm-base-url") == ["http://glm/v1"] and "--glm-relay-job" not in command
        assert _values(driver, "--ranks") == ["0,1,2"]
        assert "--resume-held" in driver


@pytest.mark.parametrize("drivers,span", [(1, None), (7, None), (32, None), (4096, None), (32, "24:32"), (64, "48:64")])
def test_launcher_bucket_ranges_partition_buckets(drivers: int, span: str | None) -> None:
    flags = ("--drivers", str(drivers), *(("--driver-range", span) if span else ()))
    built = _commands(*flags, "--glm-relay-job", "/me/relay")
    ranges = [tuple(map(int, _values(command, "--bucket-range")[0].split(":"))) for command in built]
    covered = [bucket for start, end in ranges for bucket in range(start, end)]
    assert covered == list(range(3072 if span else 0, 4096))
    assert len(built) == (int(span.split(":")[1]) - int(span.split(":")[0]) if span else drivers)
    assert max(end - start for start, end in ranges) - min(end - start for start, end in ranges) <= 1
