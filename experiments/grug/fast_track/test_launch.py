# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
from click.testing import CliRunner
from iris.cli import job as iris_job

from experiments.grug.fast_track import launch

_LAUNCH_ARGS = ["--run-id", "tag-test", "--size", "d512", "--version", "dev", "--submit"]


class _Submitted(Exception):
    pass


@pytest.mark.parametrize(
    ("tracking_args", "category", "issue"),
    [
        ([], "pre-training", None),
        (
            ["--tracking-category", "development", "--tracking-gh-issue", "marin-community/marin#8506"],
            "development",
            "https://github.com/marin-community/marin/issues/8506",
        ),
    ],
)
def test_submit_tags_the_coordinator_job(monkeypatch, tracking_args, category, issue):
    args = [*_LAUNCH_ARGS, *tracking_args]
    submitted = []

    def execvp(_file, command):
        submitted.append(command)
        raise _Submitted

    monkeypatch.setenv("WANDB_API_KEY", "wandb-key")
    monkeypatch.setattr(sys, "argv", ["launch", *args])
    monkeypatch.setattr(launch.os, "execvp", execvp)

    result = CliRunner().invoke(launch.main, args)

    assert isinstance(result.exception, _Submitted), result.output
    [command] = submitted
    params = iris_job.run.make_context("run", command[command.index("job") + 2 :]).params
    assert (params["tracking_category"], params["tracking_gh_issue"]) == (category, issue)
