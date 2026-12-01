# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import click
import pytest
from click.testing import CliRunner
from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS
from marin.experiment.tracking import tracking_options


def _launch_command(received: list[dict]) -> click.Command:
    @click.command()
    @tracking_options
    def launch(**tracking):
        received.append(tracking)

    return launch


def test_tracking_flags_arrive_with_the_issue_as_its_lowercase_url():
    received = []
    result = CliRunner().invoke(
        _launch_command(received),
        [
            "--tracking-category",
            "evaluation",
            "--tracking-gh-issue",
            "Marin-Community/marin#7",
            "--tracking-description",
            "Made-up launch note.",
        ],
    )
    assert result.exit_code == 0, result.output
    assert received == [
        {
            "tracking_category": "evaluation",
            "tracking_gh_issue": "https://github.com/marin-community/marin/issues/7",
            "tracking_description": "Made-up launch note.",
        }
    ]


def test_absent_tracking_flags_arrive_as_none():
    received = []
    assert CliRunner().invoke(_launch_command(received), []).exit_code == 0
    assert received == [{"tracking_category": None, "tracking_gh_issue": None, "tracking_description": None}]


@pytest.mark.parametrize(
    "flags",
    [
        ["--tracking-category", "post-training"],
        ["--tracking-gh-issue", "#7"],
        ["--tracking-description", "x" * (MAX_JOB_DESCRIPTION_CHARS + 1)],
    ],
    ids=["category", "issue", "description"],
)
def test_a_bad_tracking_flag_is_a_usage_error(flags):
    received = []
    result = CliRunner().invoke(_launch_command(received), flags)
    assert result.exit_code == 2, result.output
    assert flags[0] in result.output
    assert received == []
