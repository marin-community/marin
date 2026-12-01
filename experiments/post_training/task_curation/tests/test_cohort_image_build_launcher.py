# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The cohort build launcher's job-state parsing: the wait and describe formats differ."""

import pytest

from experiments.post_training.task_curation.launch_cohort_image_build import (
    describe_state,
    wait_terminal_state,
)

WAIT_SUCCEEDED = (
    "I20261130 22:06:43 1 iris.cli.main Resolved cluster 'marin' to config: /Users/x/.config/marin/clusters/marin.yaml\n"
    "I20261130 22:06:43 1 iris.cluster.config Loading config from /Users/x/.config/marin/clusters/marin.yaml\n"
    "Not all requested scopes were granted by the authorization server, missing scopes email.\n"
    "succeeded\n"
)
"""The real `iris job wait` output: log lines, the scope warning, then the bare state."""

DESCRIBE_SUCCEEDED = (
    "I20261130 22:06:24 1 iris.cli.main Resolved cluster 'marin' to config: /Users/x/.config/marin/clusters/marin.yaml\n"
    "I20261130 22:06:24 1 iris.cluster.config Loading config from /Users/x/.config/marin/clusters/marin.yaml\n"
    "Not all requested scopes were granted by the authorization server, missing scopes email.\n"
    "Job: /benfeuer/atlas-stack-php-image-build-20261201b (/benfeuer/atlas-stack-php-image-build-20261201b)\n"
    "State: succeeded  exit=0  failures=0  preemptions=0\n"
    "Tasks: 1/1 completed  succeeded=1\n"
)
"""The real `iris job describe` output: the State line carries the state."""


def test_wait_terminal_state_reads_the_bare_state_line():
    assert wait_terminal_state(WAIT_SUCCEEDED) == "succeeded"


def test_wait_terminal_state_refuses_a_failed_job():
    failed = WAIT_SUCCEEDED.replace("succeeded\n", "failed\n")
    assert wait_terminal_state(failed) == "failed"


def test_wait_terminal_state_is_empty_without_a_state():
    assert wait_terminal_state("I20261130 22:06:43 1 iris.cli.main Resolved cluster\n") == ""


def test_describe_state_reads_the_state_field():
    assert describe_state(DESCRIBE_SUCCEEDED) == "succeeded"


@pytest.mark.parametrize("state", ("running", "failed", "pending"))
def test_describe_state_reads_every_state(state):
    stdout = DESCRIBE_SUCCEEDED.replace("State: succeeded", f"State: {state}")
    assert describe_state(stdout) == state


def test_describe_state_is_none_without_a_job():
    assert describe_state(WAIT_SUCCEEDED) is None
