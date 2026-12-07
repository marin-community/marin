# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The cohort build launcher's job-state parsing: the wait and describe formats differ."""

import pytest

from experiments.post_training.task_curation.launch_cohort_image_build import (
    build_lines,
    context_tag,
    describe_state,
    shard_contexts,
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


def context_entry(digest: str, index: int = 0) -> dict:
    return {
        "source_id": "TaskTrove:laion__swe-gym",
        "release_repo": "open-athena/swe-gym",
        "release_revision": "b" * 40,
        "context_uri": f"s3://bucket/swe/context-{index}.tar.gz",
        "context_sha256": "9" * 64,
        "context_digest": digest,
        "dockerfile": "Dockerfile",
        "files": ["Dockerfile"],
    }


def test_shard_contexts_splits_large_fleets_and_preserves_order():
    contexts = [context_entry(f"{index:064x}", index) for index in range(1_001)]
    shards = shard_contexts(contexts)
    assert [len(shard) for shard in shards] == [400, 400, 201]
    assert [entry for shard in shards for entry in shard] == contexts


def test_shard_contexts_keeps_a_small_fleet_in_one_job():
    contexts = [context_entry(f"{index:064x}", index) for index in range(3)]
    assert shard_contexts(contexts) == [contexts]


def test_shard_contexts_refuses_an_empty_fleet():
    with pytest.raises(ValueError, match="No contexts to build"):
        shard_contexts([])


def test_build_lines_carry_the_context_digest_and_hygiene():
    entry = context_entry("a" * 64)
    lines = build_lines([entry], "swe-repair")
    assert len(lines) == 1
    line = lines[0]
    assert f"TaskTrove:laion__swe-gym {'a' * 64} " in line
    assert "--cleanup" in line
    assert "rm -rf /kaniko/*[0-9]*" in line
    assert "mkdir -p /workspace" in line
    # The tag names the context: prefix + source slug + digest head.
    assert "--destination=ghcr.io/marin-community/rl-data-cohort-taskspec:swe-repair-laion__swe-gym-aaaaaaaaaaaa" in line


def test_context_tag_separates_two_contexts_of_one_source():
    first = context_entry("a" * 64)
    second = context_entry("b" * 64)
    assert context_tag({**first, "tag_prefix": "p"}) != context_tag({**second, "tag_prefix": "p"})
    assert context_tag({**first, "tag_prefix": "p"}).startswith("p-laion__swe-gym-")
