# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The queue runner only offers a mostly-empty shard for retry, and skips a source that cannot start."""

from experiments.seed_rollouts.agentic import queue_runner
from experiments.seed_rollouts.agentic.queue_runner import shard_concurrency_for, should_release, should_skip


def test_releases_a_shard_that_wrote_almost_nothing():
    assert should_release({"state": "partial", "rows_written": 2}, tasks=256)
    assert should_release({"state": "partial", "rows_written": 0}, tasks=32)


def test_seals_a_shard_that_wrote_most_of_its_rows():
    assert not should_release({"state": "partial", "rows_written": 200}, tasks=256)


def test_seals_a_complete_shard_even_when_it_is_small():
    assert not should_release({"state": "complete", "rows_written": 3}, tasks=3)


def test_an_empty_shard_has_nothing_to_retry():
    assert not should_release({"state": "partial", "rows_written": 0}, tasks=0)


def test_a_blocked_source_is_skipped_before_it_runs():
    assert should_skip({"source": "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"})
    assert not should_skip({"source": "Goedel v3"})
    assert not should_skip({})


def test_a_blocked_source_runs_when_the_run_allows_it():
    source = {"source": "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"}
    assert should_skip(source)
    assert not should_skip(source, allow_blocked=True)


def test_a_facet_shard_is_paced_to_two_daytona_evaluations():
    facet = {"source": "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"}
    assert shard_concurrency_for(facet, 7, "daytona") == 2
    assert shard_concurrency_for(facet, 1, "daytona") == 1
    assert shard_concurrency_for(facet, 7, "local") == 7
    assert shard_concurrency_for({"source": "Goedel v3"}, 7, "daytona") == 7


def test_a_tikz_row_is_skipped_until_its_pool_revision_is_accepted(monkeypatch):
    row = {"source": "Praha-Labs/tikz-qwen4-datikz-422k", "pool_revision": "old-base-digest"}
    assert should_skip(row)
    monkeypatch.setattr(queue_runner, "TIKZ_REPAIRED_POOL_REVISIONS", frozenset({"repaired-digest"}))
    assert should_skip(row), "a row built from the broken pool stays out even when a repair exists"
    assert not should_skip({**row, "pool_revision": "repaired-digest"})
    assert not should_skip({"source": "Goedel v3", "pool_revision": "old-base-digest"})
