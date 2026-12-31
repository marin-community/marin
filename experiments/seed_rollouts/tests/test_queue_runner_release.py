# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The queue runner only offers a mostly-empty shard for retry, and skips a source that cannot start."""

import hashlib

import pytest
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents import bundle as node_bundle
from rolloutengine.agents.pi import install as pi_install

from experiments.seed_rollouts.agentic import queue_runner
from experiments.seed_rollouts.agentic.queue_runner import shard_concurrency_for, should_release, should_skip
from experiments.seed_rollouts.source_holds import SILICONGYM_ATLAS_POOL_REVISION, SILICONGYM_SOURCE


def test_pinned_pi_bundle_is_reused_without_running_the_host_installer(tmp_path, monkeypatch):
    install = queue_runner.PI_INSTALL
    register = {}
    monkeypatch.setattr(pi_install, "_bundles", register)
    payload = b"build artifact"
    digest = hashlib.sha256(payload).hexdigest()
    source = tmp_path / install.key / f"{digest}.tar.gz"
    source.parent.mkdir()
    source.write_bytes(payload)
    destination = tmp_path / "worker"
    destination.mkdir()

    queue_runner.preload_pi_bundle(StoragePath(str(source)), destination)

    path = pi_install.bundle_tarball(install)
    assert path.parent == destination
    assert path.read_bytes() == payload


def test_corrupted_pi_bundle_is_rejected_before_caching(tmp_path, monkeypatch):
    install = queue_runner.PI_INSTALL
    register = {}
    monkeypatch.setattr(pi_install, "_bundles", register)
    source = tmp_path / install.key / f"{'a' * 64}.tar.gz"
    source.parent.mkdir()
    source.write_bytes(b"mismatched artifact")
    destination = tmp_path / "worker"
    destination.mkdir()

    with pytest.raises(ValueError, match="SHA-256 does not match"):
        queue_runner.preload_pi_bundle(StoragePath(str(source)), destination)

    assert install.key not in register


@pytest.mark.parametrize("corrupted", [False, True])
def test_configured_opencode_bundle_works_without_external_package_access(tmp_path, monkeypatch, corrupted):
    install = queue_runner.OPENCODE_INSTALL
    monkeypatch.setattr(node_bundle, "_bundles", {})
    monkeypatch.setattr(node_bundle, "_bundle_loaders", {})

    def offline(*args, **kwargs):
        pytest.fail("A configured OpenCode bundle must never fetch packages")

    monkeypatch.setattr(node_bundle.urllib.request, "urlopen", offline)
    payload = b"staged OpenCode release"
    digest = hashlib.sha256(payload).hexdigest()
    source = tmp_path / install.key / f"{digest}.tar.gz"
    source.parent.mkdir()
    source.write_bytes(b"corrupted OpenCode release" if corrupted else payload)
    destination = tmp_path / "worker"
    destination.mkdir()

    queue_runner.configure_opencode_bundle(StoragePath(str(source)), destination)
    assert not list(destination.iterdir())
    if corrupted:
        with pytest.raises(ValueError, match="SHA-256 does not match"):
            node_bundle.bundle_tarball(install)
    else:
        assert node_bundle.bundle_tarball(install).read_bytes() == payload
        source.unlink()
        assert node_bundle.bundle_tarball(install).read_bytes() == payload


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


@pytest.mark.parametrize("field", ["task_ids", "task_keys"])
def test_only_pinned_nonpositional_silicongym_rows_can_run_in_their_region(field):
    legacy = {"source": SILICONGYM_SOURCE, field: ["silicon_evol_silicongym_data:2"]}
    rebuilt = {
        "source": SILICONGYM_SOURCE,
        "pool_revision": SILICONGYM_ATLAS_POOL_REVISION,
        "region": "cw-us-east-02a",
        field: ["silicon_evol_silicongym_data:chipseek-vfc_4874--subdesigns--mux"],
    }
    held = frozenset({SILICONGYM_SOURCE, "Other held source"})

    assert should_skip(legacy, allow_blocked=True)
    assert should_skip({**legacy, "pool_revision": SILICONGYM_ATLAS_POOL_REVISION}, allow_blocked=True)
    assert should_skip({**rebuilt, "pool_revision": "unapproved"}, allow_blocked=True)
    assert should_skip(rebuilt, region="cw-rno2a", held_sources=held)
    assert not should_skip(rebuilt, region="cw-us-east-02a", held_sources=held)
    assert should_skip({"source": "Other held source"}, allow_blocked=True, held_sources=held)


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
