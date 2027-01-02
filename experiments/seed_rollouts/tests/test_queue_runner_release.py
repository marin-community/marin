# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The queue runner only offers a mostly-empty shard for retry, and skips a source that cannot start."""

import hashlib
from argparse import Namespace

import pytest
from marin.rollouts import shard_queue
from marin.rollouts.shard_queue import TeacherQueue
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents import bundle as node_bundle
from rolloutengine.agents.pi import install as pi_install

from experiments.seed_rollouts.agentic import queue_runner
from experiments.seed_rollouts.agentic.queue_runner import (
    TERMGRADE_REVIEWED_POOL,
    TERMGRADE_REVIEWED_REVISION,
    TERMGRADE_SOURCE,
    shard_concurrency_for,
    should_release,
    should_skip,
)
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


@pytest.mark.parametrize(
    ("source", "digest"),
    [
        ("Goedel v3", "d059905cb07796f74dd57ffd1a7ac14092867fcc00e3ce35796315b15356e448"),
    ],
)
def test_held_sources_accept_only_rebuilt_pool(source, digest):
    repaired = {
        "source": source,
        "pool_revision": digest,
        "pool": f"s3://fixture/lead-v2-0905/{digest}/pool.parquet",
    }
    held = frozenset({source})
    assert not should_skip(repaired, held_sources=held)
    assert should_skip({**repaired, "pool_revision": "legacy"}, held_sources=held, allow_blocked=True)
    assert should_skip({**repaired, "pool": "s3://fixture/legacy.parquet"}, held_sources=held)


def test_termgrade_only_admits_the_reviewed_pool_in_east():
    reviewed = {
        "source": TERMGRADE_SOURCE,
        "region": "cw-us-east-02a",
        "pool": TERMGRADE_REVIEWED_POOL,
        "pool_revision": TERMGRADE_REVIEWED_REVISION,
    }
    held = frozenset({TERMGRADE_SOURCE})
    assert not should_skip(reviewed, region="cw-us-east-02a", held_sources=held)
    assert should_skip(reviewed, region="cw-rno2a", held_sources=held)
    assert should_skip({**reviewed, "pool_revision": "v6"}, allow_blocked=True)
    assert should_skip({**reviewed, "pool": "s3://fixture/other/pool.parquet"}, held_sources=held)


@pytest.mark.parametrize(
    "source",
    ["ricdomolm/caselawqa-8k", "nvidia/When2Call", "harness-hub/automation-adapter-envs", "cyberagent/AdTEC (fuzzed)"],
)
def test_atlas_exclusion_does_not_depend_on_the_priority_receipt(source):
    assert should_skip({"source": source}, allow_blocked=True, held_sources=frozenset())


def test_a_blocked_source_runs_when_the_run_allows_it():
    source = {"source": "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1"}
    assert should_skip(source)
    assert not should_skip(source, allow_blocked=True)


def test_conversational_tool_canary_accepts_only_its_pinned_regional_shard():
    row = {
        "source": queue_runner.CONVERSATIONAL_TOOL_USE_SOURCE,
        "pool_revision": queue_runner.CONVERSATIONAL_TOOL_USE_CANARY_REVISION,
        "shard_id": queue_runner.CONVERSATIONAL_TOOL_USE_CANARY_PREFIX + "probe",
        "teacher": "mistral-5-flash-preview",
        "region": "cw-rno2a",
        "task_keys": ["sample"],
    }
    assert not should_skip(row, region="cw-rno2a")
    assert should_skip({**row, "shard_id": "v97-original"}, region="cw-rno2a")
    assert should_skip({**row, "pool_revision": "old-pool"}, region="cw-rno2a")
    assert should_skip(row, region="cw-us-west-01a")
    assert should_skip(row, region="cw-rno2a", held_sources=frozenset({row["source"]}))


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


@pytest.mark.parametrize("region", ["cw-us-west-01a", "cw-us-east-02a"])
def test_conversational_canary_requires_the_matched_regional_pool(region):
    regional_pool = queue_runner.CONVERSATIONAL_TOOL_USE_REGIONAL_POOLS[region]
    row = {
        "source": queue_runner.CONVERSATIONAL_TOOL_USE_SOURCE,
        "pool_revision": queue_runner.CONVERSATIONAL_TOOL_USE_CANARY_REVISION,
        "shard_id": queue_runner.CONVERSATIONAL_TOOL_USE_CANARY_PREFIX + "regional-probe",
        "teacher": "mistral-5-flash-preview",
        "region": region,
        "pool": regional_pool,
        "task_keys": ["sample"],
    }

    assert not should_skip(row, region=region)
    assert should_skip(row, region="cw-rno2a")
    assert should_skip({**row, "pool": "s3://marin-rno2a/other/parquet"}, region=region)
    assert should_skip({**row, "pool_revision": "broken-revision"}, region=region)
    assert should_skip({**row, "teacher": "different-teacher"}, region=region)
    assert should_skip({**row, "task_keys": list("abcde")}, region=region)


def test_unfiltered_claim_never_acquires_a_source_excluded_lease(tmp_path, monkeypatch):
    queue = TeacherQueue(str(tmp_path), "fixture-teacher", worker_id="claim-exclusion-test")
    queue.publish(
        [
            {"shard_id": "caselaw", "source": "ricdomolm/caselawqa-8k", "task_keys": ["a"]},
            {"shard_id": "sft", "source": "nvidia/When2Call", "task_keys": ["b"]},
            {"shard_id": "eligible", "source": "fixture/graded", "task_keys": ["c"]},
        ],
        release="fixture",
        source="fixture.parquet",
    )
    original_create_lock = shard_queue.create_lock

    def create_lock(path, *args, **kwargs):
        assert not path.endswith(("/caselaw.json", "/sft.json"))
        return original_create_lock(path, *args, **kwargs)

    monkeypatch.setattr(shard_queue, "create_lock", create_lock)
    args = Namespace(
        only_source=[],
        release_prefix=None,
        prioritize_sources=False,
        allow_blocked_source=True,
        region="cw-rno2a",
        out_root=str(tmp_path),
    )
    claim = queue_runner.claim_next_shard(args, queue, "/fixture/claimant", frozenset(), {}, {})

    assert claim is not None
    assert claim.shard_id == "eligible"
    assert set(queue.live_claims()) == {"eligible"}
    claim.release()


def test_canonical_claim_order_reaches_new_split_children_before_earlier_appends(tmp_path):
    queue = TeacherQueue(str(tmp_path), "fixture-teacher", worker_id="claim-order-test")

    def row(shard_id: str, state: str = "not_started") -> dict:
        return {
            "shard_id": shard_id,
            "source": "fixture/source",
            "task_keys": [shard_id],
            "hublot_state": state,
        }

    queue.publish([row("legacy")], release="fixture", source="fixture.parquet")
    queue.append(
        [row("older"), row("off-snapshot-retry", "partial"), row("snapshot-retry", "partial")],
        release="hublot-v97-old",
        source="fixture.parquet",
    )
    queue.append([row("split-child")], release="hublot-v97-split", source="fixture.parquet")
    order = queue_runner.canonical_claim_order(["snapshot-retry", "split-child", "older"], {"snapshot-retry"})
    args = Namespace(
        only_source=(),
        prioritize_sources=False,
        release_prefix="hublot-v",
        allow_blocked_source=False,
        region="cw-rno2a",
        out_root=str(tmp_path),
    )
    for expected in ("snapshot-retry", "off-snapshot-retry", "split-child", "older"):
        claim = queue_runner.claim_next_shard(args, queue, "/fixture/claimant", frozenset(), {}, order)
        assert claim is not None and claim.shard_id == expected
        queue.complete(claim, rollout_parquet="fixture.parquet", rows_written=1, region="cw-rno2a")


def test_sized_claimant_cannot_lease_an_unpriced_shard(tmp_path):
    queue = TeacherQueue(str(tmp_path), "fixture-teacher")
    queue.publish(
        [{"shard_id": key, "source": "fixture/source", "task_keys": [key]} for key in ("unpriced", "priced")],
        release="fixture",
        source="fixture.parquet",
    )
    args = Namespace(
        admitted_shard=["priced"],
        only_source=(),
        prioritize_sources=False,
        release_prefix=None,
        allow_blocked_source=False,
        region="cw-rno2a",
        out_root=str(tmp_path),
    )

    claim = queue_runner.claim_next_shard(args, queue, "/fixture/claimant", frozenset(), {}, {})
    assert claim is not None and claim.shard_id == "priced"
    queue.complete(claim, rollout_parquet="fixture.parquet", rows_written=1, region="cw-rno2a")
    assert queue_runner.claim_next_shard(args, queue, "/fixture/claimant", frozenset(), {}, {}) is None
    assert queue.report().unclaimed == 1


def test_cua_retry_admission_uses_only_the_proved_regional_image_pool():
    row = {
        "source": queue_runner.CUA_DESKTOP_SOURCE,
        "pool_revision": queue_runner.CUA_DESKTOP_POOL_REVISION,
        "pool": queue_runner.CUA_DESKTOP_POOLS["cw-us-east-02a"],
        "region": "cw-us-east-02a",
    }
    assert not should_skip(row, region="cw-us-east-02a")
    assert should_skip(row, region="cw-rno2a")
    assert should_skip({**row, "pool": queue_runner.CUA_DESKTOP_POOLS["cw-rno2a"]}, region="cw-us-east-02a")
    assert should_skip({**row, "pool_revision": "legacy-desktop"}, allow_blocked=True)
    assert should_skip(
        {**row, "pool_revision": "7872e2e035c65b415054d907f2603e74130303b5ec90e336d0395dd8a148ece2"},
        region="cw-us-east-02a",
    )


@pytest.mark.parametrize(
    ("source", "other_account", "available_account"),
    [
        (queue_runner.CUA_DESKTOP_SOURCE, "rl", "data"),
        (queue_runner.SWE_REBENCH_SOURCE, "eval", "rl"),
    ],
)
def test_claim_uses_the_account_with_image_access(tmp_path, source, other_account, available_account):
    queue = TeacherQueue(str(tmp_path), "fixture-teacher")
    queue.publish(
        [
            {
                "shard_id": "prepared-image",
                "source": source,
                "region": "cw-us-east-02a",
                "pool_revision": queue_runner.CUA_DESKTOP_POOL_REVISION,
                "pool": queue_runner.CUA_DESKTOP_POOLS["cw-us-east-02a"],
                "task_keys": ["a"],
            }
        ],
        release="fixture",
        source="fixture.parquet",
    )
    args = Namespace(
        only_source=[],
        release_prefix=None,
        prioritize_sources=False,
        allow_blocked_source=False,
        region="cw-us-east-02a",
        out_root=str(tmp_path),
        sandbox_org=other_account,
    )
    assert queue_runner.claim_next_shard(args, queue, "/fixture/claimant", frozenset(), {}, {}) is None
    args.sandbox_org = available_account
    claim = queue_runner.claim_next_shard(args, queue, "/fixture/claimant", frozenset(), {}, {})
    assert claim is not None and claim.shard_id == "prepared-image"
    claim.release()
