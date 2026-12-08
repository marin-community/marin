# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import pytest

from experiments.grug.moe_hero_ep.launch_hero_sft import SftStore, load_sft_stores
from experiments.sft_new_mix.mochi_1005_update import (
    ADOPTED_CACHES,
    DROPPED_PREFIX,
    LeafAction,
    build_steps,
    plan_leaves,
    recipe_sources,
    store_manifest,
)
from experiments.sft_new_mix.sources import COMPETITIVE_PROGRAMMING_EXCLUSION_FILES, LEAN_SOURCE

_AUDITED_LEAVES = {LEAN_SOURCE} | {
    f"nemotron_sft_v3/competitive_programming_v2/{partition}" for partition in COMPETITIVE_PROGRAMMING_EXCLUSION_FILES
}
_UNCHANGED_LEAF = "agenttrove"


def test_plan_rebuilds_the_audited_leaves_and_keeps_the_other_stores():
    base = load_sft_stores()
    sources = recipe_sources()
    leaves = plan_leaves(base, sources)
    actions = {leaf.name: leaf.action for leaf in leaves}

    dropped = {name for name, action in actions.items() if action is LeafAction.DROP}
    assert dropped == {name for name in base if name.startswith(DROPPED_PREFIX)}
    assert len(dropped) == 17
    assert all(actions[name] is LeafAction.BUILD for name in _AUDITED_LEAVES)
    assert actions[_UNCHANGED_LEAF] is LeafAction.REUSE

    steps = build_steps(leaves, sources)
    built = {name: SftStore(f"new/{name}", "tokenizer", 262_144, 7) for name in steps}
    manifest = store_manifest(base, leaves, built)
    stores = manifest["stores"]
    assert isinstance(stores, dict)
    assert stores.keys() == base.keys() - dropped
    assert all(stores[name]["cache_path"] == f"new/{name}" for name in _AUDITED_LEAVES)
    kept = stores.keys() - steps.keys()
    assert all(stores[name] == dataclasses.asdict(base[name]) for name in kept)
    assert manifest["adopted_caches"].keys() == ADOPTED_CACHES.keys()


def test_plan_stops_when_an_unlisted_leaf_no_longer_reproduces_its_store():
    base = load_sft_stores()
    drifted = dataclasses.replace(base[_UNCHANGED_LEAF], cache_path="s3://bucket/sft/agenttrove_00000000")

    with pytest.raises(ValueError, match="agenttrove no longer reproduces its 10/05 store"):
        plan_leaves({**base, _UNCHANGED_LEAF: drifted}, recipe_sources())
