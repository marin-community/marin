# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import pytest
from marin.datakit.sft_sources import all_sft_sources

from experiments.grug.moe_hero_ep.launch_hero_sft import SftStore, load_sft_stores
from experiments.sft_new_mix.exp12738_mochi_sft_stores import (
    CHANGED_LEAVES,
    DROPPED_PREFIX,
    LeafAction,
    build_steps,
    manifest_stores,
    plan_leaves,
    recipe_sources,
    require_fixes,
)
from experiments.sft_new_mix.sources import LEAN_SOURCE

# PR 12810 is not merged yet; every other fix in the recipe is on main.
_MERGED_FIX_LEAVES = {name for name, fix in CHANGED_LEAVES.items() if fix != "#12810"}
_UNCHANGED_LEAF = "agenttrove"


def test_plan_rebuilds_the_audited_leaves_and_keeps_the_other_stores():
    base = load_sft_stores()
    sources = recipe_sources()
    leaves = plan_leaves(base, sources)
    actions = {leaf.name: leaf.action for leaf in leaves}

    dropped = {name for name, action in actions.items() if action is LeafAction.DROP}
    assert dropped == {name for name in base if name.startswith(DROPPED_PREFIX)}
    assert len(dropped) == 17
    assert all(actions[name] is LeafAction.BUILD for name in _MERGED_FIX_LEAVES)
    assert actions[_UNCHANGED_LEAF] is LeafAction.REUSE

    steps = build_steps(leaves, sources)
    built = {name: SftStore(f"new/{name}", "tokenizer", 262_144, 7) for name in steps}
    stores = manifest_stores(base, leaves, built)
    assert stores.keys() == base.keys() - dropped
    assert all(stores[name]["cache_path"] == f"new/{name}" for name in _MERGED_FIX_LEAVES)
    kept = stores.keys() - steps.keys()
    assert all(stores[name] == dataclasses.asdict(base[name]) for name in kept)


def test_plan_stops_when_an_unlisted_leaf_no_longer_reproduces_its_store():
    base = load_sft_stores()
    drifted = dataclasses.replace(base[_UNCHANGED_LEAF], cache_path="s3://bucket/sft/agenttrove_00000000")

    with pytest.raises(ValueError, match="agenttrove no longer reproduces its 10/05 store"):
        plan_leaves({**base, _UNCHANGED_LEAF: drifted}, recipe_sources())


def test_build_stops_when_a_listed_fix_is_missing():
    sources = {**recipe_sources(), LEAN_SOURCE: all_sft_sources()[LEAN_SOURCE]}
    leaves = plan_leaves(load_sft_stores(), sources)

    assert {leaf.name: leaf.action for leaf in leaves}[LEAN_SOURCE] is LeafAction.FIX_ABSENT
    with pytest.raises(ValueError, match="math_proofs_v1/lean"):
        require_fixes(leaves)
