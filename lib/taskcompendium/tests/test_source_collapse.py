# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from taskcompendium.source_fingerprints import (
    CollapseRule,
    SourceContainment,
    collapse_contained_sources,
    duplicate_group_id,
)


def containment(source_id: str, raw: int, **owners: int) -> SourceContainment:
    return SourceContainment(source_id=source_id, raw_task_count=raw, duplicate_owner_counts=owners)


def test_a_full_subset_collapses_into_the_source_that_holds_its_tasks():
    collapsed = collapse_contained_sources(
        [
            containment("parent", 1_000),
            containment("subset", 250, parent=250),
        ]
    )

    assert len(collapsed) == 1
    row = collapsed[0]
    assert row.source_id == "subset"
    assert row.parent_source_id == "parent"
    assert row.rule is CollapseRule.CONTAINMENT
    assert row.raw_task_count == 250
    assert row.duplicate_task_count == 250
    assert row.containment_share == 1.0
    assert row.duplicate_share == 1.0


def test_the_threshold_decides_a_near_subset_and_a_shared_corpus():
    near = collapse_contained_sources([containment("parent", 1_000), containment("child", 100, parent=96)])
    shared = collapse_contained_sources([containment("parent", 1_000), containment("child", 100, parent=94)])

    assert [row.source_id for row in near] == ["child"]
    assert near[0].containment_share == pytest.approx(0.96)
    assert shared == ()


def test_the_parent_is_the_canonical_owner_holding_most_duplicate_tasks():
    collapsed = collapse_contained_sources(
        [
            containment("larger", 1_000),
            containment("other", 400),
            containment("child", 100, **{"larger": 97, "other": 3}),
        ]
    )

    assert collapsed[0].parent_source_id == "larger"
    assert collapsed[0].duplicate_task_count == 100
    assert collapsed[0].containment_share == pytest.approx(0.97)


def test_a_chained_subset_attaches_to_the_component_canonical_parent():
    collapsed = collapse_contained_sources(
        [
            containment("root", 10_000),
            containment("middle", 500, root=480),
            containment("leaf", 100, middle=96),
        ]
    )

    rows = {row.source_id: row for row in collapsed}
    assert rows["middle"].parent_source_id == "root"
    assert rows["middle"].rule is CollapseRule.CONTAINMENT
    assert rows["leaf"].parent_source_id == "root"
    assert rows["leaf"].rule is CollapseRule.CONTAINMENT_CHAIN
    assert rows["leaf"].containment_share == pytest.approx(0.96)


def test_mutually_contained_sources_fold_the_smaller_corpus_under_the_larger_one():
    collapsed = collapse_contained_sources(
        [
            containment("small", 100, large=100),
            containment("large", 200, small=200),
        ]
    )

    assert [row.parent_source_id for row in collapsed] == ["large"]


def test_a_source_without_duplicates_stays_a_top_level_row():
    assert (
        collapse_contained_sources(
            [
                containment("unique", 120),
                containment("also_unique", 80, unique=0),
            ]
        )
        == ()
    )


def test_a_source_never_collapses_into_itself_or_a_missing_source():
    assert collapse_contained_sources([containment("only", 100, only=100, elsewhere=40)]) == ()
    assert collapse_contained_sources([containment("only", 100, absent=100)]) == ()


def test_collapsed_sources_are_reported_in_source_id_order():
    collapsed = collapse_contained_sources(
        [
            containment("parent", 1_000),
            containment("zebra", 100, parent=100),
            containment("alpha", 100, parent=100),
        ]
    )

    assert [row.source_id for row in collapsed] == ["alpha", "zebra"]


def test_the_rule_refuses_an_out_of_range_threshold():
    with pytest.raises(ValueError):
        collapse_contained_sources([], threshold=0.0)
    with pytest.raises(ValueError):
        collapse_contained_sources([], threshold=1.5)


def test_the_rule_refuses_duplicate_source_rows():
    with pytest.raises(ValueError):
        collapse_contained_sources([containment("twice", 10), containment("twice", 20)])


def test_the_group_id_matches_the_ids_the_live_catalog_serves():
    assert duplicate_group_id("AI-MO:numina_math") == "overlap:ai-mo-numina_math"
