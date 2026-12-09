# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from ducky.catalog import DATAKIT_SCHEMA, build_catalog
from ducky.config import DuckyConfig


def _config(**overrides) -> DuckyConfig:
    return DuckyConfig(scratch_bucket="/tmp/ducky", **overrides)


def test_build_catalog_datakit_views_glob_hashed_dirs():
    catalog = build_catalog(_config(datakit_root="gs://marin-us-east5/normalized"))

    datakit = {v.name: v for v in catalog.views if v.schema == DATAKIT_SCHEMA}
    assert "finetranslations" in datakit
    # the unguessable recipe hash is globbed with `<name>_*`, and the nested family/subset
    # path segment is preserved
    assert (
        datakit["nemotron_cc_v2_high_quality"].definition_sql
        == "SELECT * FROM read_parquet('gs://marin-us-east5/normalized/nemotron_cc_v2/high_quality_*/outputs/main/*.parquet')"
    )


def test_build_catalog_trailing_slash_on_root_is_normalized():
    catalog = build_catalog(_config(datakit_root="gs://b/normalized/"))
    view = next(v for v in catalog.views if v.name == "finepdfs")
    assert "read_parquet('gs://b/normalized/finepdfs_*/outputs/main/*.parquet')" in view.definition_sql
    # the examples build their globs from the same root
    assert catalog.examples
    assert not any("normalized//" in e.sql for e in catalog.examples)


def test_example_queries_avoid_unbounded_scans():
    """Every example is bounded — a LIMIT, an aggregate, or a metadata-only glob — never a
    bulk `SELECT *` over a view, which would pull the multi-GB text/data column."""
    catalog = build_catalog(_config(datakit_root="gs://b/normalized"))
    for example in catalog.examples:
        assert "SELECT *" not in example.sql, f"{example.title!r} bulk-selects all columns"
        bounded = any(token in example.sql for token in ("LIMIT", "count(", "GROUP BY", "glob("))
        assert bounded, f"{example.title!r} is an unbounded row scan"


def test_build_catalog_empty_without_roots():
    catalog = build_catalog(_config(datakit_root=None))
    assert catalog.views == ()
    assert catalog.examples == ()


def test_build_catalog_available_filters_views():
    # only the `finepdfs` view was created; the catalog must drop the other views but keep the
    # examples, which read the root directly rather than through a view.
    catalog = build_catalog(_config(datakit_root="gs://b/normalized"), available={'datakit."finepdfs"'})
    assert {v.qualified_name for v in catalog.views} == {'datakit."finepdfs"'}
    assert catalog.examples


def test_build_catalog_available_empty_drops_source_entirely():
    catalog = build_catalog(_config(datakit_root="gs://b/normalized"), available=set())
    assert catalog.views == ()
    assert catalog.examples == ()  # no examples advertised for a source with no created views
