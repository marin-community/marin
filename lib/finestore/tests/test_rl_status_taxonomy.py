# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served status taxonomy explains every source status selection can meet."""

from finestore.rl.status_taxonomy import SourceStatus, taxonomy_tables


def test_taxonomy_tables_explain_every_source_status():
    statuses = taxonomy_tables(requirement_values=())["status"]

    assert set(statuses) == {status.value for status in SourceStatus}
    for entry in statuses.values():
        assert entry["label"] and entry["meaning"] and entry["clears"]
