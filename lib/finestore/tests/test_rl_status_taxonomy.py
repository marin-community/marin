# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The status taxonomy explains every status and names the statuses selection may use."""

from finestore.rl.status_taxonomy import (
    STATUS_EXPLANATIONS,
    USABLE_SOURCE_STATUSES,
    SourceStatus,
    taxonomy_tables,
)


def test_every_source_status_carries_an_explanation():
    assert set(STATUS_EXPLANATIONS) == set(SourceStatus)
    assert all(item.label and item.meaning and item.clears for item in STATUS_EXPLANATIONS.values())


def test_only_available_and_drifted_are_usable():
    assert USABLE_SOURCE_STATUSES == frozenset({SourceStatus.AVAILABLE, SourceStatus.DRIFTED})


def test_taxonomy_tables_report_drifted_with_its_own_explanation():
    statuses = taxonomy_tables(requirement_values=())["status"]
    assert statuses["Available"]["label"] == "Available"
    assert statuses["Drifted"]["label"] == "Drifted"
    assert "entry stage" in statuses["Drifted"]["meaning"]
    assert "entry stage" in statuses["Drifted"]["clears"]
