# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ScienceCUA's declared ScienceBoard-Verified benchmark."""

from experiments.post_training.task_curation.datasets import sciencecua
from experiments.post_training.task_curation.sources import all_sources, runnable_sources


def test_the_source_passes_the_license_gate_at_its_pinned_revision():
    """The receipt must bind to the declaration's own id, dataset and revision to clear ingest."""
    all_sources()[sciencecua.SCIENCECUA_SOURCE_ID].require_license()


def test_the_declaration_stays_out_of_campaign_execution():
    """A source whose guest environment is not servable is visible in the catalog and never launched."""
    source = all_sources()[sciencecua.SCIENCECUA_SOURCE_ID]
    assert source.declaration.pipeline is None
    # The projection derives the status, so a recipe-less source serves Inventory and the note may
    # not promise a pending label the catalog cannot produce.
    assert source.declaration.status == "Inventory"
    assert source.name not in runnable_sources()
