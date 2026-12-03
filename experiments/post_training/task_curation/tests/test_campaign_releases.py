# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.task_curation.catalog_snapshot import publish_catalog
from experiments.post_training.task_curation.datasets.campaign_releases import MATHTIR_DEDUP_REPO, sources
from experiments.post_training.task_curation.tests.test_catalog_publication import record_attempt, selected_sources


def test_math_tir_dedup_release_pin_survives_catalog_publication(tmp_path):
    """The de-duplicated math_tir release pin round-trips through catalog publication.

    Publishing the campaign-release entry and reading the catalog snapshot back
    must return the pinned repository and revision, so a catalog reader selects
    the release this entry names rather than a drifted or defaulted pin.
    """
    source = next(entry for entry in sources() if entry.dataset and entry.dataset.name == MATHTIR_DEDUP_REPO)
    root = str(tmp_path / "production")
    record_attempt(root, source, "mathtir-dedup", "2026-12-03T10:00:00Z", "mathtir-key")
    publish_catalog(root, "mathtir-dedup", [source])
    row = selected_sources(root)[source.info.id]
    assert (row.declaration.dataset_id, row.declaration.dataset_revision) == (
        MATHTIR_DEDUP_REPO,
        source.dataset.revision,
    )
    assert row.declaration.url == source.dataset.url
