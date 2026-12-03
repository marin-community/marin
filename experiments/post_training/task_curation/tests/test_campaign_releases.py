# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Campaign-release inventory entries pin the releases their evidence describes."""

from experiments.post_training.task_curation.datasets.campaign_releases import MATHTIR_DEDUP_REPO, sources
from experiments.post_training.task_curation.sources import all_sources


def test_release_evidence_lives_inside_the_pinned_release():
    """A campaign release's quality evidence must be readable from its own pinned tree."""
    for source in sources():
        dataset, qc = source.dataset, source.info.independent_qc
        if dataset is None or dataset.revision is None or qc is None:
            continue
        assert qc.evidence_url.startswith(dataset.url.replace("/tree/", "/blob/", 1)), source.info.id


def test_math_tir_dedup_entry_pins_a_resolvable_release():
    """The de-duplicated math_tir release passes the catalog's immutable-pin validation.

    ``current_release`` builds a ``DatasetRelease`` from the pinned dataset, so a
    mutable or mistyped revision fails here instead of at catalog publication.
    The entry stays pipeline-less: the release's admission lives in the release
    itself and must not be re-converted.
    """
    source = next(entry for entry in sources() if entry.dataset and entry.dataset.name == MATHTIR_DEDUP_REPO)
    assert source.pipeline is None
    release = source.current_release
    assert (release.repo, release.revision) == (source.dataset.name, source.dataset.revision)


def test_math_tir_dedup_release_backs_exactly_one_catalog_entry():
    """The survivor release is one catalog population, distinct from the still-converted blend.

    Both derive from the same upstream component, so a shared dataset pin would
    put one release under two catalog identities.
    """
    catalog = all_sources()
    pinned = [source for source in catalog.values() if source.dataset and source.dataset.name == MATHTIR_DEDUP_REPO]
    assert len(pinned) == 1 and pinned[0].pipeline is None
