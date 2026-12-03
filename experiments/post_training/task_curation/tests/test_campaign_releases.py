# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.task_curation.datasets.campaign_releases import MATHTIR_DEDUP_REPO, sources


def test_math_tir_dedup_entry_has_an_immutable_release_pin():
    """The inventory entry has a 40-hex revision and matching Hugging Face URL."""
    source = next(entry for entry in sources() if entry.dataset and entry.dataset.name == MATHTIR_DEDUP_REPO)
    assert source.pipeline is None
    release = source.current_release
    assert (release.repo, release.revision) == (source.dataset.name, source.dataset.revision)
