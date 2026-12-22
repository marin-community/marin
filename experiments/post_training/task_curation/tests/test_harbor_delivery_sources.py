# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Harbor root-delivery and native-package sources stay available under their served identifiers."""

import pytest

from experiments.post_training.task_curation.sources import all_sources, runnable_sources

SERVED_IDS = (
    "FWeindel:validated-tasks/facet_v2",
    "FWeindel:validated-tasks/facet_v3",
    "FWeindel:validated-tasks/fineenvs_v2",
    "FWeindel:validated-tasks/fineenvs_v3",
    "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified",
    "OpenAthena:pdbthink-coordinate-tasks",
    "RST:laion/rts-1k-rootless-apptainer",
)


@pytest.fixture(scope="module")
def catalog():
    return all_sources(), runnable_sources()


@pytest.mark.parametrize("source_id", SERVED_IDS)
def test_harbor_delivery_source_matches_its_served_identifier(catalog, source_id):
    sources, runnable = catalog
    source = sources[source_id]
    assert source.declaration.status == "Available"
    assert source.declaration.id == source_id
    assert runnable[source.name].info.id == source_id
