# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from finestore.rl.licenses import LicenseClass, require_license
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.datasets import atlas_license_backfill as backfill
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
)
from experiments.post_training.task_curation.sources import all_sources


def test_backfilled_sources_satisfy_the_license_gate_at_their_pinned_release():
    sources = all_sources()
    for source_id in backfill.LICENSES:
        source = sources[source_id]
        dataset = source.dataset
        receipt = source.info.license_receipt
        assert receipt is not None, source_id
        assert receipt.classification is LicenseClass.PERMISSIVE, source_id
        assert dataset is not None, source_id
        require_license(
            receipt,
            source_id,
            dataset.name,
            dataset.revision,
            "eval" if "eval" in source.info.tags else "train",
            ban=None,
        )


def test_attach_refuses_a_table_entry_from_another_pin():
    info = SourceInfo(
        origin=SourceOrigin.TASKTROVE,
        upstream_dataset="laion__stackexchange-unix-sandboxes-verified-v2",
        upstream_name="laion/nemotron-gym-instruction-following-v3",
        build_path="Task Trove",
        data_restriction=DataRestriction.OPEN,
        dataset=SourceReference("open-thoughts/TaskTrove", "0" * 40, "https://example.invalid"),
    )
    with pytest.raises(ValueError, match="names pin"):
        backfill.attach_license_receipts([RlDataSource(info=info)])
