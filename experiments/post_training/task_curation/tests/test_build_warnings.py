# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build ownership inventory covers intake independently of admission gates."""

from experiments.post_training.task_curation.release_stages.build_warnings import pending_warnings
from experiments.post_training.task_curation.source_owners import SOURCE_OWNERS


def test_pending_inventory_keeps_unowned_intake_and_owner_of_record():
    owned = next(iter(SOURCE_OWNERS))
    intake = [
        {"id": owned, "status": "Pending"},
        {"id": "Fixture:unowned", "status": "Pending"},
        {"id": "Fixture:excluded", "status": "Excluded"},
        {"id": "Fixture:available", "status": "Available"},
        {"id": "Fixture:unowned", "status": "Pending"},
    ]
    inventory = pending_warnings({}, intake)
    assert {row.source_id: row.owner for row in inventory} == {
        owned: SOURCE_OWNERS[owned].owner,
        "Fixture:unowned": "UNOWNED",
        "Fixture:available": "UNOWNED",
    }
    assert all(row.question == "does someone own this?" for row in inventory)
