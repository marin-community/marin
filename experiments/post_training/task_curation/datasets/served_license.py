# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolved license receipts for the Atlas-served release pins.

The served catalog rows resolved their stage-0 license evidence against the pins
these declarations consume. Carrying that receipt keeps a declaration's license
component identical to the served source instead of resolving a new receipt for
the same release. A receipt that stops describing the declaration's pin fails at
declaration build, so a pin bump cannot silently pair a source with stale
evidence.
"""

import json
from functools import cache
from pathlib import Path

from finestore.rl.licenses import LicenseReceipt

from experiments.post_training.task_curation.source import PinnedReference

RECEIPT_DOCUMENT = Path(__file__).with_name("served_license_receipts.json")


@cache
def _served_receipt(source_id: str) -> LicenseReceipt:
    documents = json.loads(RECEIPT_DOCUMENT.read_text())
    return LicenseReceipt.model_validate(documents[source_id])


def served_license_receipt(source_id: str, dataset: PinnedReference) -> LicenseReceipt:
    """Return the served receipt that resolves the declaration's exact dataset pin."""
    receipt = _served_receipt(source_id)
    if (receipt.source_id, receipt.dataset_id, receipt.revision) != (source_id, dataset.name, dataset.revision):
        raise ValueError(f"Served license receipt does not describe {source_id} at {dataset.name}@{dataset.revision}")
    return receipt
