# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolved license receipts for the Atlas-served release pins.

The served catalog rows resolved their stage-0 license evidence against the pins
these declarations consume. Carrying that receipt keeps a declaration's license
component identical to the served source instead of resolving a new receipt for
the same release.
"""

import json
from functools import cache
from pathlib import Path

from finestore.rl.licenses import LicenseReceipt

RECEIPT_DOCUMENT = Path(__file__).with_name("served_license_receipts.json")


@cache
def served_license_receipt(source_id: str) -> LicenseReceipt:
    """Return the resolved license receipt recorded for one served source."""
    documents = json.loads(RECEIPT_DOCUMENT.read_text())
    return LicenseReceipt.model_validate(documents[source_id])
