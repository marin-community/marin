# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned `atlas-license-v2` receipts for catalog sources, bound to the pin their declaration uses.

Each receipt carries primary evidence only: the documents a resolution at the declared
``dataset_id@revision`` fetched, their SHA-256 and the quoted lines the classifier read. The TaskTrove
entries hold the TaskTrove card evidence fetched at ``open-thoughts/TaskTrove``'s declared revision,
plus the coordinator decisions already recorded for that exact pin; the workplace entry is the
receipt resolved for exactly the prepared-image pin its declaration names; the rest are the cards,
README licence sections and licence files served at each declaration's own pin, the licence a payload
URL's repository serves at the commit that URL names, or — where a wrapper's card states the exact
origin revision it repackaged — that origin's licence under ``resolved_source``/``wrapper_chain``.

`all_sources` binds every receipt here to the declaration with that id, so covering a new source is a
receipt entry rather than an edit in each dataset family. Receipts are provenance, never policy: a
source whose evidence this file does not cover keeps no receipt, and stage 1 fails closed for it.
"""

import json
from pathlib import Path

from finestore.rl.licenses import LicenseReceipt

RECEIPTS_FILE = Path(__file__).with_name("pending_license_receipts.json")

PINNED_LICENSE_RECEIPTS: dict[str, LicenseReceipt] = {
    source_id: LicenseReceipt.model_validate(row) for source_id, row in json.loads(RECEIPTS_FILE.read_text()).items()
}
