# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report every SFT registration receipt beside the bucket, with the license its pin states.

The registry records what a receipt does not carry: the license the pinned card
states and the receipt's location. This report pairs each receipt under the
registry prefix with the license ``sft_license_audit.py`` read at the same pin and
with the populations the receipt measured, so a registration is declared from
pinned evidence and from the registry's own weight for the source instead of a
remembered claim or an unexamined row count. A receipt whose measured training
tokens fall well below the source's declared rough token count is printed as an
under-weight row: its registration needs re-running before it is declared.

Run beside the source bucket; ``--audit`` names the archive the license audit wrote.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from finestore.sft import SftPreparationReceipt
from marin.datakit.sft_sources import (
    SFT_RECEIPT_PREFIX,
    all_sft_registrations,
    all_sft_sources,
    primary_source_pin,
)
from rigging.filesystem.storage_path import StoragePath

DEFAULT_AUDIT = (
    "s3://marin-us-east-02a/marin/scratch/atlas-manager/sft-251-backfill/20261229/sft-license-audit-final.json"
)
ROW_PREFIX = "SFT-RECEIPT "
SUMMARY_PREFIX = "SFT-RECEIPT-SUMMARY "
UNDER_WEIGHT_RATIO = 0.5
"""A receipt measuring less than this share of its source's rough token count is reported."""


@dataclass(frozen=True)
class StoredReceipt:
    """One receipt with the location the registry would declare for it."""

    uri: str
    receipt: SftPreparationReceipt


def audit_rows(audit_uri: str) -> dict[str, dict[str, Any]]:
    """The license audit's row for every source it read."""
    archive = json.loads(StoragePath(audit_uri).read_bytes())
    return {row["registry_source"]: row for row in archive["rows"]}


def stored_receipts(prefix: str) -> dict[str, StoredReceipt]:
    """Every receipt under *prefix*, keyed by the source it registers."""
    pattern = str(StoragePath.parse(prefix) / "*" / "receipt.json")
    found: dict[str, StoredReceipt] = {}
    for path in StoragePath(pattern).glob():
        receipt = SftPreparationReceipt.model_validate_json(path.read_bytes())
        if receipt.registry_source in found:
            raise ValueError(f"Two receipts register one source: {receipt.registry_source}")
        found[receipt.registry_source] = StoredReceipt(uri=str(path), receipt=receipt)
    return found


def receipt_row(name: str, stored: StoredReceipt, audit: dict[str, Any], registered: bool) -> dict[str, Any]:
    """One receipt's license and populations, with the share of the source's rough token count it measured."""
    receipt = stored.receipt
    source = all_sft_sources()[name]
    pin = primary_source_pin(name)
    if pin is not None and (receipt.input.repository, receipt.input.revision) != pin:
        raise ValueError(f"{name}: receipt covers another dataset pin than the source downloads")
    declared = source.rough_token_count_b * 1e9
    return {
        "registry_source": name,
        "registered": registered,
        "repository": receipt.input.repository,
        "revision": receipt.input.revision,
        "receipt_uri": stored.uri,
        "declared_license": audit.get("declared_license"),
        "license_name": audit.get("license_name"),
        "license_verdict": audit.get("verdict"),
        "status": receipt.status.value,
        "input_rows": receipt.input_rows,
        "chat_rows": receipt.chat_rows,
        "training_rows": receipt.training_rows,
        "dropped_rows": receipt.dropped_rows,
        "duplicate_dropped_rows": receipt.duplicate_dropped_rows,
        "training_tokens": receipt.training_tokens,
        "supervised_tokens": receipt.supervised_tokens,
        "rough_token_count_b": source.rough_token_count_b,
        "share_of_rough_tokens": round(receipt.training_tokens / declared, 3) if declared else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default=DEFAULT_AUDIT, help="Archive the pinned-card license audit wrote.")
    parser.add_argument("--receipt-prefix", default=SFT_RECEIPT_PREFIX)
    parser.add_argument("--sources", nargs="*", help="Registry sources to report; defaults to every receipt found.")
    args = parser.parse_args(argv)

    audit = audit_rows(args.audit)
    stored = stored_receipts(args.receipt_prefix)
    names = args.sources or sorted(stored)
    missing = [name for name in names if name not in stored]
    if missing:
        raise SystemExit(f"No receipt under {args.receipt_prefix}: {missing}")
    registered = all_sft_registrations()
    rows = [receipt_row(name, stored[name], audit.get(name, {}), name in registered) for name in names]
    for row in rows:
        print(ROW_PREFIX + json.dumps(row, sort_keys=True), flush=True)

    under_weight = [
        row["registry_source"]
        for row in rows
        if row["share_of_rough_tokens"] is not None and row["share_of_rough_tokens"] < UNDER_WEIGHT_RATIO
    ]
    summary = {
        "sources": len(rows),
        "registered": sum(row["registered"] for row in rows),
        "training_rows": sum(row["training_rows"] for row in rows),
        "training_tokens": sum(row["training_tokens"] for row in rows),
        "declared_licenses": dict(Counter(str(row["declared_license"]) for row in rows)),
        "license_verdicts": dict(Counter(str(row["license_verdict"]) for row in rows)),
        "under_weight": under_weight,
    }
    print(SUMMARY_PREFIX + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
