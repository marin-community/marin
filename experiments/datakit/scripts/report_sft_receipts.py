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
from marin.datakit.sft_registration import qualification_implementation_sha256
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
STALE_PREFIX = "SFT-RECEIPT-STALE "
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


RECEIPT_DEPTH = 6
"""Registry keys nest as deep as their slashes, so a receipt sits under as many directories."""


def stored_receipts(prefix: str) -> dict[str, list[StoredReceipt]]:
    """Every receipt under *prefix*, grouped by the source it registers.

    A step's output directory is named after the registry key, so a key with slashes puts
    its receipt that many levels down. A source re-registered under later code leaves the
    receipt of its earlier attempt behind, so one source can hold several; the caller picks
    the live one.
    """
    root = StoragePath.parse(prefix)
    found: dict[str, list[StoredReceipt]] = {}
    for depth in range(1, RECEIPT_DEPTH + 1):
        pattern = root
        for _ in range(depth):
            pattern = pattern / "*"
        for path in (pattern / "receipt.json").glob():
            receipt = SftPreparationReceipt.model_validate_json(path.read_bytes())
            found.setdefault(receipt.registry_source, []).append(StoredReceipt(uri=str(path), receipt=receipt))
    return found


def live_receipts(prefix: str) -> tuple[dict[str, StoredReceipt], dict[str, list[str]]]:
    """The receipt each source's current pipeline wrote, and the sources that only hold older ones.

    A registered source's receipt is the one its declaration pins. An unregistered source
    is live only when exactly one receipt under *prefix* was written by the current
    implementation; an earlier attempt's receipt is evidence for code the tree no longer
    carries, so it is reported beside the source rather than served as its registration.
    """
    registrations = all_sft_registrations()
    current = qualification_implementation_sha256()
    live: dict[str, StoredReceipt] = {}
    stale: dict[str, list[str]] = {}
    for name, stored in stored_receipts(prefix).items():
        if name in registrations:
            declared = registrations[name].receipt_uri
            pinned = next((candidate for candidate in stored if candidate.uri == declared), None)
            live[name] = pinned or StoredReceipt(
                uri=declared, receipt=SftPreparationReceipt.model_validate_json(StoragePath(declared).read_bytes())
            )
            continue
        newest = [candidate for candidate in stored if candidate.receipt.implementation_sha256 == current]
        if len(newest) == 1:
            live[name] = newest[0]
        else:
            stale[name] = sorted(candidate.uri for candidate in stored)
    return live, stale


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
    stored, stale = live_receipts(args.receipt_prefix)
    for name, uris in sorted(stale.items()):
        print(STALE_PREFIX + json.dumps({"registry_source": name, "receipts": uris}, sort_keys=True), flush=True)
    names = args.sources or sorted(stored)
    missing = [name for name in names if name not in stored]
    if missing:
        raise SystemExit(f"No live receipt under {args.receipt_prefix}: {missing}")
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
        "stale_receipts": sorted(stale),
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
