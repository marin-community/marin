# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-measure registered Datakit SFT sources and emit the Atlas inventory one load freezes.

The refresh re-runs the registration audit beside the data: it re-reads every
pinned stage, re-encodes the retained conversations, and records the mixing
summary, the deterministic PII scan, the seeded curriculum panel and the pinned
content-QC review on the receipt. The inventory step then projects the whole
Datakit SFT decision registry into Atlas source rows, which the release loader
writes into the frozen load.

Run in-region beside the source bucket. ``refresh`` writes one source's refreshed
receipt and its Phase 2c summary; ``inventory`` writes every source's Atlas row
and the inventory digest.
"""

import argparse
import json
from collections.abc import Iterable
from typing import Any

from finestore.sft import SftPreparationReceipt
from marin.datakit.sft_qc import ServeSftQcJudge
from marin.datakit.sft_sources import all_sft_registrations
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.secrets import require_secret
from verifyit.modes.grade_judge import JudgeConnection

from experiments.datakit.register_sft import refresh_sft_receipt
from infra.marina.apps.rl_data_catalog.sft_inventory import (
    AtlasSftSource,
    datakit_sft_inventory,
    read_sft_receipts,
    sft_inventory_digest,
)

DEFAULT_SCRATCH_PREFIX = "s3://marin-us-east-02a/marin/scratch/atlas-manager/sft-phase2c/20261229"
DEFAULT_JUDGE_BASE_URL = "https://api.together.xyz/v1"
DEFAULT_JUDGE_KEY = "TOGETHER_API_KEY"
ROW_PREFIX = "SFT-ROW "
INVENTORY_PREFIX = "SFT-INVENTORY "
SUMMARY_PREFIX = "SFT-SUMMARY "


def judge_connection(base_url: str, key_name: str) -> JudgeConnection:
    """The served reviewer endpoint, read from the job's mounted secrets."""
    return JudgeConnection(base_url, require_secret(key_name))


def receipt_summary(name: str, receipt: SftPreparationReceipt) -> dict[str, Any]:
    """The Phase 2c measurements one refreshed receipt recorded, for the release record."""
    mixing = receipt.mixing_stats
    qc = receipt.qc
    scan = receipt.pii_scan
    curriculum = receipt.curriculum_sample
    return {
        "registry_source": name,
        "status": receipt.status.value,
        "input_rows": receipt.input_rows,
        "chat_rows": receipt.chat_rows,
        "training_rows": receipt.training_rows,
        "dropped_rows": receipt.dropped_rows,
        "duplicate_dropped_rows": receipt.duplicate_dropped_rows,
        "training_tokens": receipt.training_tokens,
        "supervised_tokens": receipt.supervised_tokens,
        "mixing_stats": mixing.model_dump(mode="json") if mixing is not None else None,
        "pii_scan": (
            {
                "sample_size": scan.sample_size,
                "seed": scan.seed,
                "hit_count": len(scan.hits),
                "hits": [hit.model_dump(mode="json") for hit in scan.hits],
            }
            if scan is not None
            else None
        ),
        "qc": (
            {
                "verdict": str(qc.verdict),
                "reviewed": qc.reviewed,
                "inconclusive_count": qc.inconclusive_count,
                "issue_count": qc.issue_count,
                "judge_model": qc.judge_model,
                "judge_spec_id": qc.judge_spec_id,
                "findings": [finding.model_dump(mode="json") for finding in qc.findings],
            }
            if qc is not None
            else None
        ),
        "curriculum_sample": curriculum.model_dump(mode="json") if curriculum is not None else None,
    }


def archive_receipt(name: str, receipt: SftPreparationReceipt, scratch_prefix: str) -> None:
    """Copy the refreshed receipt and its measurements into the Phase 2c prefix."""
    root = prefix_join(scratch_prefix, name)
    destination = StoragePath(prefix_join(root, "receipt.json"))
    destination.parent.mkdirs()
    destination.write_bytes(receipt.model_dump_json(indent=2).encode() + b"\n")
    StoragePath(prefix_join(root, "phase2c.json")).write_text(
        json.dumps(receipt_summary(name, receipt), indent=2, sort_keys=True) + "\n"
    )


def row_payload(source: AtlasSftSource) -> dict[str, Any]:
    """One Atlas source row as the loader inserts it into a frozen load."""
    row = source.row()
    return {
        "id": row["id"],
        "status": source.declaration.status,
        "reason": row["reason"],
        "declaration": row["declaration"],
    }


def refreshed_receipts(names: Iterable[str], scratch_prefix: str, judge: ServeSftQcJudge) -> dict[str, bytes]:
    """Refresh each source's receipt and return the pinned bytes the registry now holds."""
    registrations = all_sft_registrations()
    refreshed: dict[str, bytes] = {}
    for name in names:
        registration = registrations[name]
        receipt = refresh_sft_receipt(registration.receipt_uri, qc_judge=judge)
        archive_receipt(name, receipt, scratch_prefix)
        print(SUMMARY_PREFIX + json.dumps(receipt_summary(name, receipt), sort_keys=True), flush=True)
        refreshed[name] = StoragePath(registration.receipt_uri).read_bytes()
    return refreshed


def show_panel(name: str) -> None:
    """Print the first conversations of a receipt's retained panel as the reviewer read them."""
    from finestore.sft_qc import SftConversation  # noqa: PLC0415 - diagnostic path

    registration = all_sft_registrations()[name]
    receipt = SftPreparationReceipt.model_validate_json(StoragePath(registration.receipt_uri).read_bytes())
    from marin.datakit.sft_registration import SftFileManifest, read_pinned  # noqa: PLC0415 - diagnostic path

    manifest = SftFileManifest.model_validate_json(read_pinned(receipt.output_manifest))
    for reference in manifest.files:
        with StoragePath(reference.uri).open("rb") as stream:
            import pyarrow.parquet as pq  # noqa: PLC0415 - diagnostic path

            batch = next(pq.ParquetFile(stream).iter_batches(batch_size=2))
            for row in batch.to_pylist():
                conversation = SftConversation(conversation_id=row["id"], messages=tuple(row["messages"]))
                print(json.dumps({"id": row["id"], "chars": len(conversation.text), "text": conversation.text[:1200]}))
        break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("refresh", "inventory", "panel"), required=True)
    parser.add_argument("--scratch-prefix", default=DEFAULT_SCRATCH_PREFIX)
    parser.add_argument("--source", help="One registry source to refresh; defaults to every registration")
    parser.add_argument("--judge-base-url", default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-key", default=DEFAULT_JUDGE_KEY)
    parser.add_argument("--no-judge", action="store_true", help="Refresh measurements without a content review")
    parser.add_argument("--inventory-out", help="Write the printed inventory to this path")
    args = parser.parse_args(argv)

    names = [args.source] if args.source else sorted(all_sft_registrations())
    if args.mode == "panel":
        show_panel(names[0])
        return 0
    judge = None if args.no_judge else ServeSftQcJudge(judge_connection(args.judge_base_url, args.judge_key))
    if args.mode == "refresh":
        refreshed_receipts(names, args.scratch_prefix, judge)
        return 0
    registrations = all_sft_registrations()
    receipts = read_sft_receipts(registrations, lambda uri: StoragePath(uri).read_bytes())
    sources = datakit_sft_inventory(receipts)
    digest = sft_inventory_digest(sources)
    rows = [row_payload(source) for source in sources]
    for row in rows:
        print(ROW_PREFIX + json.dumps(row, sort_keys=True), flush=True)
    print(INVENTORY_PREFIX + json.dumps({"sft_inventory_sha256": digest, "count": len(rows)}), flush=True)
    if args.inventory_out:
        destination = StoragePath(args.inventory_out)
        destination.parent.mkdirs()
        destination.write_text(
            json.dumps({"sft_inventory_sha256": digest, "rows": rows}, indent=2, sort_keys=True) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
