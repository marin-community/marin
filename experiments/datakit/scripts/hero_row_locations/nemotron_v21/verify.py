# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read back sealed locator artifacts and independently check frozen coverage."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .provider_locators import (
    MAX_INDEX_BYTES,
    MAX_OUTPUT_BYTES,
    MAX_SOURCE_MARKER_BYTES,
    load_run,
    read_and_verify_payload,
    read_file_report,
)
from .uuid_index import download, pinned_json, read_bytes, require, sha256


def verify_probe(run, file_index=0):
    require(0 <= file_index < len(run.manifest.files), "Probe file index outside frozen inventory")
    file = run.inventory["files"][file_index]
    marker, digest, proof = read_file_report(run, file)
    rows = read_and_verify_payload(run, file, proof)
    require(proof["provider_range_response_body_bytes"] > 0, "Probe has no provider transfer proof")
    return {
        "verified": True,
        "source": run.inventory["source"],
        "locator_binding_sha256": run.binding_sha,
        "marker": marker,
        "marker_sha256": digest,
        "provider_rows": proof["provider_rows"],
        "witnesses": len(rows),
        "selected_main_witnesses": proof["selected_main_provider_rows"],
        "transport_bytes": proof["provider_range_response_body_bytes"],
        "output_sha256": proof["matches_sha256"],
    }


def verify_source(run, *, marker_sha256=None):
    marker = run.output + "/_complete.json"
    raw = read_bytes(marker, MAX_SOURCE_MARKER_BYTES)
    digest = sha256(raw)
    if marker_sha256 is not None:
        require(digest == marker_sha256, "Source marker does not match its pinned digest")
    payload = json.loads(raw)
    inventory = run.inventory
    require(
        all(payload[key] == value for key, value in run.binding.items())
        and payload["locator_binding_sha256"] == run.binding_sha
        and payload["complete_source_locators"] is True
        and payload["selected_occurrences"] == inventory["selected_occurrences"]
        and payload["physical_witnesses"] == inventory["historical_physical_matching_rows"]
        and payload["provider_rows"] == inventory["provider_rows"]
        and payload["provider_files"] == inventory["provider_files"]
        and payload["every_provider_file_verified"] is True
        and payload["exact_selected_main_uuid_coverage"] is True
        and payload["historical_selected_multiset_verified"] is True
        and payload["text_read"] is False
        and payload["vector_payload_bytes_read"] == 0,
        "Source seal differs from frozen plan or independent coverage gate",
    )
    source = payload["source_manifest"]
    index = payload["locator_index"]
    require(
        source["sha256"] == run.manifest.sha256
        and source["path"] == f"{run.output}/sha256={source['sha256']}/manifest.json"
        and 0 < source["size"] <= MAX_OUTPUT_BYTES
        and sha256(read_bytes(source["path"], source["size"])) == run.manifest.sha256,
        "Source manifest bytes differ from pinned file ordering",
    )
    require(
        index["path"] == f"{run.output}/sha256={index['sha256']}/locators.sqlite",
        "Locator index lies outside its content-addressed path",
    )
    files = payload["files"]
    require(len(files) == inventory["provider_files"], "Source seal omits file receipts")
    for observed, planned in zip(files, inventory["files"], strict=True):
        prefix = run.output + f"/files/{planned['index']:06d}"
        output = observed["output"]
        require(
            observed["index"] == planned["index"]
            and observed["provider_rows"] == planned["expected_provider_rows"]
            and observed["physical_witnesses"] == planned["expected_physical_matching_rows"]
            and observed["distinct_selected_ids"] == planned["expected_distinct_selected_ids"]
            and observed["selected_id_set_sha256"] == planned["expected_selected_id_set_sha256"]
            and observed["marker"] == prefix + "/_complete.json"
            and output["path"] == prefix + f"/sha256={output['sha256']}/locators.parquet",
            f"Source seal file entry differs from frozen plan: {planned['index']}",
        )
    require(
        sum(file["selected_main_provider_rows"] for file in files) == payload["selected_main_provider_rows"]
        and payload["selected_main_distinct_uuids"] == run.uuid["summary"]["main_provider_uuids"],
        "Selected-main source totals differ from file receipts or audited UUID index",
    )
    with TemporaryDirectory(prefix="hero-native-source-readback-") as work:
        path = Path(work) / "locators.sqlite"
        download(index["path"], path, index["size"], index["sha256"], MAX_INDEX_BYTES)
        distinct = payload["distinct_selected_ids"]
        physical = payload["physical_witnesses"]
        require(
            distinct == run.uuid["historical_distinct_ids"]
            and payload["alternate_physical_witnesses"] == physical - distinct,
            "Distinct identity or alternative coverage differs from frozen UUID proof",
        )
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
            require(
                database.execute("SELECT sha256 FROM catalog").fetchone() == (run.manifest.sha256,)
                and database.execute("SELECT sha256 FROM native_binding").fetchone() == (run.uuid["binding_sha256"],)
                and database.execute("SELECT COUNT(*),SUM(match_count),SUM(is_main) FROM documents").fetchone()
                == (distinct, physical, distinct)
                and database.execute("SELECT COUNT(*) FROM alternatives").fetchone() == (physical - distinct,)
                and database.execute("SELECT COUNT(*) FROM chunks").fetchone() == (len(files),)
                and database.execute("SELECT COUNT(*) FROM native_progress").fetchone() == (0,)
                and database.execute("PRAGMA quick_check").fetchone() == ("ok",),
                "Independent SQLite index readback failed",
            )
    return {
        "verified": True,
        "source": inventory["source"],
        "source_sha256": inventory["source_sha256"],
        "plan_sha256": inventory["plan_sha256"],
        "production_plan_sha256": run.plan_sha256,
        "locator_binding_sha256": run.binding_sha,
        "marker": marker,
        "marker_sha256": digest,
        "source_manifest": source,
        "locator_index": payload["locator_index"],
        "selected_occurrences": payload["selected_occurrences"],
        "selected_main_provider_rows": payload["selected_main_provider_rows"],
        "selected_main_distinct_uuids": payload["selected_main_distinct_uuids"],
        "distinct_selected_ids": payload["distinct_selected_ids"],
        "physical_witnesses": payload["physical_witnesses"],
        "alternate_physical_witnesses": payload["alternate_physical_witnesses"],
        "provider_files": payload["provider_files"],
        "provider_rows": payload["provider_rows"],
        "exact_selected_main_uuid_coverage": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "source"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--uuid-marker", required=True)
    parser.add_argument("--uuid-marker-sha256", required=True)
    parser.add_argument("--uuid-audit-sha256", required=True)
    parser.add_argument("--probe-file", type=int, default=0)
    parser.add_argument("--source-marker", help="Exact source marker URI when verifying an already sealed artifact")
    parser.add_argument("--source-marker-sha256")
    args = parser.parse_args()
    require(
        bool(args.source_marker) == bool(args.source_marker_sha256),
        "Specify both source marker URI and digest to verify an existing seal",
    )
    historical_worker_sha = None
    if args.source_marker:
        require(args.mode == "source", "Existing source markers apply only to full source verification")
        marker = pinned_json(args.source_marker, args.source_marker_sha256, MAX_SOURCE_MARKER_BYTES)
        historical_worker_sha = marker["worker_sha256"]
    run = load_run(
        args.plan,
        args.plan_sha256,
        args.source,
        args.uuid_marker,
        args.uuid_marker_sha256,
        args.uuid_audit_sha256,
        historical_worker_sha=historical_worker_sha,
    )
    if args.mode == "probe":
        report = verify_probe(run, args.probe_file)
    else:
        if args.source_marker:
            require(
                args.source_marker == run.output + "/_complete.json", "Source marker lies outside the bound output root"
            )
        report = verify_source(run, marker_sha256=args.source_marker_sha256)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
