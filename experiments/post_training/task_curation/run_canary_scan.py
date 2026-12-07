# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Scan a staged task population at its pin for the Terminal-Bench canary.

The Terminal-Bench canary is a literal marker upstream benchmark tasks embed in their
environment files (``# Terminal-Bench Canary String, DO NOT REMOVE:`` followed by
``terminal-bench-canary GUID <uuid>``). A staged population whose tasks carry the
marker would leak benchmark data into training corpora, so a source pinned to such a
population holds a ``CONTAMINATION_RISK`` claim until the exposure is recorded with
evidence: this scan is that evidence. It decodes every task's inline resources and
docker build files (the bytes a sandbox guest receives) and matches the canary
marker, so the receipt holds what a training corpus would actually train on — the
staged task payload, not only the rendered conversation text.

The scan runs in-region (same region as the pinned population's object storage), at a
landed marin revision, and writes its receipt through rigging's StoragePath. The
receipt records the population's identity, the count of tasks scanned, the tasks that
carry the marker, and the distinct GUIDs found, so an auditor can re-verify the claim
at the same pin.
"""

import argparse
import base64
import hashlib
import io
import json
import re
from collections.abc import Iterator

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

CANARY_MARKER = "terminal-bench-canary"
"""The literal marker upstream tasks embed beside the marker comment line."""
MARKER_HEADING = "Terminal-Bench Canary String"
"""The comment heading the upstream canary block carries."""
GUID_PATTERN = re.compile(rf"{CANARY_MARKER}\s+GUID\s+([0-9a-fA-F-]+)")
"""The canary marker with its GUID, as the upstream files write it."""


def _decoded_payloads(document: dict) -> Iterator[bytes]:
    """Every inline base64 payload a sandbox guest receives from one TaskSpec."""
    stack = [document]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            content = node.get("content_base64")
            if isinstance(content, str):
                try:
                    yield base64.b64decode(content)
                except (ValueError, TypeError):
                    continue
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def scan_population(population: StoragePath) -> dict:
    """The canary scan of one staged population at its pin.

    ``population`` is the population's ``specs`` directory (the frozen TaskSpec
    parquet shards). Returns the receipt body: the counts, the flagged task ids,
    and the distinct GUIDs.
    """
    parts = sorted(StoragePath(f"{population}/part-*.parquet").glob(), key=str)
    if not parts:
        raise ValueError(f"No spec parquet parts under {population}")

    scanned = 0
    flagged: list[str] = []
    guids: set[str] = set()
    for part in parts:
        table = pq.read_table(io.BytesIO(part.read_bytes()))
        ids = table.column("id").to_pylist()
        specs = table.column("task_spec").to_pylist()
        for task_id, spec_text in zip(ids, specs, strict=True):
            scanned += 1
            document = json.loads(spec_text)
            blob = b"\n".join(_decoded_payloads(document))
            if CANARY_MARKER.encode() in blob:
                flagged.append(task_id)
                guids.update(g.lower() for g in GUID_PATTERN.findall(blob.decode(errors="replace")))
    return {"scanned_tasks": scanned, "flagged_tasks": len(flagged), "task_ids": flagged, "guids": sorted(guids)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser._action_groups.reverse()
    parser.add_argument("--source-id", required=True, help="The Atlas source id for the receipt.")
    parser.add_argument(
        "--population", required=True, help="The pinned population's specs directory (object storage URI)."
    )
    parser.add_argument("--receipt", required=True, help="The receipt output URI (object storage).")
    args = parser.parse_args()

    configure_coreweave_s3()
    specs = StoragePath(args.population)
    artifact = json.loads((specs.parent / ".artifact.json").read_bytes())
    population = artifact.get("result", artifact)
    scan = scan_population(specs)

    receipt = {
        "source_id": args.source_id,
        "dataset_id": population["dataset_id"],
        "revision": population["dataset_revision"],
        "population_version": population["source_version"],
        "converter_revision": population["converter_revision"],
        "task_count": population["task_count"],
        "canary_marker": scan["flagged_tasks"] > 0,
        "terminal_bench_marker": scan["flagged_tasks"] > 0,
        "scanned_tasks": scan["scanned_tasks"],
        "flagged_tasks": scan["flagged_tasks"],
        "task_ids": scan["task_ids"],
        "guids": scan["guids"],
        "marker_heading": MARKER_HEADING,
        "canary_string": CANARY_MARKER,
    }
    payload = json.dumps(receipt, indent=1) + "\n"
    StoragePath(args.receipt).write_bytes(payload.encode())
    digest = hashlib.sha256(payload.encode()).hexdigest()
    print(json.dumps({"receipt_uri": args.receipt, "sha256": digest, **scan}, indent=1))


if __name__ == "__main__":
    main()
