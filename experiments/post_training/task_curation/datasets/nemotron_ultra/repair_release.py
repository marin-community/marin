# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write a repaired Nemotron Ultra blend release.

Follows ``swe_rebench_v2/repair_release.py``: read the pinned blend JSONL, verify each source
file's digest, apply the same ``repair_blend_row`` the converter currently applies, and write a
release that refuses to overwrite an existing file. Publishing the written files and pinning them in
``components.py`` is a separate, coordinator-registered step; until then the converter applies the
repairs per row.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.post_training.task_curation.datasets.nemotron_ultra.repairs import repair_blend_row


def repaired_lines(source: Path) -> tuple[list[str], list[dict]]:
    """The repaired rows and a manifest entry for each changed row."""
    lines = []
    changes = []
    for index, line in enumerate(source.read_text().splitlines()):
        row = json.loads(line)
        repaired, applied = repair_blend_row(row)
        lines.append(json.dumps(repaired, ensure_ascii=False))
        if applied:
            changes.append(
                {
                    "row": index,
                    "component": row.get("dataset") or row.get("agent_ref", {}).get("name"),
                    "changes": [change.model_dump(mode="json") for change in applied],
                }
            )
    return lines, changes


def repair_release(source: Path, destination: Path, *, expected_sha256: str) -> None:
    """Write the repaired JSONL beside a manifest, refusing to overwrite an existing release."""
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"{source} differs from the pinned blend file")
    manifest = destination.with_suffix(".manifest.json")
    if destination.exists() or manifest.exists():
        raise FileExistsError(f"Refusing to overwrite existing release: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines, changes = repaired_lines(source)
    with NamedTemporaryFile("w", dir=destination.parent, prefix=f".{destination.name}.", delete=False) as handle:
        handle.write("\n".join(lines) + "\n")
        temporary = Path(handle.name)
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    manifest.write_text(
        json.dumps({"source_sha256": expected_sha256, "rows": len(lines), "changes": changes}, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the pinned blend JSONL")
    parser.add_argument("destination", type=Path, help="the repaired release to create")
    parser.add_argument("--sha256", required=True, help="the pinned source digest")
    args = parser.parse_args()
    repair_release(args.source, args.destination, expected_sha256=args.sha256)


if __name__ == "__main__":
    main()
