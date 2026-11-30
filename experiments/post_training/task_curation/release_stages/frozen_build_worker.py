# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate frozen declarations with the attested metadata proof readers."""

import argparse
import contextlib
import json
import subprocess
from pathlib import Path

import finestore.rl.curation
import taskcompendium.models
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.task_curation import sources
from experiments.post_training.task_curation.release_stages import build_gate, reverification_ownership
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence")
    args = parser.parse_args()
    root = args.root.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if revision != args.revision:
        raise ValueError("Frozen admission worker is at another data revision")
    for module in (sources, finestore.rl.curation, taskcompendium.models):
        Path(module.__file__).resolve().relative_to(root)
    Path(build_gate.__file__).resolve().relative_to(Path(__file__).resolve().parent)
    Path(reverification_ownership.validate_creation_discovery.__code__.co_filename).resolve().relative_to(
        Path(__file__).resolve().parent
    )
    configure_coreweave_s3()
    log = args.output.with_suffix(".log")
    evidence = ArtifactRef.model_validate_json(args.evidence) if args.evidence else None
    with log.open("w") as stream, contextlib.redirect_stdout(stream):
        report = build_gate.build_gate(args.release, evidence, root, receipt_root=None)
        declared = {
            source.info.id: source.declaration.model_dump(mode="json") for source in sources.all_sources().values()
        }
    # The maintained gate emits its final typed admission document last.
    document = None
    with log.open() as stream:
        for line in stream:
            if line.startswith('{"blocked":'):
                document = json.loads(line)
    if document is None or document["drift"] != report.model_dump(mode="json"):
        raise ValueError("Frozen admission worker returned inconsistent measurements")
    document["frozen_declarations"] = declared
    args.output.write_text(json.dumps(document))


if __name__ == "__main__":
    main()
