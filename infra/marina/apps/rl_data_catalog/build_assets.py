# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build Atlas assets into an explicit application directory."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

STATUS_EXTRAS = "dist/measurements/source-status-extras.json"
CONSUMER_EVIDENCE = "server/consumer_evidence.py"
GENERATED_ASSETS = (
    STATUS_EXTRAS,
    CONSUMER_EVIDENCE,
    "dist/transcript.js",
    "dist/transcript.css",
)


def build_assets(checkout: Path, output: Path) -> None:
    """Write status evidence and shared assets only under the explicit output directory."""
    output = output.resolve()
    for relative in GENERATED_ASSETS:
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.post_training.task_curation.source_status",
            "--output",
            str(output / STATUS_EXTRAS),
            "--consumer-output",
            str(output / CONSUMER_EVIDENCE),
        ],
        cwd=checkout,
        check=True,
        capture_output=True,
    )
    for name in ("transcript.js", "transcript.css"):
        shutil.copyfile(checkout / "infra/marina/web" / name, output / "dist" / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_assets(Path.cwd(), args.output)


if __name__ == "__main__":
    main()
