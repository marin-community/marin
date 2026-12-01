# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Loom script-round adapter for a maintainer-admitted immutable input batch."""

import argparse
import json
import os
from pathlib import Path

from scripts.press_office.audit import audit
from scripts.press_office.intake import run
from scripts.press_office.public import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Replay Loom WEAVER_WATCH configuration locally")
    args = parser.parse_args()
    config = json.loads(args.config.read_text() if args.config else os.environ["WEAVER_WATCH"])
    if config["mode"] == "register":
        print(json.dumps({"on": []}))
        return
    params = config["params"]
    snapshot_path = Path(params["snapshot"])
    output = Path(params["output"])
    snapshot = json.loads(snapshot_path.read_text())
    write_json(output / "routing.json", audit(snapshot))
    report = run(snapshot_path, Path(params["decisions"]), output, params.get("cap", 3), 0)
    print(
        json.dumps(
            {
                "outcome": "ok",
                "summary": (
                    f"Shadow: {len(report['queue'])} candidates, {len(report['skips'])} skips, "
                    f"{len(report['deferred'])} deferred; {report['report']}"
                ),
                "actions": [],
                "state": {"input_revision": report["input_revision"], "report": report["report"]},
            }
        )
    )


if __name__ == "__main__":
    main()
