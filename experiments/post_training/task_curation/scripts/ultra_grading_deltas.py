# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the pre-fold Ultra golden matrix through the folded tasks and record each delta.

Run with the local grader image built (see ``tests/local_grader.py``), passing the lock that image
was built from. Writes ``tests/fixtures/nemotron_ultra/grading_deltas.json``: for every captured
reply, its pre-fold reward and the folded reward. Lean entries are never replayed: their image is a
separate build, so each one records the skip. The rendered judge and math contracts stay checked
against the pre-fold capture in ``grading_golden.json``.
"""

import argparse
import json
from pathlib import Path

from taskcompendium.convert.code import CODE_GRADER_MEMORY_MB

from experiments.post_training.task_curation.tests.local_grader import grade, local_grader_machines
from experiments.post_training.task_curation.tests.ultra_rows import (
    LEAN_COMPONENT,
    component_task,
    recorded_reply,
)

GOLDEN = Path(__file__).resolve().parents[1] / "tests/fixtures/nemotron_ultra/grading_golden.json"
DELTAS = GOLDEN.with_name("grading_deltas.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="requirements.lock of the local grader image")
    args = parser.parse_args()
    golden = json.loads(GOLDEN.read_text())
    machines = local_grader_machines()
    rows = []
    for entry in golden["rewards"]:
        record = {
            "component": entry["component"],
            "reply": entry["reply"],
            "tool_call": entry.get("tool_call"),
            "before": entry["reward"],
        }
        if entry["component"] == LEAN_COMPONENT:
            record["after"] = None
            record["note"] = "Lean image not built; not replayed"
        else:
            result = grade(
                component_task(entry["component"], lock=args.lock),
                recorded_reply(entry),
                machines,
                CODE_GRADER_MEMORY_MB,
            )
            record["after"] = result.reward
            record["status"] = result.status.value
            record["changed"] = result.reward != entry["reward"]
        rows.append(record)
    DELTAS.write_text(json.dumps({"rewards": rows}, indent=2, sort_keys=True) + "\n")
    changed = sum(1 for row in rows if row.get("changed"))
    print(f"wrote {DELTAS}: {changed} of {len(rows)} rewards changed")


if __name__ == "__main__":
    main()
