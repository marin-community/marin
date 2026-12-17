# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage bounded Round 4 archive slices and identify the frozen length-stop pairs."""

import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import common, prepare, stats

INPUTS = Path(__file__).with_name("inputs")
DRAW = INPUTS / "round4-draw.json"
SELECTION = INPUTS / "round4-selection.json"
STAGED = f"{common.OUTPUT}/round4-inputs"


def length_stops(family: str) -> list[dict[str, Any]]:
    """Return the exact terminal cap stops from the deployed Round 3 pilot."""
    return [
        row
        for row in stats.rows("round3-v1", family)
        if row.get("stage") == "continue" and "finish=length, generated_tokens=16384" in (row.get("detail") or "")
    ]


def stage_family(family: str, rows: list[dict[str, Any]], references: dict[str, Any]) -> None:
    tokenizer = common.mochi_tokenizer()
    raw = list(prepare.read_attempt_records(rows))
    compact = [prepare.compact_attempt(row, tokenizer, {}, references, {}) for row in raw]
    for kind, records in (("extracted", raw), ("compact", compact)):
        path = common.StoragePath(f"{STAGED}/{kind}/{family}.jsonl.gz")
        path.write_bytes(gzip.compress("\n".join(map(json.dumps, records)).encode()))
    print("ROUND4_STAGED", family, len(raw), len(rows), flush=True)


def main() -> None:
    configure_coreweave_s3()
    draw = json.loads(DRAW.read_text())["draw"]
    references = {row["task_id"]: row for row in json.loads((INPUTS / "reference_grades.json").read_text())}
    for family, rows in draw.items():
        for row in rows:
            task_id = row["task_id"]
            try:
                spec = common.task_spec_blob(task_id)
            except KeyError:
                print("ROUND4_SCREEN", family, row["rollout_id"], json.dumps({"missing_spec": True}), flush=True)
                continue
            text = "\n".join(
                str(event.get("content") or "")
                for event in spec["context"]["events"]
                if event.get("role") in {"user", "system"}
            )
            text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[email]", text)
            print(
                "ROUND4_SCREEN",
                family,
                row["rollout_id"],
                json.dumps(
                    {
                        "prompt": text if family != "if_calendar" else "",
                        "task": task_id,
                        "bad_reference": references.get(task_id, {}).get("reference_ok") is False,
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
    for family in ("polaris", "reasoning_gym"):
        rows = length_stops(family)
        print("ROUND4_LENGTH_PAIRS", family, len(rows), flush=True)
    with ThreadPoolExecutor(max_workers=len(draw)) as pool:
        futures = [pool.submit(stage_family, family, rows, references) for family, rows in draw.items()]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
