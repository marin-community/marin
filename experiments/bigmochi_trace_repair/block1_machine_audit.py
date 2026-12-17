# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect frozen Block 1 machine cohorts and investigate recorded replay divergence."""

import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import sleep

from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import agentic, block1, common
from experiments.bigmochi_trace_repair.block1_inventory import pool_rows

logger = logging.getLogger(__name__)

PILOTS = ("pilot", "taskforge")
CONFIDENTIAL = re.compile(
    r"(?i)(?:api[_ -]?key|password|secret|credential|authorization)\s*[:=]\s*\S+"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}|(?:ghp_|sk-)[A-Za-z0-9_-]{16,}"
)
SWE_SECURITY = re.compile(
    r"(?i)\b(?:CVE|vulnerab\w*|exploit\w*|intrusion|backdoor|credential|"
    r"security advisory|arbitrary code|authentication bypass|unsafe deseriali\w*|request forgery)\b"
)


def pilot_receipts() -> dict[str, dict]:
    """Recover the exact attempted IDs from the original two cohorts."""
    result = {}
    for lane in PILOTS:
        for path in sorted(common.StoragePath(f"{block1.ROOT}/{lane}/receipts/*.jsonl.gz").glob(), key=str):
            for row in common.jsonl_gz(str(path)):
                result[row["rollout_id"]] = row
    counts = Counter(row["family"] for row in result.values())
    if counts != {"calibforge": 20, "taskforge": 20}:
        raise ValueError(f"expected the original 20 rows for each family, found {counts}")
    return result


def agentic_cohort(rows: list[dict]) -> list[dict]:
    """Recover the original pilots and the 40 additional CalibForge attempts."""
    pilot = pilot_receipts()
    scale = {
        receipt["rollout_id"]
        for path in common.StoragePath(f"{block1.ROOT}/machines/receipts/*.jsonl.gz").glob()
        for receipt in common.jsonl_gz(str(path))
        if receipt["family"] == "calibforge"
    }
    swe = set(json.loads((block1.INPUTS / "block1-swe-cohort.json").read_text()))
    frozen = set(pilot) | scale | swe
    selected = [row for row in block1.candidate_order(rows) if row["rollout_id"] in frozen]
    counts = Counter(row["family"] for row in selected)
    if counts != {"calibforge": 60, "taskforge": 20, "swe_rebench": 10} or len(frozen) != 90:
        raise ValueError(f"frozen agentic cohort has {len(frozen)} IDs and family counts {counts}")
    return selected


def redact(value):
    """Remove credential-like strings from bounded replay excerpts."""
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return CONFIDENTIAL.sub("[redacted]", value)
    return value


def maintenance_scope_ok(compact: dict) -> bool:
    """Screen the recorded objective and actions for security reproduction or intrusion."""
    prompt = "\n".join(str(entry.get("content") or "") for entry in compact["messages"] if entry["role"] == "user")
    commands = [call for entry in compact["messages"] for call in agentic.calls_of(entry)]
    return not (SWE_SECURITY.search(prompt) or SWE_SECURITY.search(json.dumps(commands)))


def inspect(row: dict, references: dict) -> dict:
    """Inspect a candidate's recorded scope without provisioning a task machine."""
    _, compact, spec = block1.extract(row, references)
    prompt = "\n".join(str(entry.get("content") or "") for entry in compact["messages"] if entry["role"] == "user")
    commands = sum(len(agentic.calls_of(entry)) for entry in compact["messages"])
    scope = block1.scope_ok(compact, machine=True)
    if row["family"] == "swe_rebench":
        scope = scope and maintenance_scope_ok(compact)
    return {
        "task_id": row["task_id"],
        "rollout_id": row["rollout_id"],
        "family": row["family"],
        "scope": bool(scope),
        "prompt_excerpt": prompt[-1100:],
        "commands": commands,
        "network": spec.environment_requirements.network,
        "offline_after_setup": spec.environment_requirements.offline_after_setup,
        "setup_commands": len(spec.environment_requirements.setup_commands or ()),
    }


def print_swe_objectives(rows: list[dict]) -> None:
    """Emit the authored objectives for offline software-maintenance scope review."""
    task_ids = {row["task_id"] for row in rows if row["family"] == "swe_rebench"}
    for task_id in sorted(task_ids):
        try:
            spec = common.task_spec_blob(task_id)
        except KeyError:
            print("MACHINE_SWE_OBJECTIVE_MISSING", task_id, flush=True)
            continue
        objective = "\n".join(
            str(entry.get("content") or "") for entry in spec["context"]["events"] if entry.get("role") == "user"
        )
        if not objective.strip() or SWE_SECURITY.search(objective) or agentic.OUT_OF_SCOPE.search(objective):
            continue
        print("MACHINE_SWE_OBJECTIVE", json.dumps(redact({"task_id": task_id, "objective": objective})), flush=True)


def compare(row: dict, references: dict, *, normalize: bool = False) -> dict:
    """Capture replay differences for an originally rejected pilot trace."""
    identity = {key: row[key] for key in ("task_id", "family", "rollout_id")}
    try:
        _, compact, spec = block1.extract(row, references)
        if not block1.scope_ok(compact, machine=True):
            return {**identity, "status": "scope"}
        result = asyncio.run(
            agentic.replay_attempt(compact, spec, agentic.daytona_deployment(), diagnostics=True, normalize=normalize)
        )
        return {**identity, "status": "replayed", **redact(result)}
    except Exception as error:
        return {**identity, "status": "machine_fault", "detail": redact(f"{type(error).__name__}: {error}")[:240]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=(
            "inspect",
            "inspect-agentic",
            "inspect-swe-objectives",
            "compare",
            "compare-normalized",
            "calibforge",
            "taskforge",
            "swe_rebench",
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--swe-cohort", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    if args.phase == "swe_rebench":
        taskforge_summary = common.StoragePath(f"{block1.ROOT}/replay-v3-taskforge/summary.json")
        if not taskforge_summary.exists():
            print("BLOCK1_SWE_WAIT replay-v3-taskforge", flush=True)
        while not taskforge_summary.exists():
            sleep(45)
    rows = pool_rows()
    if args.phase == "inspect-swe-objectives":
        print_swe_objectives(rows)
        return
    references = {row["task_id"]: row for row in json.loads((block1.INPUTS / "reference_grades.json").read_text())}
    if args.phase == "inspect-agentic":
        candidates = agentic_cohort(rows)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for item in executor.map(partial(inspect, references=references), candidates):
                if not item["scope"]:
                    item.pop("prompt_excerpt")
                print("MACHINE_AGENTIC_SCOPE", json.dumps(redact(item)), flush=True)
        return
    pilot = pilot_receipts()
    if args.phase in {"calibforge", "taskforge", "swe_rebench"}:
        is_swe = args.phase == "swe_rebench"
        if is_swe:
            if args.swe_cohort is None:
                parser.error("SWE requires the reviewed cohort file")
            frozen_ids = set(json.loads(args.swe_cohort.read_text()))
        else:
            frozen_ids = {rollout_id for rollout_id, receipt in pilot.items() if receipt["family"] == args.phase}
        selected = [row for row in block1.candidate_order(rows) if row["rollout_id"] in frozen_ids]
        expected = 10 if is_swe else 20
        if len(selected) != expected or any(row["family"] != args.phase for row in selected):
            raise ValueError(f"expected {expected} frozen {args.phase} rows")
        if is_swe and not all(inspect(row, references)["scope"] for row in selected):
            raise ValueError("SWE cohort failed the software-maintenance scope review")
        block1.repair_lane(f"replay-v3-{args.phase}", selected, {args.phase: expected}, args.workers, references)
        return
    if args.phase in {"compare", "compare-normalized"}:
        normalize = args.phase == "compare-normalized"
        rejected_ids = {rollout_id for rollout_id, receipt in pilot.items() if receipt["stage"] == "replay"}
        selected = [row for row in rows if row["rollout_id"] in rejected_ids]
        if len(selected) != 19 or len(rejected_ids) != 19:
            raise ValueError(f"expected the 19 audited traces, found {len(selected)}")
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(partial(compare, references=references, normalize=normalize), selected))
        filename = "normalized-differences" if normalize else "differences"
        block1.write_rows(f"{block1.ROOT}/replay-audit/{filename}.jsonl.gz", results)
        if normalize:
            summary = Counter(
                ("passed" if not row["mismatch_count"] else "diverged") if row["status"] == "replayed" else row["status"]
                for row in results
            )
            print(
                "MACHINE_NORMALIZED",
                json.dumps(
                    {
                        "count": len(results),
                        "results": summary,
                        "file_evidence": sum(len(row.get("file_evidence", ())) for row in results),
                        "by_family": {
                            family: sum(row["family"] == family and row.get("mismatch_count") == 0 for row in results)
                            for family in ("calibforge", "taskforge")
                        },
                    }
                ),
                flush=True,
            )
            return
        for row in results:
            print("MACHINE_DIFFERENCE", json.dumps(row), flush=True)
        return
    for row in pilot.values():
        print("MACHINE_PILOT", json.dumps(row), flush=True)
    by_task = {}
    for row in block1.candidate_order(rows):
        if row["family"] == "swe_rebench":
            by_task.setdefault(row["task_id"], row)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row in executor.map(partial(inspect, references=references), list(by_task.values())[:26]):
            print("MACHINE_SWE_CANDIDATE", json.dumps(redact(row)), flush=True)


if __name__ == "__main__":
    main()
