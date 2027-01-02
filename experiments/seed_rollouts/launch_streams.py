# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the stream owners and chat slots an approved release receipt hands to this lane.

The receipt is JSON with an ``agentic`` list and a ``chat`` list. Each agentic entry names its
teacher, manifest, stream, region, endpoint and concurrency; each chat entry names a published queue
slot, its region and its manifest. Nothing here publishes a queue or picks a shard: the release owner
does that, so this lane can only start the work it was handed.

    python launch_streams.py receipt.json --dry-run
    python launch_streams.py receipt.json
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.seed_rollouts.agentic.dispatch import submit_arguments
from experiments.seed_rollouts.agentic.placement import Slot
from experiments.seed_rollouts.agentic.teachers import is_retired_teacher

IRIS = ("uv", "run", "--no-sync", "iris", "--cluster=marin")
INTERACTIVE_REGIONS = ("cw-rno2a", "cw-us-east-02a", "cw-us-east-08a")
BATCH_REGIONS = ("cw-us-west-01a",)
VISION_RECEIPT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/held_sources/vision-receipt.v64.json"


def priority(region: str) -> str:
    """The brief's fixed priority for a region: interactive on rno2a and 02a, batch elsewhere."""
    if region in INTERACTIVE_REGIONS:
        return "interactive"
    if region in BATCH_REGIONS:
        return "batch"
    raise ValueError(f"The brief names no priority for {region}")


def agentic_command(entry: dict) -> list[str]:
    if is_retired_teacher(entry["teacher"]):
        raise ValueError(f"Teacher {entry['teacher']} is retired")
    region = entry["region"]
    slot = Slot(
        stream=int(entry["stream"]),
        region=region,
        org=entry.get("org", "rl"),
        endpoint=entry["endpoint"],
        concurrency=int(entry["concurrency"]),
    )
    command = submit_arguments(
        entry["teacher"],
        slot,
        entry["manifest"],
        entry["out_root"],
        job_prefix=entry["name"],
        start_delay=float(entry.get("start_delay", 0)),
    )
    command.insert(2, "--no-sync")
    assert command[command.index("--priority") + 1] == priority(region)
    if entry.get("vision"):
        command.extend(("--vision-receipt", entry.get("vision_receipt", VISION_RECEIPT)))
    return command


def queue_command(entry: dict) -> list[str]:
    """Submit a queue-claiming runner: it leases its own shards instead of walking a published stream."""
    if is_retired_teacher(entry["teacher"]):
        raise ValueError(f"Teacher {entry['teacher']} is retired")
    region = entry["region"]
    return [
        *IRIS,
        "job",
        "run",
        "--target-cluster",
        region,
        "--job-name",
        entry["name"],
        "--cpu",
        "8",
        "--memory",
        "32GB",
        "--disk",
        "100GB",
        "--enable-extra-resources",
        "--priority",
        priority(region),
        "--egress-policy",
        "egress_policy_cluster",
        "--secret-behavior",
        "isolate",
        "--secret-ref",
        "secret/tasks/users/me/daytona",
        "--secret-ref",
        "secret/tasks/users/me/rl",
        "--secret-ref",
        "secret/tasks/users/me/hf",
        "--extra",
        "daytona",
        "--tracking-category",
        "development",
        "--tracking-gh-issue",
        "https://github.com/marin-community/marin-logbooks/issues/155",
        "--description",
        f"Queue-claiming seed-task shards for {entry['teacher']} on {region}",
        "--no-wait",
        "--",
        *queue_entrypoint(entry),
    ]


def queue_entrypoint(entry: dict) -> list[str]:
    """Run the shared queue claimant inside an Iris task."""
    max_shards = entry.get("max_shards", 1000)
    return [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.seed_rollouts.agentic.queue_runner",
        "--queue-root",
        entry["queue_root"],
        "--teacher",
        entry["teacher"],
        "--region",
        entry["region"],
        "--endpoint",
        entry["endpoint"],
        "--concurrency",
        str(int(entry["concurrency"])),
        "--out-root",
        entry["out_root"],
        "--shards-in-flight",
        str(int(entry.get("shards_in_flight", 2))),
        *(["--max-shards", str(int(max_shards))] if max_shards is not None else []),
        *(["--report-sandbox-demand"] if entry.get("report_sandbox_demand") else []),
        *(["--trial-scheduling", entry["trial_scheduling"]] if entry.get("trial_scheduling") else []),
        *(["--discard-receipt-root", entry["discard_receipt_root"]] if entry.get("discard_receipt_root") else []),
        *(arg for source in entry.get("only_sources", ()) for arg in ("--only-source", source)),
        *(["--pi-bundle", entry["pi_bundle"]] if entry.get("pi_bundle") else []),
        *(["--opencode-bundle", entry["opencode_bundle"]] if entry.get("opencode_bundle") else []),
        *(["--accept-observed-egress"] if entry.get("accept_observed_egress") else []),
        *(["--prioritize-sources"] if entry.get("prioritize_sources") else []),
        *(arg for pin in entry.get("source_pins", ()) for arg in ("--source-pin", *pin)),
        *(["--release-prefix", entry["release_prefix"]] if entry.get("release_prefix") else []),
        *(["--canonical-shards", entry["canonical_shards"]] if entry.get("canonical_shards") else []),
        *(arg for shard in entry.get("admitted_shards", ()) for arg in ("--admitted-shard", shard)),
        *(["--coverage-receipt", entry["coverage_receipt"]] if entry.get("coverage_receipt") else []),
        *(["--sandbox-org", entry["sandbox_org"]] if entry.get("sandbox_org") else []),
        *(["--route-stop-marker", entry["route_stop_marker"]] if entry.get("route_stop_marker") else []),
    ]


def chat_command(entry: dict) -> list[str]:
    if is_retired_teacher(entry["slot"]):
        raise ValueError(f"Teacher slot {entry['slot']} is retired")
    region = entry["region"]
    payload = json.dumps(
        {
            "slot": entry["slot"],
            "queue": entry["queue"],
            "manifest": entry["manifest"],
            "corpus_root": entry["corpus_root"],
            "archive_root": entry["archive_root"],
            "rollout_root": entry["rollout_root"],
            "state_root": entry["state_root"],
            "revision": entry["revision"],
            "handoff": entry["handoff"],
            "judge_endpoint": "https://api.together.xyz/v1",
            "judge_model": "zai-org/GLM-5.3-Flash",
        }
    )
    return [
        *IRIS,
        "job",
        "run",
        "--target-cluster",
        region,
        "--enable-extra-resources",
        "--cpu",
        "8",
        "--memory",
        "24GB",
        "--disk",
        "64GB",
        "--priority",
        priority(region),
        "--egress-policy",
        "egress_policy_cluster",
        "--secret-behavior",
        "isolate",
        "--secret-ref",
        "secret/tasks/users/me/evals",
        "--secret-ref",
        "secret/tasks/users/me/hf",
        "--tracking-category",
        "development",
        "--tracking-gh-issue",
        "https://github.com/marin-community/marin-logbooks/issues/155",
        "--description",
        f"Bulk #155 chat shards for {entry['slot']} on {region}",
        "--job-name",
        f"seedroll-chat-{entry['slot']}",
        "--no-wait",
        "--",
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.seed_rollouts.chat_worker",
        payload,
    ]


def launch(command: list[str], label: str) -> int:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        print(
            json.dumps(
                {"kind": label, "exit": result.returncode, "error": (result.stderr or "").strip().splitlines()[-1:]}
            ),
            flush=True,
        )
        return result.returncode
    print(json.dumps({"kind": label, "exit": 0, "root": result.stdout.strip().splitlines()[-1]}), flush=True)
    return 0


def main(receipt: str, mode: str = "submit") -> None:
    release = json.loads(Path(receipt).read_text())
    plans = [
        (agentic_command(entry), f"agentic:{entry['teacher']}:s{entry['stream']}")
        for entry in release.get("agentic", [])
        if not is_retired_teacher(entry["teacher"])
    ]
    plans.extend(
        (chat_command(entry), f"chat:{entry['slot']}")
        for entry in release.get("chat", [])
        if not is_retired_teacher(entry["slot"])
    )
    plans.extend(
        (queue_command(entry), f"queue:{entry['teacher']}")
        for entry in release.get("queue", [])
        if not is_retired_teacher(entry["teacher"])
    )
    if mode == "dry-run":
        for command, label in plans:
            print(json.dumps({"kind": label, "command": command}), flush=True)
        return
    with ThreadPoolExecutor(max_workers=4) as executor:
        failures = sum(executor.map(lambda plan: launch(*plan), plans))
    if failures:
        raise SystemExit(f"{failures} launches failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    main(arguments.receipt, "dry-run" if arguments.dry_run else "submit")
