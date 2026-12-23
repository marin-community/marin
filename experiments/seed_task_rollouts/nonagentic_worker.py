# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Work one seed-task rollout slot's queue of non-agentic shards.

A slot is one teacher replica. The lane's placement step gives every replica a queue of shards, and
this module is the entrypoint of the long-lived Iris job that works that queue. It resolves the
teacher's endpoint inside the cluster for every shard, because an endpoint name may point at a new pod
after a restart, runs the shard through the driver's ``execute_shard``, and records the shard's state so
the lane's ledger reports coverage.

Each shard's rollout parquet is its own resume point: task ids already written are skipped, and
infrastructure failures stay pending for the worker's second sweep or for a later requeue. A preemption
therefore loses only the tasks in flight.

The lane's launcher, placement and ledger live in marin-logbooks,
``logbooks/155-seed-task-rollouts/nonagentic_runner/``.
"""

import argparse
import json
import logging
import time
import traceback
from datetime import UTC, datetime

import pyarrow.parquet as pq
from iris.client.client import iris_ctx
from marin.rollouts import shards
from marin.rollouts.evaluation import EvaluationRunConfig
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger("seed-rollout-nonagentic")

# An endpoint that a preemption or a replica restart has left unregistered gets this long to come back.
ENDPOINT_WAIT_SECONDS = 3600
ENDPOINT_POLL_SECONDS = 30
# A configuration fault fails every shard in seconds; stop the slot instead of marking the queue failed.
FAST_FAILURE_LIMIT = 3
FAST_FAILURE_SECONDS = 120
# Retry the shards a slot left pending every this many shards, so a transient failure does not wait out
# the whole queue.
RETRY_EVERY_SHARDS = 10


def read_json(path: str) -> dict:
    return json.loads(StoragePath(path).read_text())


def write_json(path: str, document: dict) -> None:
    StoragePath(path).write_text(json.dumps(document, indent=1) + "\n")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_endpoint(name: str, wait_seconds: float) -> str:
    """The OpenAI base URL of a registered Iris endpoint, waiting for it to register."""
    client = iris_ctx().client
    deadline = time.monotonic() + wait_seconds
    while not (instances := client.list_endpoint_instances(name)):
        if time.monotonic() > deadline:
            raise TimeoutError(f"Endpoint {name} did not register within {wait_seconds:.0f} seconds")
        time.sleep(ENDPOINT_POLL_SECONDS)
    return instances[0].address.rstrip("/") + "/v1"


def shard_progress(shard: shards.ShardRow, rollout_parquet: str) -> tuple[int, int]:
    """Rows written for this shard and task keys that still need a rollout."""
    written = shards.written_task_keys(rollout_parquet)
    done = sum(1 for key in shard.task_keys if key in written)
    return done, len(shard.task_keys) - done


def shard_totals(shard: shards.ShardRow, *, archive_root: str, rollout_parquet: str) -> dict[str, int]:
    """Attempts, tokens and length stops the shard carries, from its packed evidence or its rollout rows.

    The driver packs every finished attempt of a shard into one ``evidence.parquet`` under the archive
    root and drops the per-attempt archive, so that object is the progress record once a shard is over.
    A shard that finished before the packing landed has only its rollout parquet.
    """
    evidence = StoragePath(shards.evidence_path(archive_root, shard))
    if evidence.exists():
        with evidence.open("rb") as stream:
            table = pq.read_table(stream, columns=["outcome", "prompt_tokens", "completion_tokens", "stop_reason"])
        outcomes = table.column("outcome").to_pylist()
        return {
            "attempts": table.num_rows,
            "failures": sum(1 for outcome in outcomes if outcome in shards.RETRYABLE_OUTCOMES),
            "length_stops": sum(1 for reason in table.column("stop_reason").to_pylist() if reason == "length"),
            "prompt_tokens": sum(value or 0 for value in table.column("prompt_tokens").to_pylist()),
            "completion_tokens": sum(value or 0 for value in table.column("completion_tokens").to_pylist()),
        }
    if not StoragePath(rollout_parquet).exists():
        return {"attempts": 0, "failures": 0, "length_stops": 0, "prompt_tokens": 0, "completion_tokens": 0}
    with StoragePath(rollout_parquet).open("rb") as stream:
        table = pq.read_table(stream, columns=["outcome", "prompt_tokens", "completion_tokens", "stop_reason"])
    outcomes = table.column("outcome").to_pylist()
    return {
        "attempts": table.num_rows,
        "failures": sum(1 for outcome in outcomes if outcome in shards.RETRYABLE_OUTCOMES),
        "length_stops": sum(1 for reason in table.column("stop_reason").to_pylist() if reason == "length"),
        "prompt_tokens": sum(value or 0 for value in table.column("prompt_tokens").to_pylist()),
        "completion_tokens": sum(value or 0 for value in table.column("completion_tokens").to_pylist()),
    }


def evidence_objects(archive_root: str, shard: shards.ShardRow) -> int | None:
    """How many objects the shard's packed evidence directory holds, once the packing has run."""
    directory = StoragePath(f"{archive_root}/{shard.shard_id}")
    return len(directory.ls()) if directory.exists() else None


def run_shard_once(
    shard: shards.ShardRow,
    config: EvaluationRunConfig,
    endpoint: str,
    *,
    corpus_root: str,
    archive_root: str,
    rollout_root: str,
) -> str:
    rollout_parquet = str(StoragePath(rollout_root) / f"{shard.shard_id}.parquet")
    shards.execute_shard(
        shard,
        corpus_root=corpus_root,
        archive_root=archive_root,
        rollout_parquet=rollout_parquet,
        config=config,
        endpoint=endpoint,
        api_key="unused",
    )
    return rollout_parquet


def run_slot(
    *,
    slot: str,
    queue: str,
    manifest: str,
    corpus_root: str,
    archive_root: str,
    rollout_root: str,
    state_root: str,
    revision: str,
    handoff: str,
) -> None:
    """Work one slot's queue, then sweep the shards it left pending once more.

    ``handoff`` names a JSON object carrying the revision the fleet should move to. The worker compares
    it with its own ``revision`` between shards and stops when they differ, so a revision change costs
    a slot only the boundary it is standing on instead of the shard in flight.
    """
    configure_coreweave_s3()
    job_id = str(iris_ctx().job_id)
    slot_queue = read_json(queue)
    config = EvaluationRunConfig.model_validate_json(StoragePath(slot_queue["config"]).read_text())
    rows = {row.shard_id: row for row in shards.read_shard_manifest(manifest)}
    shard_state_root = str(StoragePath(state_root) / slot)
    logger.info(
        "slot %s: teacher %s, %d shards, region %s, endpoint %s, root %s",
        slot,
        slot_queue["teacher"],
        len(slot_queue["shards"]),
        slot_queue["region"],
        slot_queue["endpoint"],
        job_id,
    )

    def work(entry: dict, sweep: int) -> bool:
        """Run or resume one shard; return whether the shard is now complete."""
        shard_id = entry["shard_id"]
        shard = rows[shard_id]
        state_path = str(StoragePath(shard_state_root) / f"{shard_id}.json")
        previous = read_json(state_path) if StoragePath(state_path).exists() else {}
        document = {
            "shard_id": shard_id,
            "slot": slot,
            "teacher": shard.teacher,
            "region": slot_queue["region"],
            "root": job_id,
            "pass": entry["pass"],
            "n_tasks": entry["n_tasks"],
            "endpoint": slot_queue["endpoint"],
            "config": slot_queue["config"],
            "attempts": previous.get("attempts", 0) + 1,
            "first_started_at": previous.get("first_started_at", utc_now()),
            "sweep": sweep,
            "updated_at": utc_now(),
        }
        rollout_parquet = str(StoragePath(rollout_root) / f"{shard_id}.parquet")
        done, pending = shard_progress(shard, rollout_parquet)
        if pending == 0:
            # A restart re-records finished shards; keep the totals the earlier run measured by reading
            # them back from the parquet, and keep its wall clock.
            write_json(
                state_path,
                {
                    **document,
                    "state": "complete",
                    "rows_written": done,
                    "pending": 0,
                    "wall_seconds": previous.get("wall_seconds"),
                    **shard_totals(shard, archive_root=archive_root, rollout_parquet=rollout_parquet),
                    "evidence_objects": evidence_objects(archive_root, shard),
                },
            )
            return True
        write_json(state_path, {**document, "state": "running", "rows_written": done, "pending": pending})
        started = time.monotonic()
        try:
            endpoint = resolve_endpoint(slot_queue["endpoint"], ENDPOINT_WAIT_SECONDS)
            rollout_parquet = run_shard_once(
                shard,
                config,
                endpoint,
                corpus_root=corpus_root,
                archive_root=archive_root,
                rollout_root=rollout_root,
            )
        except Exception as error:
            logger.warning("shard %s failed: %s", shard_id, traceback.format_exc(limit=3))
            done, pending = shard_progress(shard, rollout_parquet)
            write_json(
                state_path,
                {
                    **document,
                    "state": "failed",
                    "rows_written": done,
                    "pending": pending,
                    **shard_totals(shard, archive_root=archive_root, rollout_parquet=rollout_parquet),
                    "error": f"{type(error).__name__}: {error}",
                    "wall_seconds": round(time.monotonic() - started, 1),
                },
            )
            return False
        done, pending = shard_progress(shard, rollout_parquet)
        totals = shard_totals(shard, archive_root=archive_root, rollout_parquet=rollout_parquet)
        write_json(
            state_path,
            {
                **document,
                "state": "complete" if pending == 0 else "partial",
                "rows_written": done,
                "pending": pending,
                **totals,
                "evidence_objects": evidence_objects(archive_root, shard),
                "wall_seconds": round(time.monotonic() - started, 1),
            },
        )
        logger.info(
            "shard %s sweep %d: %d written, %d pending, %d retryable attempts, %d completion tokens, %.0f s",
            shard_id,
            sweep,
            done,
            pending,
            totals["failures"],
            totals["completion_tokens"],
            time.monotonic() - started,
        )
        return pending == 0

    def handed_off() -> bool:
        if not StoragePath(handoff).exists():
            return False
        wanted = read_json(handoff).get("revision")
        if wanted and wanted != revision:
            logger.info("slot %s: handing off to revision %s at the shard boundary (running %s)", slot, wanted, revision)
            return True
        return False

    fast_failures = 0
    incomplete: dict[str, dict] = {}
    for index, entry in enumerate(slot_queue["shards"], start=1):
        if handed_off():
            return
        done = work(entry, 1)
        seconds = read_json(str(StoragePath(shard_state_root) / f"{entry['shard_id']}.json")).get("wall_seconds") or 0
        fast_failures = 0 if done else fast_failures + (1 if seconds < FAST_FAILURE_SECONDS else 0)
        if done:
            incomplete.pop(entry["shard_id"], None)
        else:
            incomplete[entry["shard_id"]] = entry
        if fast_failures >= FAST_FAILURE_LIMIT:
            logger.error(
                "slot %s: %d shards failed in a row in under %d s; stopping the queue instead of marking "
                "the rest failed. Fix the fault, then requeue the slot.",
                slot,
                fast_failures,
                FAST_FAILURE_SECONDS,
            )
            return
        # A transient failure (Kimi's run at 37.5% in calibration) retries promptly instead of waiting
        # for the slot to reach the end of its queue.
        if index % RETRY_EVERY_SHARDS == 0:
            for shard_id, retry in list(incomplete.items()):
                if work(retry, 2):
                    incomplete.pop(shard_id)
    for shard_id, entry in list(incomplete.items()):
        if work(entry, 3):
            incomplete.pop(shard_id)
    logger.info("slot %s: queue drained, %d shards need a requeue: %s", slot, len(incomplete), sorted(incomplete)[:20])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", required=True, help="Slot name; the queue and state directory are named for it.")
    parser.add_argument("--queue", required=True, help="The slot's queue JSON.")
    parser.add_argument("--manifest", required=True, help="The program's shard manifest parquet.")
    parser.add_argument("--corpus-root", required=True, help="Root for the shards' immutable corpora.")
    parser.add_argument("--archive-root", required=True, help="Root for the shards' FineStore archives.")
    parser.add_argument("--rollout-root", required=True, help="Root for the shards' rollout parquets.")
    parser.add_argument("--state-root", required=True, help="Root for the per-shard state records.")
    parser.add_argument("--revision", required=True, help="The marin revision this job was submitted from.")
    parser.add_argument("--handoff", required=True, help="JSON marker naming the revision to move to.")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    run_slot(
        slot=arguments.slot,
        queue=arguments.queue,
        manifest=arguments.manifest,
        corpus_root=arguments.corpus_root,
        archive_root=arguments.archive_root,
        rollout_root=arguments.rollout_root,
        state_root=arguments.state_root,
        revision=arguments.revision,
        handoff=arguments.handoff,
    )


if __name__ == "__main__":
    main()
