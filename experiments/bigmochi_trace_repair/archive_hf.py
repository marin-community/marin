# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload a revalidated repair snapshot from regional storage to a private Hub dataset."""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import agentic, block1, campaign, common

SECRET_VALUE = re.compile(r"\b(?:AKIA[A-Z0-9]{16}|hf_[a-zA-Z0-9]{32,}|ghp_[a-zA-Z0-9]{30,})\b")
REPO_TYPE = "dataset"
SNAPSHOT = "block-01-revalidated"


def archive_record(row: dict) -> dict:
    """Preserve the exact training split and the minimum provenance needed to audit it."""
    return {
        "task_id": row["task_id"],
        "family": row["family"],
        "rollout_id": row["rollout_id"],
        "attempt_id": row["attempt_id"],
        "original_run": row["run"],
        "original_step": row["step"],
        "cut_turn": row["cut"]["turn"],
        "cut_token_offset": row["cut"]["token_offset"],
        "failure_type": row["cut"]["failure_type"],
        "prompt_token_ids": row["prompt_token_ids"],
        "response_token_ids": row["response_token_ids"],
        "new_token_start": row["new_token_start"],
        "messages_json": json.dumps(row["messages"], ensure_ascii=False),
        "reward": row["grade"]["reward"],
        "grade_status": row["grade"]["status"],
        "repair_version": row["repair_version"],
        "model": row.get("model"),
        "prompt_versions_json": json.dumps(row.get("prompt_versions"), sort_keys=True),
    }


def export_snapshot(directory: Path) -> tuple[Path, Path, Path]:
    """Convert the audited bank and verify membership and Parquet metadata locally in the job."""
    audit = json.loads(common.StoragePath(f"{block1.ROOT}/final-bank-revalidation.json").read_text())
    membership = set(audit["kept"])
    text = (row for row in block1.accepted_rows(list(campaign.TEXT_LANES)) if row["family"] in block1.TEXT_FAMILIES)
    sandbox = (
        row
        for row in block1.accepted_rows([campaign.BLOCK1_REGENERATION, campaign.AGENTIC_LANE])
        if not agentic.post_cut_shell_probe(row["messages"], row["cut"]["turn"])
    )
    records = []
    seen = set()
    held = 0
    for cohort in (text, sandbox):
        for row in cohort:
            rollout_id = row["rollout_id"]
            if rollout_id not in membership:
                continue
            if (
                rollout_id in seen
                or row["family"] in block1.QUARANTINED_FAMILIES
                or row["grade"]["reward"] != 1.0
                or row["new_token_start"] != len(row["prompt_token_ids"])
            ):
                raise ValueError("the audited membership failed its unique-row, full-credit or join check")
            seen.add(rollout_id)
            record = archive_record(row)
            if SECRET_VALUE.search(record["messages_json"]):
                held += 1
            else:
                records.append(record)
    if seen != membership or not records:
        raise ValueError("the saved rows no longer match the audited bank")
    parquet = directory / f"{SNAPSHOT}.parquet"
    table = pa.Table.from_pylist(records)
    pq.write_table(table, parquet, compression="zstd")
    if pq.ParquetFile(parquet).metadata.num_rows != len(records):
        raise ValueError("the exported Parquet has an unexpected row count")
    with parquet.open("rb") as content:
        digest = hashlib.file_digest(content, "sha256").hexdigest()
    manifest = directory / f"{SNAPSHOT}.json"
    manifest.write_text(
        json.dumps(
            {
                "rows": len(records),
                "by_family": Counter(row["family"] for row in records),
                "held_by_secret_pattern": held,
                "sha256": digest,
                "review": "Revalidated across the frozen bank; independent follow-up sample tracked in the logbook.",
            },
            indent=2,
        )
        + "\n"
    )
    card = directory / "README.md"
    card.write_text(
        "---\n"
        "pretty_name: Big Mochi trace repair archive\n"
        "---\n\n"
        "# Big Mochi trace repair archive\n\n"
        "This private archive tracks full-credit repairs from archived Big Mochi hard-task attempts. "
        "The current snapshot contains the Block 1 rows retained by the bank-wide recheck and quarantine. "
        "Use the latest manifest to identify the current dataset revision. "
        "The independent follow-up sample and later blocks are tracked in the logbook. "
        "[Research record](https://github.com/marin-community/marin-logbooks/issues/154)\n\n"
        "Each row includes the original attempt identifiers, cut coordinates, repaired messages, "
        "and the exact archived prefix and new response token IDs. Use `new_token_start` as the training-mask boundary. "
        "The adjacent JSON manifest records the count, family breakdown, and SHA-256 of the Parquet file.\n"
    )
    return parquet, manifest, card


def publish(repo: str) -> None:
    """Create or reuse an explicitly private dataset before transferring any records."""
    api = HfApi()
    api.create_repo(repo, repo_type=REPO_TYPE, private=True, exist_ok=True)
    if api.repo_info(repo, repo_type=REPO_TYPE).private is not True:
        raise ValueError("the archive destination is public")
    with TemporaryDirectory(prefix="trace-repair-hf-") as temporary:
        parquet, manifest, card = export_snapshot(Path(temporary))
        commit = api.create_commit(
            repo,
            repo_type=REPO_TYPE,
            commit_message="Archive the revalidated Block 1 trace snapshot",
            operations=[
                CommitOperationAdd(path_in_repo=f"data/{parquet.name}", path_or_fileobj=parquet),
                CommitOperationAdd(path_in_repo=f"manifests/{manifest.name}", path_or_fileobj=manifest),
                CommitOperationAdd(path_in_repo=card.name, path_or_fileobj=card),
            ],
        )
        info = api.repo_info(repo, repo_type=REPO_TYPE, revision=commit.oid)
        files = {item.rfilename for item in info.siblings or ()}
        if info.private is not True or not {f"data/{parquet.name}", f"manifests/{manifest.name}"} <= files:
            raise ValueError("the private archive could not be verified after upload")
        print(
            "TRACE_REPAIR_HF_ARCHIVE",
            json.dumps({"repo": repo, "revision": commit.oid, **json.loads(manifest.read_text())}),
            flush=True,
        )


def stage() -> None:
    """Write the checked archive to private regional storage for a later Hub upload."""
    with TemporaryDirectory(prefix="trace-repair-stage-") as temporary:
        parquet, manifest, card = export_snapshot(Path(temporary))
        prefix = f"{common.OUTPUT}/archives/{SNAPSHOT}"
        for source in (parquet, manifest, card):
            destination = common.StoragePath(f"{prefix}/{source.name}")
            with source.open("rb") as reader, destination.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
        print("TRACE_REPAIR_HF_STAGED", manifest.read_text().replace("\n", " "), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--repo")
    destination.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.stage:
        stage()
        return
    try:
        publish(args.repo)
    except HfHubHTTPError as error:
        raise SystemExit(f"Hugging Face archive request failed with HTTP {error.response.status_code}") from None


if __name__ == "__main__":
    main()
