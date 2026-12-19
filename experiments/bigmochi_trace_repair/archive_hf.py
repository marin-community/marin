# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload a revalidated repair snapshot from regional storage to a private Hub dataset."""

import argparse
import hashlib
import io
import json
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.bigmochi_trace_repair import agentic, block1, campaign, common, quality

SECRET_VALUE = quality.ARCHIVE_SECRET_VALUE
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


def export_snapshot(directory: Path, block: int = 1, review: dict | None = None) -> tuple[Path, Path, Path]:
    """Convert the audited bank and verify membership and Parquet metadata locally in the job."""
    if block in (2, 3):
        return export_campaign_block(directory, block, review)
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


def final_block_review(sample_hash: str, findings_hash: str) -> dict:
    """Bind the independently approved write to the verified sample and frozen membership."""
    if any(
        len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest) for digest in (sample_hash, findings_hash)
    ):
        raise ValueError("the sample and review require SHA-256 digests")
    prefix = f"{campaign.ROOT}/block-03"
    bank = json.loads(common.StoragePath(f"{prefix}/bank.json").read_text())
    rollout_ids = set(bank["rollout_ids"])
    if not bank.get("final") or not 100 <= len(rollout_ids) <= campaign.BLOCK_SIZE or len(rollout_ids) != bank["count"]:
        raise ValueError("the final block has invalid frozen membership")
    review_name = bank.get("review_round", "block-03-final")
    sample = common.StoragePath(f"{common.OUTPUT}/spotcheck/{review_name}/sample.tar.gz").read_bytes()
    if hashlib.sha256(sample).hexdigest() != sample_hash:
        raise ValueError("the sample differs from the independently checked archive")
    with tarfile.open(fileobj=io.BytesIO(sample), mode="r:gz") as archive:
        with archive.extractfile("manifest.json") as manifest:
            rows = json.load(manifest)["rows"]
    sampled_ids = {row["rollout_id"] for row in rows}
    if len(rows) != 100 or len(sampled_ids) != 100 or not sampled_ids <= rollout_ids:
        raise ValueError("the verified sample is outside the frozen final block")
    return {
        "result": "100/100 PASS",
        "round": review_name,
        "sample_sha256": sample_hash,
        "findings_sha256": findings_hash,
        "bank_sha256": hashlib.sha256(json.dumps(bank["rollout_ids"]).encode()).hexdigest(),
    }


def export_campaign_block(directory: Path, block: int, review: dict | None) -> tuple[Path, Path, Path]:
    """Export the exact approved campaign block without substituting checkpoint versions."""
    prefix = f"{campaign.ROOT}/block-{block:02d}"
    bank = json.loads(common.StoragePath(f"{prefix}/bank.json").read_text())
    membership = set(bank["rollout_ids"])
    if block == 2:
        approved = json.loads(common.StoragePath(f"{prefix}/release.json").read_text())
        if (
            common.StoragePath(f"{prefix}/hold.json").exists()
            or bank != approved
            or bank["status"] != "released"
            or len(membership) != campaign.BLOCK_SIZE
        ):
            raise ValueError("Block 2 does not have an approved 1,000-row release")
    elif not review or bank.get("status") not in {"independent_review_required", "released"} or not bank.get("final"):
        raise ValueError("the final block needs a clean independent review before archive release")
    elif hashlib.sha256(json.dumps(bank["rollout_ids"]).encode()).hexdigest() != review["bank_sha256"]:
        raise ValueError("the approved final block membership changed")
    paths = defaultdict(set)
    for rollout in membership:
        paths[bank["checkpoint_by_rollout"][rollout]].add(rollout)
    records = {}
    for path, rollouts in paths.items():
        for row in common.jsonl_gz(path):
            rollout = row["rollout_id"]
            if rollout not in rollouts:
                continue
            record = archive_record(row)
            if (
                rollout in records
                or row["grade"]["reward"] != 1.0
                or row["new_token_start"] != len(row["prompt_token_ids"])
                or not block1.admissible(row)
                or SECRET_VALUE.search(record["messages_json"])
            ):
                raise ValueError("a released row failed archive verification")
            records[rollout] = record
    if records.keys() != membership:
        raise ValueError("saved checkpoints do not match the approved block")
    output_name = f"block-{block:02d}-released"
    parquet = directory / f"{output_name}.parquet"
    pq.write_table(pa.Table.from_pylist([records[r] for r in bank["rollout_ids"]]), parquet, compression="zstd")
    if pq.ParquetFile(parquet).metadata.num_rows != bank["count"]:
        raise ValueError("released Parquet row count differs from the bank")
    with parquet.open("rb") as content:
        digest = hashlib.file_digest(content, "sha256").hexdigest()
    manifest = directory / f"{output_name}.json"
    manifest.write_text(
        json.dumps(
            {
                "rows": len(records),
                "by_family": bank["by_family"],
                "sha256": digest,
                "review": review or bank["review"],
                "padding_removed": bank.get("padding_removed", {}),
            },
            indent=2,
        )
        + "\n"
    )
    card = directory / "README.md"
    coverage = (
        "This private archive contains the screened Block 1 and Block 2 snapshots and the final Block 3. "
        if block == 3
        else "This private archive contains the screened Block 1 snapshot and the released 1,000-row Block 2. "
    )
    card.write_text(
        "---\npretty_name: Big Mochi trace repair archive\n---\n\n# Big Mochi trace repair archive\n\n"
        + coverage
        + "The manifests record the row counts, families, and file checksums. Each row keeps the exact archived "
        "prefix and generated response token IDs. Use `new_token_start` as the training-mask boundary. "
        "[Research record](https://github.com/marin-community/marin-logbooks/issues/154)\n"
    )
    return parquet, manifest, card


def trim_prior_snapshots(repo: str, revision: str, directory: Path) -> tuple[list[CommitOperationAdd], dict]:
    """Apply confirmed new-screen exclusions to the older snapshots in the new revision."""
    report_path = common.StoragePath(f"{campaign.ROOT}/final-prior-pattern-audit.json")
    audit = json.loads(report_path.read_text())
    operations = []
    removed = {}
    for number, name in (("1", "block-01-revalidated"), ("2", "block-02-released")):
        excluded = set(audit["hits"][number])
        if not excluded:
            continue
        file_path = f"data/{name}.parquet"
        manifest_path = f"manifests/{name}.json"
        source = hf_hub_download(repo, file_path, repo_type=REPO_TYPE, revision=revision)
        metadata = hf_hub_download(repo, manifest_path, repo_type=REPO_TYPE, revision=revision)
        table = pq.read_table(source)
        manifest = json.loads(Path(metadata).read_text())
        rollout_ids = set(table["rollout_id"].to_pylist())
        if (
            table.num_rows != manifest["rows"]
            or len(rollout_ids) != table.num_rows
            or table.num_rows != audit["report"]["coverage"][number]
            or not excluded <= rollout_ids
        ):
            raise ValueError("the prior private snapshot does not match the final audit scope")
        keep = pc.invert(pc.is_in(table["rollout_id"], value_set=pa.array(sorted(excluded))))
        trimmed = table.filter(keep)
        parquet = directory / f"{name}.parquet"
        pq.write_table(trimmed, parquet, compression="zstd")
        if pq.ParquetFile(parquet).metadata.num_rows != table.num_rows - len(excluded):
            raise ValueError("the corrected prior snapshot has an unexpected row count")
        with parquet.open("rb") as content:
            digest = hashlib.file_digest(content, "sha256").hexdigest()
        manifest.update(
            rows=trimmed.num_rows,
            by_family=Counter(trimmed["family"].to_pylist()),
            sha256=digest,
            closeout_screen_exclusions=len(excluded),
        )
        revised = directory / f"{name}.json"
        revised.write_text(json.dumps(manifest, indent=2) + "\n")
        operations.extend(
            [
                CommitOperationAdd(path_in_repo=file_path, path_or_fileobj=parquet),
                CommitOperationAdd(path_in_repo=manifest_path, path_or_fileobj=revised),
            ]
        )
        removed[number] = len(excluded)
    return operations, removed


def publish(repo: str, block: int = 1, review: dict | None = None, trim_prior: bool = False) -> None:
    """Create or reuse an explicitly private dataset before transferring any records."""
    api = HfApi()
    api.create_repo(repo, repo_type=REPO_TYPE, private=True, exist_ok=True)
    prior_info = api.repo_info(repo, repo_type=REPO_TYPE)
    if prior_info.private is not True:
        raise ValueError("the archive destination is public")
    with TemporaryDirectory(prefix="trace-repair-hf-") as temporary:
        parquet, manifest, card = export_snapshot(Path(temporary), block, review)
        prior_operations, prior_removed = (
            trim_prior_snapshots(repo, prior_info.sha, Path(temporary)) if trim_prior else ([], {})
        )
        commit = api.create_commit(
            repo,
            repo_type=REPO_TYPE,
            commit_message=f"Archive the revalidated Block {block} trace snapshot",
            parent_commit=prior_info.sha,
            operations=[
                *prior_operations,
                CommitOperationAdd(path_in_repo=f"data/{parquet.name}", path_or_fileobj=parquet),
                CommitOperationAdd(path_in_repo=f"manifests/{manifest.name}", path_or_fileobj=manifest),
                CommitOperationAdd(path_in_repo=card.name, path_or_fileobj=card),
            ],
        )
        info = api.repo_info(repo, repo_type=REPO_TYPE, revision=commit.oid)
        files = {item.rfilename for item in info.siblings or ()}
        if info.private is not True or not {f"data/{parquet.name}", f"manifests/{manifest.name}"} <= files:
            raise ValueError("the private archive could not be verified after upload")
        receipt = {"repo": repo, "revision": commit.oid, **json.loads(manifest.read_text())}
        if block == 3:
            counts = {}
            families = Counter()
            for number, name in enumerate(("block-01-revalidated", "block-02-released", "block-03-released"), 1):
                path = hf_hub_download(repo, f"manifests/{name}.json", repo_type=REPO_TYPE, revision=commit.oid)
                released = json.loads(Path(path).read_text())
                counts[number] = released["rows"]
                families.update(released["by_family"])
                if f"data/{name}.parquet" not in files:
                    raise ValueError("a released block is absent from the final private revision")
                published = hf_hub_download(repo, f"data/{name}.parquet", repo_type=REPO_TYPE, revision=commit.oid)
                with Path(published).open("rb") as content:
                    digest = hashlib.file_digest(content, "sha256").hexdigest()
                if digest != released["sha256"] or pq.ParquetFile(published).metadata.num_rows != released["rows"]:
                    raise ValueError("a published block does not match its manifest")
            receipt.update(
                block_rows=counts,
                total_rows=sum(counts.values()),
                released_by_family=families,
                prior_screen_exclusions=prior_removed,
            )
            prefix = f"{campaign.ROOT}/block-03"
            bank_path = common.StoragePath(f"{prefix}/bank.json")
            bank = json.loads(bank_path.read_text())
            common.StoragePath(f"{prefix}/release.json").write_text(json.dumps(receipt))
            bank_path.write_text(json.dumps({**bank, "status": "released", "review": review}))
        print(
            "TRACE_REPAIR_HF_ARCHIVE",
            json.dumps(receipt),
            flush=True,
        )


def stage(block: int = 1) -> None:
    """Write the checked archive to private regional storage for a later Hub upload."""
    with TemporaryDirectory(prefix="trace-repair-stage-") as temporary:
        parquet, manifest, card = export_snapshot(Path(temporary), block)
        prefix = f"{common.OUTPUT}/archives/{parquet.stem}"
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
    parser.add_argument("--block", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--clean-sample-sha256")
    parser.add_argument("--clean-findings-sha256")
    parser.add_argument("--trim-prior-pattern-hits", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    review = None
    if args.trim_prior_pattern_hits and args.block != 3:
        parser.error("the prior snapshot correction is only part of the final Block 3 commit")
    if args.block == 3:
        if args.stage or not (args.clean_sample_sha256 and args.clean_findings_sha256):
            parser.error("Block 3 publication requires an independently clean sample and its review digest")
        review = final_block_review(args.clean_sample_sha256, args.clean_findings_sha256)
    if args.stage:
        stage(args.block)
        return
    try:
        publish(args.repo, args.block, review, trim_prior=args.trim_prior_pattern_hits)
    except HfHubHTTPError as error:
        raise SystemExit(f"Hugging Face archive request failed with HTTP {error.response.status_code}") from None


if __name__ == "__main__":
    main()
