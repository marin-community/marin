# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Publish one license-checked private Taskforge input and verify its exact pin."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.license_check import check_target, input_target

PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/taskforge-intake/2026.12.07.1"
COHORTS = {
    "glm": (
        "Marin:forge-main-remainder-20261207",
        "open-athena/forge-main-remainder-candidate-20261207",
        7698,
        61,
        8,
        "87ae83c812f7047b0078fd2afab63dcdb6814de3",
    ),
    "kimi": (
        "Marin:taskforge-kimi-rich-20261207",
        "open-athena/taskforge-kimi-rich-candidate-20261207",
        836,
        189,
        4,
        "803dd5b032a9f680c5f80ba18972e7698747b6f9",
    ),
}


def verified(uri, digest):
    data = StoragePath(uri).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Staged artifact changed: {uri}")
    return data


def unpack(source, cohort, shards, destination):
    names = [f"{i:02}" for i in range(shards)]
    if cohort == "glm":
        names.insert(0, "original")
    receipts = [json.loads((source / f"receipt-{name}.json").read_bytes()) for name in names]
    ledger = {}
    ids = set()
    writer = None
    with (destination / "historical-quality.jsonl").open("wb") as history:
        try:
            for receipt in receipts:
                evidence = verified(receipt["history_uri"], receipt["history_sha256"])
                for row in map(json.loads, evidence.splitlines()):
                    if row["id"] in ledger:
                        raise ValueError(f"Duplicate eligibility ledger row: {row['id']}")
                    ledger[row["id"]] = row
                history.write(evidence)
                data = verified(receipt["tasks_uri"], receipt["tasks_sha256"])
                parquet = pq.ParquetFile(pa.BufferReader(data))
                if writer is None:
                    writer = pq.ParquetWriter(destination / "tasks.parquet", parquet.schema_arrow)
                for batch in parquet.iter_batches(batch_size=32):
                    for row in batch.to_pylist():
                        identity = row["path"]
                        if identity in ids or ledger[identity]["status"] != "candidate":
                            raise ValueError(f"Duplicate or ineligible published row: {identity}")
                        task = json.loads(row["task_spec"])
                        if task["id"] != identity or task["grader"]["kind"] == "decision_model":
                            raise ValueError(f"Unexpected task identity or grader: {identity}")
                        if hashlib.sha256(row["task_spec"].encode()).hexdigest() != row["task_sha256"]:
                            raise ValueError(f"Task bytes differ for {identity}")
                        if cohort == "glm":
                            for flag in ("review_notes", "missing_evidence"):
                                if task["labels"][f"forge.{flag}"] != str(ledger[identity][flag]).lower():
                                    raise ValueError(f"Historical quality flag was lost: {identity}: {flag}")
                        ids.add(identity)
                    writer.write_batch(batch)
        finally:
            if writer is not None:
                writer.close()
    expected = {identity for identity, row in ledger.items() if row["status"] == "candidate"}
    if ids != expected:
        raise ValueError("Candidate payload differs from the eligibility ledger")
    return ledger, receipts


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def license_check(source_id, repo, revision):
    result = check_target(replace(input_target(f"{repo}@{revision}"), source_id=source_id), None)
    if result["verdict"] != "PASS":
        raise ValueError(f"License gate did not permit {source_id} at {revision}: {result['rule_id']}")
    return result


def require_private_revision(api, repo, revision):
    info = api.dataset_info(repo, revision=revision)
    if not info.private or info.sha != revision:
        raise ValueError(f"Expected an immutable private revision of {repo}@{revision}")
    return info


def download(repo, name, revision):
    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision))


def publish_candidate(api, repo, source_id, parent, recorded_pin, files, unchanged, message):
    """Publish against the verified parent or check the recorded immutable result."""
    latest = api.dataset_info(repo)
    if not latest.private:
        raise ValueError(f"The candidate repository is no longer private: {repo}")
    if latest.sha == parent:
        revision = api.create_commit(
            repo,
            repo_type="dataset",
            parent_commit=parent,
            operations=[CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=p) for p in files],
            commit_message=message,
        ).oid
    else:
        revision = recorded_pin
    require_private_revision(api, repo, revision)
    for path in (*files, *unchanged):
        if digest_file(download(repo, path.name, revision)) != digest_file(path):
            raise ValueError(f"Private candidate readback changed: {path.name}")
    return revision, license_check(source_id, repo, revision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=tuple(COHORTS))
    parser.add_argument("license_revision")
    args = parser.parse_args()
    configure_coreweave_s3()
    source_id, repo, expected, excluded, shards, recorded_pin = COHORTS[args.cohort]
    source = StoragePath(PREFIX) / args.cohort
    api = HfApi()
    require_private_revision(api, repo, args.license_revision)
    license_check(source_id, repo, args.license_revision)
    with TemporaryDirectory(prefix=f"forge-{args.cohort}-candidate-") as temporary:
        folder = Path(temporary)
        ledger, receipts = unpack(source, args.cohort, shards, folder)
        counts = dict(Counter(row["status"] for row in ledger.values()))
        if counts != {"candidate": expected, "user_excluded_decision_model": excluded}:
            raise ValueError(f"Unexpected eligibility counts: {counts}")
        summary = {
            "source_id": source_id,
            "license_seed_revision": args.license_revision,
            "counts": counts,
            "candidate_review_notes": sum(
                row["review_notes"] for row in ledger.values() if row["status"] == "candidate"
            ),
            "candidate_missing_evidence": sum(
                row["missing_evidence"] for row in ledger.values() if row["status"] == "candidate"
            ),
            "candidate_flagged_union": sum(
                row["review_notes"] or row["missing_evidence"] for row in ledger.values() if row["status"] == "candidate"
            ),
            "staged_parts": receipts,
        }
        summary["files"] = {p.name: digest_file(p) for p in folder.iterdir()}
        (folder / "candidate-manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        revision, result = publish_candidate(
            api,
            repo,
            source_id,
            args.license_revision,
            recorded_pin,
            sorted(folder.iterdir()),
            (),
            "Stage Taskforge candidates and per-task historical evidence",
        )
    (source / "candidate-license-check.json").write_text(json.dumps(result, indent=2) + "\n")
    summary.update({"repository": repo, "revision": revision, "license_verdict": result["verdict"]})
    (source / "candidate-pin.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "source_id",
                    "repository",
                    "revision",
                    "counts",
                    "candidate_review_notes",
                    "candidate_missing_evidence",
                    "candidate_flagged_union",
                    "license_verdict",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
