# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair one exact authored replay and publish a license-checked revision."""

import argparse
import base64
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from zephyr.readers import iter_parquet_row_groups

from experiments.post_training.task_curation.license_check import check_target, input_target

ROOT = StoragePath("s3://marin-us-east-02a/marin/rl-data/atlas/taskforge-intake/2026.12.07.1")


@dataclass(frozen=True)
class OracleRepair:
    repository: str
    source_id: str
    baseline: str
    repaired: str
    row: int
    population: int
    task_id: str
    atlas_task_suffix: str
    working_directory: str
    output_path: str
    old_task_sha: str
    new_task_sha: str

    @property
    def atlas_task_id(self):
        return f"{self.source_id}-{self.atlas_task_suffix}"


REPAIRS = {
    "glm": OracleRepair(
        repository="open-athena/forge-main-remainder-candidate-20261207",
        source_id="Marin:forge-main-remainder-20261207",
        baseline="87ae83c812f7047b0078fd2afab63dcdb6814de3",
        repaired="8b004a331386e2f2060ca169602dffe48babbb75",
        row=5569,
        population=7698,
        task_id="d25.econometrics.randomized-analysis/24",
        atlas_task_suffix="8eddd82844ced50df5295af7bc2c90a3fbb4a0853d1a5f620dc5bea5113975d0",
        working_directory="/",
        output_path="/app/analysis.json",
        old_task_sha="ed8d936fd9690947e6f37e3f9747160ef23ec44d97c887e9134bb7da0b81da08",
        new_task_sha="936fc917001847f6fa94209441ca032ced2de05df6abda2a3362f9285d2a534a",
    ),
    "kimi": OracleRepair(
        repository="open-athena/taskforge-kimi-rich-candidate-20261207",
        source_id="Marin:taskforge-kimi-rich-20261207",
        baseline="803dd5b032a9f680c5f80ba18972e7698747b6f9",
        repaired="9cb77048bbada95b72441191648956315815f940",
        row=738,
        population=836,
        task_id="d21.forestry.inventory/03",
        atlas_task_suffix="f870cc407acc1bbdcc65a15f4264f118103c96a7b2be38d9189e0f4ecb682fac",
        working_directory="/app",
        output_path="/app/output/sale_summary.json",
        old_task_sha="42773fc21b47e260dd12a474a4b562417ce856da57b90867bda1f5451d4fffd0",
        new_task_sha="1d856fffd6b48e2ff7f36495003417e132c266632f976b987736f6b17c1919c8",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(spec, name, revision):
    return Path(hf_hub_download(spec.repository, name, repo_type="dataset", revision=revision))


def license_check(spec, revision):
    result = check_target(replace(input_target(f"{spec.repository}@{revision}"), source_id=spec.source_id), None)
    if result["verdict"] != "PASS":
        raise ValueError("The candidate license check did not pass")
    return result


def fix(spec, row, receipt):
    input_sha = hashlib.sha256(row["task_spec"].encode()).hexdigest()
    if input_sha != row["task_sha256"] or input_sha != spec.old_task_sha:
        raise ValueError("The original row hash changed")
    task = json.loads(row["task_spec"])
    if task["id"] != row["path"] or task["id"] != spec.task_id:
        raise ValueError("The source row has an unexpected task ID")
    if task["environment_requirements"]["working_directory"] != spec.working_directory:
        raise ValueError("The original row does not match the measured actor contract")
    (script,) = [resource for resource in task["resources"]["oracle"] if resource["path"] == "solution/solve.sh"]
    original = base64.b64decode(script["source"]["content_base64"])
    mkdir = f"mkdir -p {PurePosixPath(spec.output_path).parent}".encode()
    if f"'{spec.output_path}'".encode() not in original or mkdir in original:
        raise ValueError("The authored control script does not match the measured defect")
    shebang, _, body = original.partition(b"\n")
    if shebang != b"#!/bin/sh":
        raise ValueError("The authored oracle has an unexpected interpreter")
    revised = shebang + b"\n" + mkdir + b" || exit 1\n" + body
    script["source"]["content_base64"] = base64.b64encode(revised).decode()
    TaskSpec.model_validate(task)
    serialized = json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    sha256 = hashlib.sha256(serialized.encode()).hexdigest()
    if sha256 != spec.new_task_sha:
        raise ValueError("The repaired task differs from the published revision")
    repaired = {**row, "task_spec": serialized, "task_sha256": sha256}
    evidence = {
        "task_id": task["id"],
        "measured_atlas_task_id": spec.atlas_task_id,
        "row": spec.row,
        "original_task_sha256": input_sha,
        "revised_task_sha256": sha256,
        "file": "solution/solve.sh",
        "change": f"Create the parent directory for the existing authored output at {spec.output_path}.",
        "regional_control_receipt": str(receipt),
    }
    return repaired, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=tuple(REPAIRS))
    args = parser.parse_args()
    spec = REPAIRS[args.cohort]
    configure_coreweave_s3()
    storage = ROOT / args.cohort
    receipt = storage / "oracle-directory-canary.json"
    control = json.loads(receipt.read_text())
    if control["task_id"] != spec.atlas_task_id or {c["check"]: c["status"] for c in control["checks"]} != {
        "golden": "pass",
        "empty": "pass",
    }:
        raise ValueError("The exact task's golden and no-op controls must pass before repinning")
    api = HfApi()
    old_repo = api.dataset_info(spec.repository, revision=spec.baseline)
    if old_repo.sha != spec.baseline or not old_repo.private:
        raise ValueError("The original source is not the intended private pin")
    license_check(spec, spec.baseline)
    manifest = json.loads(download(spec, "candidate-manifest.json", spec.baseline).read_text())
    original = download(spec, "tasks.parquet", spec.baseline)
    history = download(spec, "historical-quality.jsonl", spec.baseline)
    if (
        digest(original) != manifest["files"]["tasks.parquet"]
        or digest(history) != manifest["files"]["historical-quality.jsonl"]
    ):
        raise ValueError("The original pin disagrees with its manifest")
    with TemporaryDirectory(prefix="taskforge-candidate-oracle-") as scratch:
        folder = Path(scratch)
        parquet = pq.ParquetFile(original)
        if parquet.metadata.num_rows != spec.population:
            raise ValueError("Original population size changed")
        output = folder / "tasks.parquet"
        offset = 0
        repaired = None
        with pq.ParquetWriter(output, parquet.schema_arrow) as writer:
            for batch in iter_parquet_row_groups(parquet):
                if offset <= spec.row < offset + batch.num_rows:
                    records = batch.to_pylist()
                    position = spec.row - offset
                    records[position], repaired = fix(spec, records[position], receipt)
                    writer.write_table(pa.Table.from_pylist(records, schema=parquet.schema_arrow))
                else:
                    writer.write_table(batch)
                offset += batch.num_rows
        if offset != spec.population or repaired is None:
            raise ValueError("The measured source row was not found")
        manifest["files"]["tasks.parquet"] = digest(output)
        manifest["oracle_repairs"] = [repaired]
        manifest["supersedes_revision"] = spec.baseline
        document = folder / "candidate-manifest.json"
        document.write_text(json.dumps(manifest, indent=2) + "\n")
        latest = api.dataset_info(spec.repository)
        if not latest.private:
            raise ValueError("The candidate repository visibility changed")
        if latest.sha == spec.baseline:
            latest_revision = api.create_commit(
                spec.repository,
                repo_type="dataset",
                parent_commit=spec.baseline,
                operations=[CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=p) for p in (output, document)],
                commit_message=f"Repair the parent directory in one authored {args.cohort} oracle replay",
            ).oid
        else:
            latest_revision = spec.repaired
        for expected in (output, document, history):
            if digest(download(spec, expected.name, latest_revision)) != digest(expected):
                raise ValueError(f"Candidate read-back differs for {expected.name}")
    verdict = license_check(spec, latest_revision)
    (storage / "candidate-license-check-oracle-repair.json").write_text(json.dumps(verdict, indent=2) + "\n")
    manifest.update(repository=spec.repository, revision=latest_revision, license_verdict=verdict["verdict"])
    (storage / "candidate-pin-oracle-repair.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"revision": latest_revision, "counts": manifest["counts"], "repair": repaired}, sort_keys=True))


if __name__ == "__main__":
    main()
