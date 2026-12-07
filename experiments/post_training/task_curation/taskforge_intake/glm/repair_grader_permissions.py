# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply the tested result-file repair to the exact GLM candidate row."""

import base64
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from zephyr.readers import iter_parquet_row_groups

from experiments.post_training.task_curation.license_check import check_target, input_target

ROOT = StoragePath(
    "s3://marin-us-east-02a/marin/rl-data/atlas/taskforge-intake/2026.12.07.1/glm/grade-permissions-repair"
)
REPO = "open-athena/forge-main-remainder-candidate-20261207"
OLD_PIN = "8b004a331386e2f2060ca169602dffe48babbb75"
SOURCE_ID = "Marin:forge-main-remainder-20261207"
INDEX = 6395
ROW_ID = "d20.exposure.event/11"
OLD_ROW_SHA = "2161052788f09061faf88ffcc7590b3b699a56cf373dd9420a31b9f4f7130f02"
ATLAS_ID = SOURCE_ID + "-539476e81881ac4054f7fe7e63f943a7799a81df3f54a03cc7b91685de32d82a"
OLD_GRADER_SHA = "351c1a105617f67b38a4672c8d5f1959260007b9a0f82200e1776b84cdce8236"
NEW_GRADER_SHA = "e25d70715a855f66d13105f96eed2ffd44827564c3de403dd0ef86e88d6ff828"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(name, revision):
    return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=revision))


def license_check(revision):
    result = check_target(replace(input_target(f"{REPO}@{revision}"), source_id=SOURCE_ID), None)
    if result["verdict"] != "PASS":
        raise ValueError("The GLM candidate license check did not pass")
    return result


def repair_row(row):
    if (row["path"], row["task_sha256"]) != (ROW_ID, OLD_ROW_SHA):
        raise ValueError("The source row does not match the diagnosed task")
    if hashlib.sha256(row["task_spec"].encode()).hexdigest() != OLD_ROW_SHA:
        raise ValueError("The source row content differs from its original hash")
    task = json.loads(row["task_spec"])
    (resource,) = [item for item in task["resources"]["verifier"] if item["path"] == "grade.py"]
    original = base64.b64decode(resource["source"]["content_base64"])
    if hashlib.sha256(original).hexdigest() != OLD_GRADER_SHA:
        raise ValueError("The authored grader differs from the measured grader")
    patch = Path(__file__).with_name("grader_result_file.patch")
    with TemporaryDirectory(prefix="forge-grader-patch-") as scratch:
        source = Path(scratch) / "grade.py"
        revised = Path(scratch) / "revised.py"
        source.write_bytes(original)
        subprocess.run(["patch", "-F", "0", "-o", str(revised), str(source), str(patch)], check=True)
        grade = revised.read_bytes()
    if hashlib.sha256(grade).hexdigest() != NEW_GRADER_SHA:
        raise ValueError("The amended grader differs from the tested bytes")
    resource["source"]["content_base64"] = base64.b64encode(grade).decode()
    TaskSpec.model_validate(task)
    serialized = json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return {**row, "task_spec": serialized, "task_sha256": hashlib.sha256(serialized.encode()).hexdigest()}


def main():
    configure_coreweave_s3()
    evidence_path = ROOT / "controls.json"
    evidence_bytes = evidence_path.read_bytes()
    evidence = json.loads(evidence_bytes)
    expected = {"golden": "pass", "empty": "pass"}
    checks = {item["check"]: item["status"] for item in evidence["checks"]}
    if (
        evidence["atlas_task_id"] != ATLAS_ID
        or evidence["source"]["revision"] != OLD_PIN
        or evidence["source"]["row"] != f"tasks.parquet:{INDEX}"
        or checks != expected
        or evidence["original_grader_sha256"] != OLD_GRADER_SHA
        or evidence["repaired_grader_sha256"] != NEW_GRADER_SHA
    ):
        raise ValueError("Retest evidence does not qualify the exact repaired grader bytes")
    api = HfApi()
    baseline = api.dataset_info(REPO, revision=OLD_PIN)
    if not baseline.private or baseline.sha != OLD_PIN:
        raise ValueError("The baseline is not the expected private pin")
    license_check(OLD_PIN)
    manifest = json.loads(download("candidate-manifest.json", OLD_PIN).read_text())
    tasks = download("tasks.parquet", OLD_PIN)
    historical = download("historical-quality.jsonl", OLD_PIN)
    if digest(tasks) != manifest["files"][tasks.name] or digest(historical) != manifest["files"][historical.name]:
        raise ValueError("The baseline disagrees with its manifest")
    with TemporaryDirectory(prefix="glm-grader-permissions-") as scratch:
        folder = Path(scratch)
        output = folder / "tasks.parquet"
        parquet = pq.ParquetFile(tasks)
        offset = 0
        revised = None
        with pq.ParquetWriter(output, parquet.schema_arrow) as writer:
            for batch in iter_parquet_row_groups(parquet):
                if offset <= INDEX < offset + batch.num_rows:
                    rows = batch.to_pylist()
                    revised = repair_row(rows[INDEX - offset])
                    rows[INDEX - offset] = revised
                    writer.write_table(pa.Table.from_pylist(rows, schema=parquet.schema_arrow))
                else:
                    writer.write_table(batch)
                offset += batch.num_rows
        if offset != parquet.metadata.num_rows or offset != manifest["counts"]["candidate"] or revised is None:
            raise ValueError("Did not write the complete candidate population")
        repair = {
            "task_id": ROW_ID,
            "measured_atlas_task_id": ATLAS_ID,
            "row": INDEX,
            "file": "grade.py",
            "original_task_sha256": OLD_ROW_SHA,
            "revised_task_sha256": revised["task_sha256"],
            "original_grader_sha256": OLD_GRADER_SHA,
            "revised_grader_sha256": NEW_GRADER_SHA,
            "change": "Create and clean up a per-cohort result file owned by the unprivileged grader subprocess.",
            "regional_control_receipt": str(evidence_path),
            "regional_control_receipt_sha256": hashlib.sha256(evidence_bytes).hexdigest(),
        }
        manifest["grader_repairs"] = [*manifest.get("grader_repairs", []), repair]
        manifest["supersedes_revision"] = OLD_PIN
        manifest["files"]["tasks.parquet"] = digest(output)
        manifest_path = folder / "candidate-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        latest = api.dataset_info(REPO)
        if not latest.private:
            raise ValueError("The candidate repository visibility changed")
        if latest.sha == OLD_PIN:
            revision = api.create_commit(
                REPO,
                repo_type="dataset",
                parent_commit=OLD_PIN,
                operations=[CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=f) for f in (output, manifest_path)],
                commit_message="Repair result-file ownership for the GLM exposure-event grader",
            ).oid
        else:
            revision = latest.sha
        for file in (output, manifest_path, historical):
            if digest(download(file.name, revision)) != digest(file):
                raise ValueError(f"Private candidate read-back differs for {file.name}")
    verdict = license_check(revision)
    (ROOT / "candidate-license-check.json").write_text(json.dumps(verdict, indent=2) + "\n")
    manifest.update(repository=REPO, revision=revision, license_verdict=verdict["verdict"])
    (ROOT / "candidate-pin.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"revision": revision, "counts": manifest["counts"], "repair": repair}))


if __name__ == "__main__":
    main()
