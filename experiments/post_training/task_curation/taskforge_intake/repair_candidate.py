# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay one measured Taskforge candidate repair and check the resulting pin."""

import argparse
import base64
import hashlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from zephyr.readers import iter_parquet_row_groups

from experiments.post_training.task_curation.taskforge_intake.publish import (
    digest_file,
    download,
    license_check,
    publish_candidate,
    require_private_revision,
)

ROOT = StoragePath("s3://marin-us-east-02a/marin/rl-data/atlas/taskforge-intake/2026.12.07.1")
OLD_GRADER_SHA = "351c1a105617f67b38a4672c8d5f1959260007b9a0f82200e1776b84cdce8236"
NEW_GRADER_SHA = "e25d70715a855f66d13105f96eed2ffd44827564c3de403dd0ef86e88d6ff828"


@dataclass(frozen=True)
class CandidateRepair:
    repository: str
    source_id: str
    baseline: str
    repaired: str
    row: int
    population: int
    task_id: str
    atlas_task_suffix: str
    old_task_sha: str
    new_task_sha: str
    transform: Callable[["CandidateRepair", dict, StoragePath], tuple[str, dict]]
    working_directory: str = ""
    output_path: str = ""

    @property
    def atlas_task_id(self):
        return f"{self.source_id}-{self.atlas_task_suffix}"


def read_controls(receipt):
    raw = receipt.read_bytes()
    evidence = json.loads(raw)
    if {item["check"]: item["status"] for item in evidence["checks"]} != {"golden": "pass", "empty": "pass"}:
        raise ValueError("The exact task's golden and no-op controls must pass before repinning")
    return evidence, hashlib.sha256(raw).hexdigest()


def fix_oracle(spec, task, storage):
    receipt = storage / "oracle-directory-canary.json"
    evidence, _ = read_controls(receipt)
    if evidence["task_id"] != spec.atlas_task_id:
        raise ValueError("The oracle receipt belongs to a different task")
    if task["environment_requirements"]["working_directory"] != spec.working_directory:
        raise ValueError("The original row has a different working directory")
    file = "solution/solve.sh"
    (script,) = [resource for resource in task["resources"]["oracle"] if resource["path"] == file]
    original = base64.b64decode(script["source"]["content_base64"])
    mkdir = f"mkdir -p {PurePosixPath(spec.output_path).parent}".encode()
    if f"'{spec.output_path}'".encode() not in original or mkdir in original:
        raise ValueError("The authored control script does not match the measured defect")
    shebang, _, body = original.partition(b"\n")
    if shebang != b"#!/bin/sh":
        raise ValueError("The authored oracle has an unexpected interpreter")
    patched = shebang + b"\n" + mkdir + b" || exit 1\n" + body
    script["source"]["content_base64"] = base64.b64encode(patched).decode()
    return "oracle_repairs", {
        "file": file,
        "change": f"Create the parent directory for the existing authored output at {spec.output_path}.",
        "regional_control_receipt": str(receipt),
    }


def fix_grader(spec, task, storage):
    receipt = storage / "controls.json"
    evidence, receipt_sha = read_controls(receipt)
    if (
        evidence["atlas_task_id"] != spec.atlas_task_id
        or evidence["source"]["revision"] != spec.baseline
        or evidence["source"]["row"] != f"tasks.parquet:{spec.row}"
        or evidence["original_grader_sha256"] != OLD_GRADER_SHA
        or evidence["repaired_grader_sha256"] != NEW_GRADER_SHA
    ):
        raise ValueError("Retest evidence does not qualify the exact repaired grader bytes")
    (resource,) = [item for item in task["resources"]["verifier"] if item["path"] == "grade.py"]
    original = base64.b64decode(resource["source"]["content_base64"])
    if hashlib.sha256(original).hexdigest() != OLD_GRADER_SHA:
        raise ValueError("The authored grader differs from the measured grader")
    patch = Path(__file__).with_name("glm") / "grader_result_file.patch"
    with TemporaryDirectory(prefix="forge-grader-patch-") as scratch:
        source = Path(scratch) / "grade.py"
        revised = Path(scratch) / "revised.py"
        source.write_bytes(original)
        subprocess.run(["patch", "-F", "0", "-o", str(revised), str(source), str(patch)], check=True)
        grade = revised.read_bytes()
    if hashlib.sha256(grade).hexdigest() != NEW_GRADER_SHA:
        raise ValueError("The amended grader differs from the tested bytes")
    resource["source"]["content_base64"] = base64.b64encode(grade).decode()
    return "grader_repairs", {
        "file": "grade.py",
        "original_grader_sha256": OLD_GRADER_SHA,
        "revised_grader_sha256": NEW_GRADER_SHA,
        "change": "Create and clean up a per-cohort result file owned by the unprivileged grader subprocess.",
        "regional_control_receipt": str(receipt),
        "regional_control_receipt_sha256": receipt_sha,
    }


REPAIRS = {
    "glm": CandidateRepair(
        repository="open-athena/forge-main-remainder-candidate-20261207",
        source_id="Marin:forge-main-remainder-20261207",
        baseline="87ae83c812f7047b0078fd2afab63dcdb6814de3",
        repaired="8b004a331386e2f2060ca169602dffe48babbb75",
        row=5569,
        population=7698,
        task_id="d25.econometrics.randomized-analysis/24",
        atlas_task_suffix="8eddd82844ced50df5295af7bc2c90a3fbb4a0853d1a5f620dc5bea5113975d0",
        transform=fix_oracle,
        working_directory="/",
        output_path="/app/analysis.json",
        old_task_sha="ed8d936fd9690947e6f37e3f9747160ef23ec44d97c887e9134bb7da0b81da08",
        new_task_sha="936fc917001847f6fa94209441ca032ced2de05df6abda2a3362f9285d2a534a",
    ),
    "kimi": CandidateRepair(
        repository="open-athena/taskforge-kimi-rich-candidate-20261207",
        source_id="Marin:taskforge-kimi-rich-20261207",
        baseline="803dd5b032a9f680c5f80ba18972e7698747b6f9",
        repaired="9cb77048bbada95b72441191648956315815f940",
        row=738,
        population=836,
        task_id="d21.forestry.inventory/03",
        atlas_task_suffix="f870cc407acc1bbdcc65a15f4264f118103c96a7b2be38d9189e0f4ecb682fac",
        transform=fix_oracle,
        working_directory="/app",
        output_path="/app/output/sale_summary.json",
        old_task_sha="42773fc21b47e260dd12a474a4b562417ce856da57b90867bda1f5451d4fffd0",
        new_task_sha="1d856fffd6b48e2ff7f36495003417e132c266632f976b987736f6b17c1919c8",
    ),
    "glm-grader": CandidateRepair(
        repository="open-athena/forge-main-remainder-candidate-20261207",
        source_id="Marin:forge-main-remainder-20261207",
        baseline="8b004a331386e2f2060ca169602dffe48babbb75",
        repaired="b2d85dbc6994d7500ee3386189b687f72e4fdcc3",
        row=6395,
        population=7698,
        task_id="d20.exposure.event/11",
        atlas_task_suffix="539476e81881ac4054f7fe7e63f943a7799a81df3f54a03cc7b91685de32d82a",
        old_task_sha="2161052788f09061faf88ffcc7590b3b699a56cf373dd9420a31b9f4f7130f02",
        new_task_sha="aa52302b2ba214bade37acf96bb1e520f76bfec0bc886e27647c2e54d101072c",
        transform=fix_grader,
    ),
}


def repair_row(spec, row, storage):
    input_sha = hashlib.sha256(row["task_spec"].encode()).hexdigest()
    if input_sha != row["task_sha256"] or input_sha != spec.old_task_sha:
        raise ValueError("The original row hash changed")
    task = json.loads(row["task_spec"])
    if task["id"] != row["path"] or task["id"] != spec.task_id:
        raise ValueError("The source row has an unexpected task ID")
    section, detail = spec.transform(spec, task, storage)
    TaskSpec.model_validate(task)
    serialized = json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    sha256 = hashlib.sha256(serialized.encode()).hexdigest()
    if sha256 != spec.new_task_sha:
        raise ValueError("The repaired task differs from the published revision")
    evidence = {
        "task_id": task["id"],
        "measured_atlas_task_id": spec.atlas_task_id,
        "row": spec.row,
    }
    if section == "grader_repairs":
        evidence["file"] = detail["file"]
    evidence.update(original_task_sha256=input_sha, revised_task_sha256=sha256, **detail)
    return {**row, "task_spec": serialized, "task_sha256": sha256}, section, evidence


def repair_parquet(spec, infile, outfile, storage):
    parquet = pq.ParquetFile(infile)
    if parquet.metadata.num_rows != spec.population:
        raise ValueError("Original population size changed")
    index = 0
    evidence = None
    with pq.ParquetWriter(outfile, parquet.schema_arrow) as writer:
        for batch in iter_parquet_row_groups(parquet):
            if index <= spec.row < index + batch.num_rows:
                rows = batch.to_pylist()
                position = spec.row - index
                rows[position], section, evidence = repair_row(spec, rows[position], storage)
                writer.write_table(pa.Table.from_pylist(rows, schema=parquet.schema_arrow))
            else:
                writer.write_table(batch)
            index += batch.num_rows
    if index != spec.population or evidence is None:
        raise ValueError("Did not write the complete candidate population and repair row")
    return section, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repair", choices=tuple(REPAIRS))
    args = parser.parse_args()
    spec = REPAIRS[args.repair]
    configure_coreweave_s3()
    grader = args.repair == "glm-grader"
    storage = ROOT / ("glm/grade-permissions-repair" if grader else args.repair)
    api = HfApi()
    require_private_revision(api, spec.repository, spec.baseline)
    license_check(spec.source_id, spec.repository, spec.baseline)
    manifest = json.loads(download(spec.repository, "candidate-manifest.json", spec.baseline).read_text())
    tasks = download(spec.repository, "tasks.parquet", spec.baseline)
    history = download(spec.repository, "historical-quality.jsonl", spec.baseline)
    if any(digest_file(path) != manifest["files"][path.name] for path in (tasks, history)):
        raise ValueError("The baseline disagrees with its manifest")
    with TemporaryDirectory(prefix="taskforge-candidate-repair-") as scratch:
        folder = Path(scratch)
        output = folder / tasks.name
        section, evidence = repair_parquet(spec, tasks, output, storage)
        manifest["files"][output.name] = digest_file(output)
        manifest[section] = [*manifest.get(section, []), evidence]
        manifest["supersedes_revision"] = spec.baseline
        manifest_path = folder / "candidate-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        revision, verdict = publish_candidate(
            api,
            spec.repository,
            spec.source_id,
            spec.baseline,
            spec.repaired,
            (output, manifest_path),
            (history,),
            f"Repair the measured Taskforge control for {spec.task_id}",
        )
    suffix = "" if grader else "-oracle-repair"
    (storage / f"candidate-license-check{suffix}.json").write_text(json.dumps(verdict, indent=2) + "\n")
    manifest.update(repository=spec.repository, revision=revision, license_verdict=verdict["verdict"])
    (storage / f"candidate-pin{suffix}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"revision": revision, "counts": manifest["counts"], "repair": evidence}))


if __name__ == "__main__":
    main()
