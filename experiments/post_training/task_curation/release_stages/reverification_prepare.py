# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage exact panels and run paired static audits on registered regional CPU workers."""

import hashlib
import json
import os
import subprocess
import tarfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.sources import conversion_shards, staged_raw_file_rows
from zephyr.context import ZephyrContext

from experiments.post_training.task_curation.campaign import CampaignRuntime
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.local import local_client
from experiments.post_training.task_curation.pipeline import (
    DownloadRequest,
    download_identity,
    download_source,
    source_files,
)
from experiments.post_training.task_curation.release_stages.definition_process import freeze_value, thaw_value
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DefinitionProbe,
    SampleCandidate,
    TaskProbe,
    compare_definitions,
    stratified_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_evidence import (
    baseline_from_complete_static_audit,
    baseline_from_filter,
    stage_verified,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)
from experiments.post_training.task_curation.release_stages.reverification_replacement import (
    SampleReplacement,
    replacement_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_static_evidence import qualification_route

UV_DRIVER_ENVIRONMENT_KEYS = frozenset(
    {"UV_PROJECT_ENVIRONMENT", "UV_PROJECT", "UV_WORKING_DIRECTORY", "UV_PYTHON", "VIRTUAL_ENV"}
)


@dataclass(frozen=True)
class SampleContracts:
    grader: str
    backend: str
    blocker_contract: str


def definition_environment(root: Path) -> dict[str, str]:
    """Keep the frozen checkout independent of the Iris driver's activated uv project."""
    return {
        **{key: value for key, value in os.environ.items() if key not in UV_DRIVER_ENVIRONMENT_KEYS},
        "PYTHONPATH": str(root),
    }


def descriptors(document: dict) -> SampleContracts:
    """Stratify by contracts without running a full-population static audit again."""
    grader = document.get("grader") or {}
    environment = document.get("environment_requirements") or {}
    grading = grader.get("environment") or {}
    integrity = document.get("integrity_contract") or {}
    return SampleContracts(
        json.dumps({key: grader.get(key) for key in ("kind", "mode")}, sort_keys=True),
        canonical_sha256(
            {
                "actor": {key: environment.get(key) for key in ("command_semantics", "docker_image", "packages_lock")},
                "grader": {key: grading.get(key) for key in ("command_semantics", "docker_image", "packages_lock")},
            }
        ),
        canonical_sha256(
            {
                "integrity": {
                    key: integrity.get(key) for key in ("id", "version", "dependency_state", "harness_policy")
                },
                "providers": environment.get("tool_providers"),
                "build": bool(environment.get("docker_build")),
            }
        ),
    )


def population_sample(source: SourceReverification, replacement: SampleReplacement | None = None):
    digest = hashlib.sha256()

    def candidates():
        paths = sorted((StoragePath(source.population["specs_output_dir"]) / "*.parquet").glob(), key=str)
        if not paths:
            raise ValueError("The exact frozen population has no TaskSpec shards")
        for path in paths:
            index = 0
            with path.open("rb") as stream:
                for batch in pq.ParquetFile(stream).iter_batches(batch_size=16, columns=["task_spec"]):
                    for row in batch.to_pylist():
                        encoded = row["task_spec"]
                        document = json.loads(encoded)
                        digest.update(encoded.encode())
                        contracts = descriptors(document)
                        yield SampleCandidate(
                            task_id=document["id"],
                            task_sha256=canonical_sha256(document),
                            shard_uri=str(path),
                            row_index=index,
                            grader=contracts.grader,
                            backend=contracts.backend,
                            blocker_contract=contracts.blocker_contract,
                        )
                        index += 1

    sample = (
        stratified_sample(source.source_id, candidates())
        if replacement is None
        else replacement_sample(replacement, candidates())
    )
    if sample.population != source.current_input["measured_tasks"]:
        raise ValueError("The sampled population count differs from the exact actor input")
    expected = {source.current_input["task_specs_sha256"]}
    if source.static_audit is not None:
        audit = read_ref(source.static_audit)
        if audit["input"] != source.current_input or audit["source_id"] != source.source_id:
            raise ValueError("The sealed static scan belongs to another population")
        expected.add(audit["scanned_task_specs_sha256"])
    if digest.hexdigest() not in expected:
        raise ValueError("The TaskSpec stream differs from the actor input and its exact-input sealed scan")
    records = {}
    by_shard = {}
    for candidate in sample.selected:
        by_shard.setdefault(candidate.shard_uri, {})[candidate.row_index] = candidate
    for uri, selected in by_shard.items():
        offset = 0
        with StoragePath(uri).open("rb") as stream:
            parquet = pq.ParquetFile(stream)
            columns = [name for name in ("task_spec", "runtime") if name in parquet.schema_arrow.names]
            for group in range(parquet.num_row_groups):
                count = parquet.metadata.row_group(group).num_rows
                wanted = {index: row for index, row in selected.items() if offset <= index < offset + count}
                if wanted:
                    rows = parquet.read_row_group(group, columns=columns).to_pylist()
                    for index, candidate in wanted.items():
                        row = rows[index - offset]
                        if canonical_sha256(json.loads(row["task_spec"])) != candidate.task_sha256:
                            raise ValueError("A selected TaskSpec changed between the two reads")
                        records[candidate.task_id] = {**row, "runtime": row.get("runtime") or "{}"}
                offset += count
    if set(records) != {row.task_id for row in sample.selected}:
        raise ValueError("The selected task panel is incomplete")
    return sample, records


class RegionalPreparation:
    """Own one job's code environments, acquisition locks, and private scratch files."""

    def __init__(self, plan: ReverificationPlan, scratch: Path, output_root: str):
        self.plan = plan
        self.scratch = scratch
        self.output_root = output_root
        self.environment_lock = threading.Lock()
        self.environments = {}
        self.acquisition_lock = threading.Lock()
        self.acquisitions = {}

    def environment(self, definition):
        with self.environment_lock:
            if definition.code.sha256 in self.environments:
                return self.environments[definition.code.sha256]
            root = self.scratch / "code" / definition.code.sha256
            archive = stage_verified(definition.code, self.scratch / "archives" / f"{definition.code.sha256}.tar")
            root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as bundle:
                bundle.extractall(root, filter="data")
            environment = {**definition_environment(root), "UV_PROJECT_ENVIRONMENT": str(root / ".venv")}
            with (root.parent / f"{definition.code.sha256}-environment.log").open("w") as log:
                subprocess.run(
                    ["uv", "sync", "--frozen", "--project", str(root)],
                    cwd=root,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            if not (root / ".venv/bin/python").is_file():
                raise RuntimeError("The frozen definition's own Python environment was not created")
            self.environments[definition.code.sha256] = root
            return root

    def acquire(self, encoded):
        source = thaw_value(encoded)
        key = canonical_sha256(download_identity(source))
        with self.acquisition_lock:
            if key in self.acquisitions:
                return self.acquisitions[key]
            output = f"{self.plan.artifact_root}/raw-inputs/{key}"
            runtime = CampaignRuntime()
            with (
                local_client() as client,
                ZephyrContext(
                    client=client,
                    max_workers=1,
                    chunk_storage_prefix=str(StoragePath(self.output_root) / "scratch" / key),
                ) as context,
            ):
                with runtime.activate(context):
                    download_source(DownloadRequest(source=source, output_path=output), campaign=runtime)
            self.acquisitions[key] = output
            return output

    def raw_records(self, source, records):
        if source.recipe["adapter"] == "task-spec-import":
            return {}, freeze_value(None)
        inputs = {name: self.acquire(value) for name, value in source.recipe["inputs"].items()}
        root = self.acquire(source.recipe["source"])
        definition = thaw_value(source.recipe["source"])
        files = source_files(definition)
        context = ConversionContext(
            inputs={name: StoragePath(uri) for name, uri in inputs.items()},
            grader_environment=thaw_value(source.recipe["grader_environment"]),
        )
        locators = {}
        for task_id, record in records.items():
            task = json.loads(record["task_spec"])
            if (task["source"]["dataset"], task["source"]["revision"]) != (files.dataset, files.revision):
                raise ValueError("The registered row converter reads another frozen upstream pin")
            locators.setdefault(task["source"]["row"], []).append(task_id)
        for shard in conversion_shards(root, files):
            for raw in staged_raw_file_rows(root, shard, files, context):
                for task_id in locators.pop(raw["locator"], []):
                    records[task_id]["raw"] = freeze_value(raw["data"])
            if not locators:
                break
        if locators:
            raise ValueError("The current source reader cannot recover every frozen raw-row locator")
        return inputs, freeze_value(files.decode)

    def static_probe(self, source, sample_ref, records, inputs, decode, *, baseline, docker_build_execution=None):
        definition = source.old_definition if baseline else source.current_definition
        root = self.environment(definition)
        folder = self.scratch / "probes" / canonical_sha256(source.source_id) / ("old" if baseline else "current")
        folder.mkdir(parents=True, exist_ok=True)
        request = {
            "mode": "static",
            "baseline": baseline,
            "adapter": source.recipe["adapter"],
            "code_root": str(root),
            "records": list(records.values()),
            "inputs": inputs,
            "decode": decode,
            "converter": source.recipe["convert"],
            "grader_environment": source.recipe["grader_environment"],
            "controls": source.recipe["controls"],
        }
        if docker_build_execution is not None:
            request["docker_build_execution"] = docker_build_execution
        incoming, outgoing = folder / "request.json", folder / "result.json"
        incoming.write_text(json.dumps(request))
        script = Path(__file__).with_name("definition_process.py")
        environment = definition_environment(root)
        with (folder / "process.log").open("w") as log:
            process = subprocess.run(
                [str(root / ".venv/bin/python"), str(script), "--request", str(incoming), "--output", str(outgoing)],
                cwd=root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=3600,
            )
        if process.returncode:
            diagnostic = seal(
                f"{self.output_root}/diagnostics/{canonical_sha256(str(folder))}.json",
                {"returncode": process.returncode, "output": (folder / "process.log").read_text()},
            )
            raise RuntimeError(f"Static probe failed; private diagnostic {diagnostic.uri} sha256={diagnostic.sha256}")
        result = json.loads(outgoing.read_text())
        return DefinitionProbe(
            source_id=source.source_id,
            definition=definition,
            sample=sample_ref,
            tasks=tuple(TaskProbe.model_validate(row) for row in result["tasks"]),
            elapsed_seconds=result["elapsed_seconds"],
        )

    def source(self, source):
        started = time.monotonic()
        key = canonical_sha256(source.source_id)
        output = f"{self.output_root}/sources/{key}"
        sample, records = population_sample(source)
        sample_ref = seal(f"{output}/sample.json", sample.model_dump(mode="json"))
        inputs, decode = self.raw_records(source, records)
        baseline = None
        if source.oracle_filter is not None:
            path = stage_verified(source.oracle_filter, self.scratch / "evidence" / source.oracle_filter.sha256)
            try:
                baseline = baseline_from_filter(
                    sample,
                    sample_ref,
                    source.old_definition,
                    source.oracle_filter,
                    path,
                    source.declaration,
                    source.current_input,
                )
            except ValueError:
                # An unavailable per-task baseline requires a real old-definition
                # replay; it never becomes an assumed passing outcome.
                baseline = None
        if baseline is None and source.static_audit is not None and source.mode == "static":
            try:
                baseline = baseline_from_complete_static_audit(
                    sample,
                    sample_ref,
                    source.old_definition,
                    source.static_audit,
                    read_ref(source.static_audit),
                    source.current_input,
                )
            except ValueError:
                baseline = None
        baseline_ref = seal(f"{output}/baseline.json", baseline.model_dump(mode="json")) if baseline else None
        if source.mode == "controls":
            prepared = {
                "source": source.model_dump(mode="json"),
                "sample": sample_ref.model_dump(mode="json"),
                "records": records,
                "inputs": inputs,
                "decode": decode,
                "baseline": baseline_ref.model_dump(mode="json") if baseline_ref else None,
            }
            reference = seal(f"{output}/controls-inputs.json", prepared)
            return {
                "source_id": source.source_id,
                "state": "CONTROLS_READY",
                "inputs": reference.model_dump(mode="json"),
                "tasks": len(records),
                "elapsed_seconds": time.monotonic() - started,
            }
        route = qualification_route(source, read_ref(source.static_route)) if source.static_route is not None else None
        if baseline is None:
            baseline = self.static_probe(
                source, sample_ref, records, inputs, decode, baseline=True, docker_build_execution=route
            )
            baseline_ref = seal(f"{output}/baseline.json", baseline.model_dump(mode="json"))
        current = self.static_probe(
            source, sample_ref, records, inputs, decode, baseline=False, docker_build_execution=route
        )
        current_ref = seal(f"{output}/current-static.json", current.model_dump(mode="json"))
        comparison = compare_definitions(sample, sample_ref, baseline, current)
        reference = seal(
            f"{output}/comparison.json",
            {
                "comparison": comparison.model_dump(mode="json"),
                "current_input": source.current_input,
                "current_probe": current_ref.model_dump(mode="json"),
                "baseline_probe": baseline_ref.model_dump(mode="json"),
            },
        )
        return {
            "source_id": source.source_id,
            "state": comparison.state.value,
            "comparison": reference.model_dump(mode="json"),
            "tasks": len(records),
            "probe_seconds": current.elapsed_seconds,
            "elapsed_seconds": time.monotonic() - started,
        }


def run_prepare(plan: ReverificationPlan, plan_ref: ArtifactRef, scratch: Path) -> dict:
    regional_worker(plan.cluster, plan.artifact_root, plan.artifact_root)
    attempt = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex
    output_root = str(StoragePath(plan.artifact_root) / "prepare-attempts" / attempt)
    preparation = RegionalPreparation(plan, scratch, output_root)
    results = []
    with ThreadPoolExecutor(max_workers=16) as workers:
        pending = {workers.submit(preparation.source, source): source.source_id for source in plan.sources}
        for future in as_completed(pending):
            source_id = pending[future]
            try:
                result = future.result()
            except Exception as error:
                result = {"source_id": source_id, "state": "UNAVAILABLE", "detail": f"{type(error).__name__}: {error}"}
            results.append(result)
            seal(f"{output_root}/progress/{canonical_sha256(source_id)}.json", result)
            print(
                json.dumps({key: result.get(key) for key in ("source_id", "state", "tasks", "elapsed_seconds")}),
                flush=True,
            )
    report = {
        "kind": "atlas-definition-prepare-v1",
        "plan": plan_ref.model_dump(mode="json"),
        "revision": plan.current_revision,
        "tree_sha": plan.current_tree_sha,
        "results": sorted(results, key=lambda row: row["source_id"]),
        "unavailable": plan.unavailable,
        "pending": list(plan.pending),
        "out_of_scope": list(plan.out_of_scope),
        "states": dict(Counter(row["state"] for row in results)),
        "deferred": {key: value.model_dump(mode="json") for key, value in plan.deferred.items()},
        "known_demotions": {
            key: [claim.model_dump(mode="json") for claim in claims] for key, claims in plan.known_demotions.items()
        },
    }
    reference = seal(f"{output_root}/prepare.json", report)
    print("PREPARE_RECEIPT " + reference.model_dump_json(), flush=True)
    return {"receipt": reference.model_dump(mode="json"), **report}
