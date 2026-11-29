# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the registered physical-control pass with exact-ID ownership and org admission."""

import asyncio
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

from finestore.rl.curation import ContentEvidenceReference
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.backends.daytona.ownership import lifecycle_ownership, resolve_ownership
from shellbox.backends.daytona.usage import account_usage, usage_report
from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS, PER_SANDBOX_MAXIMUM, Account
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.oracle_filter import OracleTaskReceipt
from taskcompendium.runtime.resources import has_oracle_solution

from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    DaytonaControlEndpoint,
    DefinitionProbe,
    DeterministicSample,
    ProbeState,
    TaskProbe,
    admitted_control_concurrency,
    compare_definitions,
    qualify_current_definition,
)
from experiments.post_training.task_curation.release_stages.reverification_collect import collect_controls
from experiments.post_training.task_curation.release_stages.reverification_evidence import (
    baseline_from_filter,
    selected_filter_evidence,
    stage_verified,
)
from experiments.post_training.task_curation.release_stages.reverification_index import checked_retry_probes
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)
from experiments.post_training.task_curation.release_stages.reverification_prepare import (
    RegionalPreparation,
    definition_environment,
    population_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_replacement import (
    SampleReplacement,
    TaskPanelReplacement,
    TaskReplacementRequest,
    validate_failed_build,
    validate_panel_replacement,
)
from experiments.post_training.task_curation.release_stages.reverification_scope import (
    control_source_selection,
    validate_scope_exclusions,
)


class DefinitionProcessError(RuntimeError):
    """A failed frozen process whose complete output survives private scratch cleanup."""

    def __init__(self, operation: str, returncode: int, diagnostic: ArtifactRef):
        self.diagnostic = diagnostic
        super().__init__(
            f"{operation} exited {returncode}; private diagnostic {diagnostic.uri} sha256={diagnostic.sha256}"
        )


class ControlAdmission:
    """Keep two worst-case role machines reserved until exact absence is established."""

    def __init__(
        self,
        connection: DaytonaConnection,
        output: StoragePath,
        maximum: int,
        *,
        account: Account = Account.RL,
        cpu_budget: int | None = None,
    ):
        self.connection = connection
        self.output = output
        self.maximum = maximum
        self.account, self.cpu_budget = account, cpu_budget
        self.condition = threading.Condition()
        self.active = 0
        self.initial_ownership_verified = False
        self.stopped = None
        self.inventory_number = 0

    def acquire(self):
        with self.condition:
            while True:
                while self.active >= (self.maximum if self.initial_ownership_verified else 1) and self.stopped is None:
                    self.condition.wait()
                if self.stopped is not None:
                    raise RuntimeError(self.stopped)
                report = {
                    **usage_report(asyncio.run(account_usage(self.connection, ACCOUNT_LIMITS[self.account]))),
                    "account": self.account.value,
                    "control_cpu_budget": self.cpu_budget,
                }
                seal(str(self.output / f"inventory-{self.inventory_number:05d}.json"), report)
                self.inventory_number += 1
                if (
                    admitted_control_concurrency(
                        report, unobserved_reserved_sandboxes=2 * self.active, cpu_budget=self.cpu_budget
                    )
                    > 0
                ):
                    self.active += 1
                    return
                if self.active:
                    # Our owned controls release reservations only after exact cleanup.
                    # Queue behind them rather than fail a source on our own budget use.
                    self.condition.wait()
                    continue
                self.stopped = "The selected organization has no measured capacity within the approved budget"
                self.condition.notify_all()
                raise RuntimeError(self.stopped)

    def release(self, resolved: bool):
        with self.condition:
            if not resolved:
                self.stopped = "An owned sandbox or create request remains unresolved; further admission is blocked"
            else:
                self.active -= 1
                self.initial_ownership_verified = True
            self.condition.notify_all()


@dataclass(frozen=True)
class UnreplayableBaseline:
    reference: ArtifactRef
    probe: DefinitionProbe


def unreplayable_baseline(
    plan: ReverificationPlan,
    source: SourceReverification,
    sample: DeterministicSample,
    sample_ref: ArtifactRef,
    prior_ref: ArtifactRef | None,
) -> UnreplayableBaseline | None:
    """Reuse an actual old-runtime failure only for this exact retry panel and definition."""
    if prior_ref is None:
        return None
    prior = read_ref(prior_ref)
    if (prior["revision"], prior["tree_sha"]) != (plan.current_revision, plan.current_tree_sha):
        raise ValueError("Old-runtime failure belongs to another frozen execution tree")
    rows = [row for row in prior["results"] if row["source_id"] == source.source_id]
    if len(rows) > 1:
        raise ValueError("Prior controls repeat an old-runtime source")
    if not rows or "comparison" not in rows[0]:
        return None
    document = read_ref(ArtifactRef.model_validate(rows[0]["comparison"]))
    reference = ArtifactRef.model_validate(document["old"])
    old = DefinitionProbe.model_validate(read_ref(reference))
    if (
        document["current_input"] != source.current_input
        or old.source_id != source.source_id
        or old.definition != source.old_definition
        or old.sample != sample_ref
        or {row.task_id for row in old.tasks} != {row.task_id for row in sample.selected}
    ):
        raise ValueError("Old-runtime failure does not bind the complete exact source and sampled panel")
    if old.execution != "executed" or not any(row.state is ProbeState.UNAVAILABLE for row in old.tasks):
        return None
    return UnreplayableBaseline(reference, old)


def owned_control_probe(
    connection: DaytonaConnection,
    output: StoragePath,
    folder: Path,
    packet: dict,
    physical: dict,
    lifecycle: Path,
    task_id: str,
) -> tuple[TaskProbe, bool]:
    """Keep the actual control failure before checking whether ownership is resolved."""
    archive = folder / "physical.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
        physical_root = folder / "physical"
        if physical_root.exists():
            for child in sorted(physical_root.iterdir()):
                bundle.add(child, arcname=child.name)
        bundle.add(Path(packet["packet"]), arcname="consumed-packet")
        bundle.add(lifecycle, arcname="ownership.jsonl")
        for name in ("physical-result.json", "physical.log"):
            diagnostic = folder / name
            if diagnostic.exists():
                bundle.add(diagnostic, arcname=name)
    target = output / "archives" / f"{canonical_sha256(str(folder))}.tar.gz"
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with archive.open("rb") as incoming, target.open("wb", auto_mkdir=True) as outgoing:
        while block := incoming.read(1024 * 1024):
            outgoing.write(block)
    reference = ContentEvidenceReference(uri=str(target), sha256=digest)
    evidence = lifecycle_ownership([lifecycle])

    async def reconcile():
        async with connection.client_factory()() as client:
            return await resolve_ownership(client, evidence, delete_owned=False)

    resolution = asyncio.run(reconcile())
    seal(str(output / "ownership" / f"{canonical_sha256(str(folder))}.json"), resolution.model_dump(mode="json"))
    if not resolution.resolved:
        return (
            TaskProbe(
                task_id=task_id,
                state="unavailable",
                outcome=None,
                detail=(
                    "Physical control ownership remains unresolved; "
                    f"attempt evidence {reference.uri} sha256={reference.sha256}"
                ),
            ),
            False,
        )
    return collect_controls(packet, physical, reference), True


class PhysicalPass:
    """Own the registered worker's regional environments, control artifacts and admissions."""

    def __init__(self, plan: ReverificationPlan, scratch: Path, output: StoragePath, driver: dict):
        self.plan, self.scratch, self.output = plan, scratch, output
        self.driver = driver
        self.preparation = RegionalPreparation(plan, scratch, str(output))
        self.endpoint = DaytonaControlEndpoint.model_validate(driver.get("daytona"))
        self.connection = DaytonaConnection(
            api_key=require_secret(self.endpoint.account.credential_name),
            api_url=self.endpoint.api_url,
            target=self.endpoint.target,
        )
        self.connection.client_factory()  # Validate before any source panel or provider admission.
        self.admission = ControlAdmission(
            self.connection,
            output / "capacity",
            plan.controls_concurrency,
            account=Account(self.endpoint.account.value),
            cpu_budget=self.endpoint.cpu_budget,
        )

    def process(self, root: Path, script: str, request: dict, folder: Path, name: str):
        incoming, outgoing = folder / f"{name}-request.json", folder / f"{name}-result.json"
        incoming.write_text(json.dumps(request))
        command = [
            str(root / ".venv/bin/python"),
            str(Path(__file__).with_name(script)),
            "--request",
            str(incoming),
            "--output",
            str(outgoing),
        ]
        if script == "reverification_packet.py":
            command.extend(["--packet-root", str(folder / "packet")])
        if script == "reverification_physical.py":
            command = [
                "uv",
                "run",
                "--isolated",
                "--project",
                str(root / "vendor/harbor"),
                "--extra",
                "runtime",
                "--no-default-groups",
                "--frozen",
                "python",
                *command[1:],
            ]
        with (folder / f"{name}.log").open("w") as log:
            process = subprocess.run(
                command,
                cwd=root,
                env=definition_environment(root),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if process.returncode:
            diagnostic = seal(
                str(self.output / "diagnostics" / f"{canonical_sha256(str(folder))}-{name}.json"),
                {"operation": name, "returncode": process.returncode, "output": (folder / f"{name}.log").read_text()},
            )
            raise DefinitionProcessError(name, process.returncode, diagnostic)
        return json.loads(outgoing.read_text())

    def task(self, source: SourceReverification, prepared: dict, record: dict, qualification: dict, *, baseline: bool):
        task_id = json.loads(record["task_spec"])["id"]
        definition = source.old_definition if baseline else source.current_definition
        root = self.preparation.environment(definition)
        folder = (
            self.scratch
            / "controls"
            / canonical_sha256(source.source_id)
            / canonical_sha256(task_id)
            / ("old" if baseline else "current")
        )
        folder.mkdir(parents=True, exist_ok=False)
        request = {
            "code_root": str(root),
            "mode": "emit-task",
            "baseline": baseline,
            "record": record,
            "adapter": source.recipe["adapter"],
            "converter": source.recipe["convert"],
            "grader_environment": source.recipe["grader_environment"],
            "controls": source.recipe["controls"],
            "inputs": prepared["inputs"],
            "decode": prepared["decode"],
        }
        original = TaskSpec.model_validate_json(record["task_spec"])
        if not has_oracle_solution(original):
            result = self.process(root, "definition_process.py", {**request, "mode": "static"}, folder, "static")
            result.pop("elapsed_seconds", None)
            return TaskProbe.model_validate(result)
        qualified = OracleTaskReceipt.model_validate(qualification)
        frozen_task_sha = canonical_sha256(json.loads(record["task_spec"]))
        if not qualified.has_oracle or frozen_task_sha not in {qualified.task_sha256, qualified.source_task_sha256}:
            raise ValueError("Physical controls require this exact frozen task's own original qualification")
        emitted = self.process(root, "definition_process.py", request, folder, "emitted")
        if emitted["state"] != "passed":
            emitted.pop("elapsed_seconds", None)
            return TaskProbe.model_validate(emitted)
        maximum = PER_SANDBOX_MAXIMUM
        packet = self.process(
            root,
            "reverification_packet.py",
            {
                **emitted["outcome"],
                "code_root": str(root),
                "runtime": record["runtime"],
                "qualification": qualification,
                "controls": source.recipe["controls"],
                "revision": definition.revision,
                "provider_limits": {
                    "cpus": maximum.cpu,
                    "memory_mb": maximum.memory_gib * 1024,
                    "storage_mb": maximum.disk_gib * 1024,
                },
            },
            folder,
            "packet",
        )
        self.admission.acquire()
        resolved = False
        lifecycle_root = Path(os.environ.get("IRIS_OUTPUT_DIR", str(self.scratch))) / "control-ownership"
        lifecycle = lifecycle_root / f"{canonical_sha256(str(folder))}.jsonl"
        try:
            physical = self.process(
                root,
                "reverification_physical.py",
                {
                    **packet,
                    "code_root": str(root),
                    "daytona": self.endpoint.model_dump(mode="json"),
                    "lifecycle_log": str(lifecycle),
                    "control_root": str(folder / "physical"),
                },
                folder,
                "physical",
            )
            result, resolved = owned_control_probe(
                self.connection, self.output, folder, packet, physical, lifecycle, task_id
            )
            return result
        finally:
            try:
                if not resolved and lifecycle.exists():
                    evidence = lifecycle_ownership([lifecycle])

                    async def inspect_failure():
                        async with self.connection.client_factory()() as client:
                            return await resolve_ownership(client, evidence, delete_owned=False)

                    resolution = asyncio.run(inspect_failure())
                    resolved = resolution.resolved
                    seal(
                        str(self.output / "ownership" / f"{canonical_sha256(str(folder))}-failure.json"),
                        resolution.model_dump(mode="json"),
                    )
            finally:
                self.admission.release(resolved)

    def source(self, reference: ArtifactRef, replacement_ref: ArtifactRef | None = None):
        prepared = read_ref(reference)
        source = SourceReverification.model_validate(prepared["source"])
        sample_ref = ArtifactRef.model_validate(prepared["sample"])
        sample = DeterministicSample.model_validate(read_ref(sample_ref))
        old = (
            DefinitionProbe.model_validate(read_ref(ArtifactRef.model_validate(prepared["baseline"])))
            if prepared["baseline"]
            else None
        )
        old_ref = None
        previous = ArtifactRef.model_validate(self.driver["retry_of"]) if self.driver.get("retry_of") else None
        ownership = self.driver.get("ownership_reconciliation")
        retry = (
            checked_retry_probes(
                self.plan,
                source,
                sample_ref,
                previous,
                ownership_ref=ArtifactRef.model_validate(ownership) if ownership else None,
                replacement_ref=replacement_ref,
            )
            if previous
            else None
        )
        if old is None and retry is not None:
            old, old_ref = retry.old, retry.old_ref
        if old is None:
            cached = unreplayable_baseline(self.plan, source, sample, sample_ref, previous)
            if cached is not None:
                old, old_ref = cached.probe, cached.reference
        qualification = {}
        if source.oracle_filter is not None:
            path = stage_verified(source.oracle_filter, self.scratch / "evidence" / source.oracle_filter.sha256)
            qualification = selected_filter_evidence(path, {row.task_id for row in sample.selected})["tasks"]
        records = prepared["records"]
        expected = {row.task_id for row in sample.selected}
        if set(records) != expected:
            raise ValueError("Physical controls require the complete prepared frozen panel")
        for candidate in sample.selected:
            document = json.loads(records[candidate.task_id]["task_spec"])
            if document["id"] != candidate.task_id or canonical_sha256(document) != candidate.task_sha256:
                raise ValueError("A prepared task differs from its frozen sample identity")
        reused_tasks = (
            {task.task_id: task for task in retry.current.tasks if task.state is not ProbeState.UNAVAILABLE}
            if retry is not None
            else {}
        )
        old_tasks, current_tasks = [], list(reused_tasks.values())
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=min(16, self.plan.controls_concurrency)) as workers:
            assignments = {}
            for candidate in sample.selected:
                if old is None:
                    assignments[
                        workers.submit(
                            self.task,
                            source,
                            prepared,
                            records[candidate.task_id],
                            qualification.get(candidate.task_id),
                            baseline=True,
                        )
                    ] = (True, candidate.task_id)
                if candidate.task_id in reused_tasks:
                    continue
                assignments[
                    workers.submit(
                        self.task,
                        source,
                        prepared,
                        records[candidate.task_id],
                        qualification.get(candidate.task_id),
                        baseline=False,
                    )
                ] = (False, candidate.task_id)
            for future in as_completed(assignments):
                baseline, task_id = assignments[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = TaskProbe(
                        task_id=task_id, state="unavailable", outcome=None, detail=f"{type(error).__name__}: {error}"
                    )
                (old_tasks if baseline else current_tasks).append(result)
                seal(
                    str(
                        self.output
                        / "tasks"
                        / canonical_sha256(source.source_id)
                        / f"{canonical_sha256(task_id)}-{'old' if baseline else 'current'}.json"
                    ),
                    {
                        "probe": result.model_dump(mode="json"),
                        "sample": sample_ref.model_dump(mode="json"),
                        "definition": (
                            (source.old_definition if baseline else source.current_definition).model_dump(mode="json")
                        ),
                        "driver": self.driver,
                    },
                )
        if old is None:
            old = DefinitionProbe(
                source_id=source.source_id,
                definition=source.old_definition,
                sample=sample_ref,
                tasks=tuple(old_tasks),
                elapsed_seconds=time.monotonic() - started,
            )
        current = DefinitionProbe(
            source_id=source.source_id,
            definition=source.current_definition,
            sample=sample_ref,
            tasks=tuple(current_tasks),
            elapsed_seconds=time.monotonic() - started,
        )
        output = self.output / "sources" / canonical_sha256(source.source_id)
        if old_ref is None:
            old_ref = seal(str(output / "old.json"), old.model_dump(mode="json"))
        current_ref = seal(str(output / "current.json"), current.model_dump(mode="json"))
        comparison = (
            qualify_current_definition(sample, sample_ref, old, old_ref, current)
            if any(row.state is ProbeState.UNAVAILABLE for row in old.tasks)
            else compare_definitions(sample, sample_ref, old, current)
        )
        result = {
            "comparison": comparison.model_dump(mode="json"),
            "old": old_ref.model_dump(mode="json"),
            "current": current_ref.model_dump(mode="json"),
            "prepared": reference.model_dump(mode="json"),
            "current_input": source.current_input,
            "driver": self.driver,
        }
        if replacement_ref is not None:
            result["sample_replacement"] = replacement_ref.model_dump(mode="json")
        if reused_tasks:
            result["reused_current"] = {
                "controls": previous.model_dump(mode="json"),
                "probe": retry.current_ref.model_dump(mode="json"),
                "task_ids": sorted(reused_tasks),
            }
        return seal(str(output / "comparison.json"), result), comparison.state.value


@dataclass(frozen=True)
class PreparedReplacement:
    source_id: str
    original: ArtifactRef
    prepared: ArtifactRef
    decision: ArtifactRef


def prepare_task_replacement(
    request_ref: ArtifactRef, expected_source: SourceReverification, output: StoragePath, scratch: Path, driver: dict
) -> PreparedReplacement:
    """Scan the original population regionally and seal one same-stratum successor before controls."""
    request = TaskReplacementRequest.model_validate(read_ref(request_ref))
    if (
        driver["retry_of"] != request.prior_controls.model_dump(mode="json")
        or driver["execution_job"] != request.job_name
    ):
        raise ValueError("Task replacement belongs to another registered retry")
    validate_failed_build(request)
    prepared = read_ref(request.prepared)
    source = SourceReverification.model_validate(prepared["source"])
    if source != expected_source:
        raise ValueError("Replacement source differs from the exact frozen plan")
    original_ref = ArtifactRef.model_validate(prepared["sample"])
    original = DeterministicSample.model_validate(read_ref(original_ref))
    if source.source_id != request.source_id or source.oracle_filter is None:
        raise ValueError("Replacement requires the exact source and a full sealed historical oracle baseline")
    sample, records = population_sample(source, SampleReplacement(original, request.exclusion.task_id))
    sample_ref = seal(str(output / "replacement" / "sample.json"), sample.model_dump(mode="json"))
    path = stage_verified(source.oracle_filter, scratch / "replacement-baseline" / source.oracle_filter.sha256)
    baseline = baseline_from_filter(
        sample, sample_ref, source.old_definition, source.oracle_filter, path, source.declaration, source.current_input
    )
    baseline_ref = seal(str(output / "replacement" / "baseline.json"), baseline.model_dump(mode="json"))
    inputs = {
        **prepared,
        "sample": sample_ref.model_dump(mode="json"),
        "baseline": baseline_ref.model_dump(mode="json"),
        "records": records,
    }
    inputs_ref = seal(str(output / "replacement" / "controls-inputs.json"), inputs)
    excluded = next(row for row in original.selected if row.task_id == request.exclusion.task_id)
    replacement = next(row for row in sample.selected if row.task_id not in {item.task_id for item in original.selected})
    record = TaskPanelReplacement(
        request=request_ref,
        original_sample=original_ref,
        replacement_sample=sample_ref,
        prepared=inputs_ref,
        excluded=excluded,
        replacement=replacement,
    )
    validate_panel_replacement(record)
    decision = seal(str(output / "replacement" / "decision.json"), record.model_dump(mode="json"))
    print(
        json.dumps(
            {
                "row_exclusion": request.exclusion.model_dump(mode="json"),
                "replacement_task_id": replacement.task_id,
                "replacement_decision": decision.model_dump(mode="json"),
            }
        ),
        flush=True,
    )
    return PreparedReplacement(source.source_id, request.prepared, inputs_ref, decision)


def run_controls(plan: ReverificationPlan, preparation_ref: ArtifactRef, scratch: Path, driver: dict) -> dict:
    regional_worker(plan.cluster, plan.artifact_root, plan.artifact_root)
    preparation = read_ref(preparation_ref)
    if (preparation["revision"], preparation["tree_sha"]) != (plan.current_revision, plan.current_tree_sha):
        raise ValueError("Physical controls received preparation from another frozen executable tree")
    if ReverificationPlan.model_validate(read_ref(ArtifactRef.model_validate(preparation["plan"]))) != plan:
        raise ValueError("Physical controls received a different preparation plan")
    attempt = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex
    output = StoragePath(plan.artifact_root) / "control-attempts" / attempt
    excluded = validate_scope_exclusions(plan, driver.get("scope_exclusions", {}))
    selection = control_source_selection(plan, preparation_ref, driver, reader=read_ref)
    worker = PhysicalPass(plan, scratch, output, driver)
    replacement = None
    if driver.get("task_replacement"):
        request_ref = ArtifactRef.model_validate(driver["task_replacement"])
        request = TaskReplacementRequest.model_validate(read_ref(request_ref))
        originals = [
            row
            for row in preparation["results"]
            if row["source_id"] == request.source_id and row["state"] == "CONTROLS_READY"
        ]
        if len(originals) != 1 or originals[0]["inputs"] != request.prepared.model_dump(mode="json"):
            raise ValueError("Replacement must preserve the original frozen preparation")
        expected_source = next(source for source in plan.sources if source.source_id == request.source_id)
        replacement = prepare_task_replacement(request_ref, expected_source, output, scratch, driver)
    if replacement is not None and replacement.source_id in excluded:
        raise ValueError("A source-level scope exclusion cannot be replaced by a row-level retry")
    results = list(selection.carried_results)
    with ThreadPoolExecutor(max_workers=4) as sources:
        assigned = {
            (
                sources.submit(worker.source, replacement.prepared, replacement.decision)
                if replacement is not None and row["source_id"] == replacement.source_id
                else sources.submit(worker.source, ArtifactRef.model_validate(row["inputs"]))
            ): row["source_id"]
            for row in preparation["results"]
            if row["state"] == "CONTROLS_READY" and row["source_id"] in selection.source_ids
        }
        for future in as_completed(assigned):
            source_id = assigned[future]
            try:
                reference, state = future.result()
                result = {"source_id": source_id, "state": state, "comparison": reference.model_dump(mode="json")}
            except Exception as error:
                result = {"source_id": source_id, "state": "UNAVAILABLE", "detail": f"{type(error).__name__}: {error}"}
            results.append(result)
            print(json.dumps({key: result[key] for key in ("source_id", "state")}), flush=True)
    report = {
        "kind": "atlas-definition-physical-controls-v1",
        "preparation": preparation_ref.model_dump(mode="json"),
        "revision": plan.current_revision,
        "tree_sha": plan.current_tree_sha,
        "results": results,
        "states": dict(Counter(row["state"] for row in results)),
        "out_of_scope": {source_id: decision.model_dump(mode="json") for source_id, decision in excluded.items()},
        "admission_blocked": worker.admission.stopped,
        "driver": driver,
        "preparation_blockers": [row["source_id"] for row in preparation["results"] if row["state"] == "UNAVAILABLE"],
        "plan_unavailable": plan.unavailable,
    }
    reference = seal(str(output / "controls.json"), report)
    return {"receipt": reference.model_dump(mode="json"), **report}
