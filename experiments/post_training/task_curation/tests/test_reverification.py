# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Definition checks conserve exact task identity and fail closed on evidence gaps."""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from daytona_api_client_async import SandboxDesiredState, SandboxState
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256, task_spec_json, task_spec_sha256
from taskcompendium.models import AnswerType, DockerBuildContext, ExecutionRequirements, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.native_harbor import native_task
from experiments.post_training.task_curation.oracle_filter import native_requirements
from experiments.post_training.task_curation.release_stages import reverification_controls as control_worker
from experiments.post_training.task_curation.release_stages import reverification_evidence
from experiments.post_training.task_curation.release_stages.definition_process import (
    freeze_value,
    thaw_value,
)
from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification import (
    ComparisonState,
    DefinitionProbe,
    FrozenDefinition,
    ProbeState,
    SampleCandidate,
    TaskProbe,
    admitted_control_concurrency,
    compare_definitions,
    qualify_current_definition,
    stratified_sample,
)
from experiments.post_training.task_curation.release_stages.reverification_controls import (
    ControlAdmission,
    DefinitionProcessError,
    PhysicalPass,
    unreplayable_baseline,
)
from experiments.post_training.task_curation.release_stages.reverification_evidence import (
    baseline_from_filter,
    selected_filter_evidence,
    stage_verified,
)
from experiments.post_training.task_curation.release_stages.reverification_jobs import validate_control_retry
from experiments.post_training.task_curation.release_stages.reverification_packet import prepare_packet
from experiments.post_training.task_curation.release_stages.reverification_plan import (
    ReverificationPlan,
    SourceReverification,
)
from experiments.post_training.task_curation.release_stages.reverification_prepare import population_sample
from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_task
from lib.taskcompendium.tests.oracle_filter_fixtures import oracle_receipt
from lib.taskcompendium.tests.test_root_delivery_contract import delivered_contract


def task_document(task_id):
    return json.loads(prebuilt_task(task_id)["lowered_task_spec"])["task"]


def native_control_task(instruction=b"Repair the original repository."):
    files = {
        "instruction.md": instruction,
        "task.toml": (
            b'[environment]\ndocker_image="ubuntu@sha256:' + b"a" * 64 + b'"\n[verifier]\nenvironment_mode="shared"\n'
        ),
        "tests/test.sh": b"echo 0 > /logs/verifier/reward.txt\n",
        "solution/solve.sh": b"printf original\n",
    }
    data = {
        "files": {name: base64.b64encode(value).decode() for name, value in files.items()},
        "file_metadata": {name: {"mode": "0755" if name.endswith(".sh") else "0644", "mtime_ns": 0} for name in files},
        "archive_links": {},
        "directory_metadata": {},
        "archive_sha256": "f" * 64,
    }
    task = native_task(
        RawRow("native-oracle", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data),
        ConversionContext({}, None),
    )
    return task, files


def packet_request(task, *, setup="native_no_setup", cpus=1):
    shape = ExecutionRequirements(
        cpus=cpus, memory_mb=2048, storage_mb=2048, agent_timeout_sec=300, verifier_timeout_sec=60
    )
    return {
        "code_root": str(Path(__file__).resolve().parents[4]),
        "task_spec": task_spec_json(task),
        "task_sha256": task_spec_sha256(task),
        "runtime": "{}",
        "controls": freeze_value(None),
        "revision": "a" * 40,
        "provider_limits": {"cpus": 4, "memory_mb": 8192, "storage_mb": 10240},
        "qualification": {
            "calibration": {
                "attempts": [{"execution_requirements": shape.model_dump(), "verifier_execution_requirements": None}]
            },
            "negative_control": {"setup_kind": setup},
        },
    }


def control_plan():
    reference = ArtifactRef(uri="s3://regional/metadata.json", sha256="1" * 64)
    return ReverificationPlan(
        triggers=reference,
        bindings=reference,
        current_revision="a" * 40,
        current_tree_sha="b" * 40,
        artifact_root="s3://regional/attempt",
        cluster="cw-us-east-02a",
        prepare_job="prepare",
        controls_job="controls",
        controls_concurrency=1,
        sources=(),
        unavailable={},
        pending=(),
        out_of_scope=(),
    )


def test_native_control_packet_preserves_source_solution_and_only_fills_sealed_missing_limits(tmp_path):
    task, files = native_control_task()
    original = task_spec_json(task)
    packet = prepare_packet(packet_request(task), tmp_path / "packet")
    source, consumed = Path(packet["source_packet"]), Path(packet["packet"])
    assert {str(path.relative_to(source)): path.read_bytes() for path in source.rglob("*") if path.is_file()} == files
    for name, content in files.items():
        if name != "task.toml":
            assert (consumed / name).read_bytes() == content
    assert (consumed / "solution/solve.sh").stat().st_mode & 0o777 == 0o755
    assert native_requirements(consumed).model_dump() == packet["execution_requirements"]
    assert task_spec_json(task) == original


def test_sealed_implicit_native_script_uses_the_unchanged_public_setup(tmp_path):
    task, _ = native_control_task(b"Prepare the repository.\n```bash\nprintf setup\n```\n")
    request = packet_request(task, setup=None)
    del request["qualification"]["negative_control"]["setup_kind"]
    packet = prepare_packet(request, tmp_path / "implicit-script")
    assert packet["native_setup"] == "native_script"
    assert (
        Path(packet["packet"]) / "instruction.md"
    ).read_bytes() == b"Prepare the repository.\n```bash\nprintf setup\n```\n"
    ambiguous, _ = native_control_task(b"```bash\nfirst\n```\n```bash\nsecond\n```\n")
    with pytest.raises(ValueError, match="unambiguous original bash block"):
        prepare_packet(packet_request(ambiguous, setup=None), tmp_path / "implicit-ambiguous")


def test_control_packet_keeps_unexecutable_source_limits_and_ambiguous_setup_unavailable(tmp_path):
    task, _ = native_control_task()
    with pytest.raises(ValueError, match="per-sandbox limits"):
        prepare_packet(packet_request(task, cpus=6), tmp_path / "too-large")
    assert not (tmp_path / "too-large").exists()
    task, _ = native_control_task(b"```bash\nfirst\n```\n```bash\nsecond\n```\n")
    with pytest.raises(ValueError, match="unambiguous original bash block"):
        prepare_packet(packet_request(task, setup="native_script"), tmp_path / "ambiguous")


def test_original_docker_context_is_preserved_for_declarative_controls(tmp_path):
    task = TaskSpec.model_validate(task_document("declared-build"))
    context = DockerBuildContext(files=(inline_resource("Dockerfile", b"FROM python:3.12-slim\n"),))
    task = task.model_copy(
        update={
            "answer_type": AnswerType.WORKSPACE_STATE,
            "grader": task.grader.model_copy(
                update={
                    "answer_path": None,
                    "environment": task.grader.environment.model_copy(
                        update={"docker_build": context, "docker_image": None}
                    ),
                }
            ),
            "integrity_contract": delivered_contract(),
            "resources": task.resources.model_copy(
                update={"oracle": (inline_resource("solution/solve.sh", b"true\n"),)}
            ),
        }
    )
    original = task_spec_json(task)
    packet = prepare_packet(packet_request(task), tmp_path / "declarative")
    assert packet["docker_build_execution"] == "declarative"
    assert (Path(packet["packet"]) / "task-spec.json").read_text().strip() == original
    assert (
        TaskSpec.model_validate_json(
            (Path(packet["packet"]) / "task-spec.json").read_text()
        ).grader.environment.docker_build
        == context
    )


def test_failed_packet_process_keeps_its_diagnostic_after_scratch_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("DAYTONA_RL_API_KEY", "fixture-key")
    worker = PhysicalPass(
        control_plan(),
        tmp_path / "scratch",
        StoragePath(str(tmp_path / "evidence")),
        {"daytona": {"api_url": "https://app.daytona.io/api", "target": "us"}},
    )
    task, _ = native_control_task()
    folder = tmp_path / "sample"
    folder.mkdir()
    with pytest.raises(DefinitionProcessError) as error:
        worker.process(
            Path(__file__).resolve().parents[4],
            "reverification_packet.py",
            packet_request(task, cpus=6),
            folder,
            "packet",
        )
    diagnostic = read_ref(error.value.diagnostic)
    assert diagnostic["returncode"] != 0 and "ValueError" in diagnostic["output"]
    shutil.rmtree(folder)
    assert read_ref(error.value.diagnostic) == diagnostic


@pytest.mark.parametrize("physical_state", ["unavailable", "executed"])
def test_unbound_create_preserves_physical_evidence_without_scoring_or_releasing(tmp_path, monkeypatch, physical_state):
    class Provider:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, identifier):
            raise AssertionError("An unbound request has no exact ID to inspect")

    monkeypatch.setattr(control_worker.DaytonaConnection, "client_factory", lambda self: Provider)
    connection = control_worker.DaytonaConnection(api_key="fixture", api_url="https://fixture", target="us")
    folder = tmp_path / "scratch"
    packet = folder / "packet"
    packet.mkdir(parents=True)
    (packet / "task.toml").write_text("[environment]\n")
    lifecycle = folder / "lifecycle.jsonl"
    events = [
        {
            "kind": "daytona_sandbox_lifecycle",
            "schema_version": 1,
            "event": event,
            "requested_name": "shellbox-owned",
            "sandbox_id": None,
        }
        for event in ("create_requested", "absent")
    ]
    lifecycle.write_text("".join(json.dumps(event) + "\n" for event in events))
    physical = {"state": physical_state, "detail": "Provider creation refused the declared image"}
    (folder / "physical-result.json").write_text(json.dumps(physical))
    (folder / "physical.log").write_text("original create failure\n")
    output = StoragePath(str(tmp_path / "evidence"))
    probe, resolved = control_worker.owned_control_probe(
        connection, output, folder, {"packet": str(packet)}, physical, lifecycle, "task"
    )
    assert probe.state is ProbeState.UNAVAILABLE and probe.outcome is None and not resolved
    archive = tmp_path / "evidence/archives" / f"{canonical_sha256(str(folder))}.tar.gz"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest in probe.detail
    ownership = json.loads(next((tmp_path / "evidence/ownership").glob("*.json")).read_text())
    assert ownership["evidence"]["unbound_requests"] == ["shellbox-owned"]
    assert ownership["evidence"]["sandbox_ids"] == []
    shutil.rmtree(folder)
    with tarfile.open(archive, "r:gz") as evidence:
        assert json.load(evidence.extractfile("physical-result.json")) == physical
        assert evidence.extractfile("physical.log").read() == b"original create failure\n"
        assert [json.loads(line) for line in evidence.extractfile("ownership.jsonl")] == events
        assert evidence.extractfile("consumed-packet/task.toml").read() == b"[environment]\n"


@pytest.mark.parametrize("maximum", [1, 64])
def test_unresolved_owned_control_blocks_a_waiting_budget_admission(tmp_path, maximum):
    class Inventory:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def list(self, **kwargs):
            async def rows():
                yield SimpleNamespace(
                    id="existing",
                    organization_id="rl",
                    state=SandboxState.STARTED,
                    desired_state=SandboxDesiredState.STARTED,
                    cpu=1,
                    memory=2,
                    disk=4,
                )

            return rows()

    connection = SimpleNamespace(client_factory=lambda: Inventory)
    admission = ControlAdmission(connection, StoragePath(str(tmp_path / "capacity")), maximum=maximum)
    admission.acquire()
    entered = threading.Event()

    def acquire_next():
        entered.set()
        admission.acquire()

    with ThreadPoolExecutor(max_workers=1) as workers:
        waiting = workers.submit(acquire_next)
        try:
            assert entered.wait(timeout=5)
            # The initial ownership check holds the next request even when the
            # org budget permits 64. Exercise the wait through the public call.
            with pytest.raises(TimeoutError):
                waiting.result(timeout=0.1)
            admission.release(False)
            with pytest.raises(RuntimeError, match="remains unresolved"):
                waiting.result(timeout=5)
        finally:
            admission.release(True)
    with pytest.raises(RuntimeError, match="remains unresolved"):
        admission.acquire()


def test_regional_panel_conserves_the_full_frozen_population_and_rereads_selected_payloads(tmp_path):
    documents = [task_document(f"task-{index}") for index in range(40)]
    encoded = [json.dumps(document) for document in documents]
    pq.write_table(
        pa.table({"task_spec": encoded, "runtime": ['{"task_machine": {}}'] * 40}),
        tmp_path / "tasks.parquet",
        row_group_size=7,
    )
    source = SimpleNamespace(
        source_id="Marin:fixture",
        population={"specs_output_dir": str(tmp_path)},
        current_input={"measured_tasks": 40, "task_specs_sha256": hashlib.sha256("".join(encoded).encode()).hexdigest()},
        static_audit=None,
    )
    panel, records = population_sample(source)
    assert panel.population == 40 and len(records) == 32
    for candidate in panel.selected:
        assert json.loads(records[candidate.task_id]["runtime"]) == {"task_machine": {}}
        assert candidate.task_sha256 == canonical_sha256(json.loads(records[candidate.task_id]["task_spec"]))
    encoded[-1] = json.dumps(task_document("replaced-task"))
    pq.write_table(pa.table({"task_spec": encoded}), tmp_path / "tasks.parquet")
    with pytest.raises(ValueError, match="TaskSpec stream differs"):
        population_sample(source)


def test_separate_definition_process_records_real_static_outcomes_and_unavailable_imports(tmp_path):
    repo = Path(__file__).resolve().parents[4]
    valid = task_document("retained")
    invalid = task_document("ungraded")
    invalid["grader"] = {"kind": "none", "reason": "Missing original grader"}
    request = tmp_path / "request.json"
    result = tmp_path / "result.json"
    request.write_text(
        json.dumps(
            {
                "code_root": str(repo),
                "mode": "static",
                "adapter": "task-spec-import",
                "baseline": False,
                "records": [{"task_spec": json.dumps(task)} for task in (valid, invalid)],
            }
        )
    )
    script = repo / "experiments/post_training/task_curation/release_stages/definition_process.py"
    environment = {**os.environ, "PYTHONPATH": str(repo)}
    subprocess.run(
        [sys.executable, str(script), "--request", str(request), "--output", str(result)],
        cwd=repo,
        env=environment,
        check=True,
    )
    tasks = json.loads(result.read_text())["tasks"]
    assert tasks[0]["outcome"] == {"retained": True} and tasks[0]["state"] == "passed", tasks[0]
    assert tasks[1]["outcome"] is None and tasks[1]["state"] == "unavailable"
    request.write_text(request.read_text().replace(str(repo), str(tmp_path)))
    subprocess.run(
        [sys.executable, str(script), "--request", str(request), "--output", str(result)],
        cwd=repo,
        env=environment,
        check=True,
    )
    assert all(task["state"] == "unavailable" for task in json.loads(result.read_text())["tasks"])


def test_verified_filter_stream_keeps_dot_ids_and_rejects_incomplete_population(tmp_path):
    document = {
        "input_rows": 3,
        "conversion_rejections": 1,
        "tasks": {
            "task.with.dots": {"outcome": "static_retained", "reward": 0.1, "config_seed": 2**127},
            "other": {"config_seed": 2**128},
        },
        "header_after_tasks": {"version": "sealed"},
    }
    source = tmp_path / "filter.json"
    source.write_text(json.dumps(document))
    reference = ArtifactRef(uri=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    staged = stage_verified(reference, tmp_path / "cache/filter.json")
    selected = selected_filter_evidence(staged, {"task.with.dots"})
    assert selected["tasks"] == {"task.with.dots": {"outcome": "static_retained", "reward": 0.1, "config_seed": 2**127}}
    assert selected["header_after_tasks"] == {"version": "sealed"}
    document["input_rows"] = 4
    staged.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="conserve"):
        selected_filter_evidence(staged, {"task.with.dots"})
    with pytest.raises(ValueError, match="digest"):
        stage_verified(reference, staged)


def test_private_hub_receipt_uses_pinned_authenticated_download_and_still_checks_digest(tmp_path, monkeypatch):
    receipt = tmp_path / "private.json"
    receipt.write_text('{"sealed":true}')
    revision = "a" * 40
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(receipt)

    monkeypatch.setattr(reverification_evidence, "hf_hub_download", download)
    reference = ArtifactRef(
        uri=f"https://huggingface.co/datasets/fixture/private/resolve/{revision}/receipts/oracle-filter.json",
        sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
    )
    output = stage_verified(reference, tmp_path / "verified/filter.json")
    assert output.read_bytes() == receipt.read_bytes()
    assert calls == [
        {
            "repo_id": "fixture/private",
            "filename": "receipts/oracle-filter.json",
            "revision": revision,
            "repo_type": "dataset",
        }
    ]
    receipt.write_text('{"sealed":false}')
    with pytest.raises(ValueError, match="digest"):
        stage_verified(reference, tmp_path / "tampered/filter.json")
    assert not (tmp_path / "tampered/filter.json").exists()
    with pytest.raises(ValueError, match="immutable"):
        stage_verified(
            reference.model_copy(update={"uri": reference.uri.replace(revision, "main")}),
            tmp_path / "mutable/filter.json",
        )


def candidates():
    return [
        SampleCandidate(
            task_id=f"task-{index}",
            task_sha256=f"{index:064x}",
            shard_uri="s3://regional/tasks.parquet",
            row_index=index,
            grader="script" if index % 2 else "answer",
            backend="daytona" if index % 2 else "cpu",
            blocker_contract=str(index % 3),
        )
        for index in range(100)
    ]


def test_stratified_panel_is_order_independent_and_covers_contract_groups_before_repeats():
    rows = candidates()
    panel = stratified_sample("Marin:source", rows)
    assert panel == stratified_sample("Marin:source", reversed(rows))
    assert panel.population == 100 and len(panel.selected) == 32
    assert {row.stratum for row in panel.selected} == {row.stratum for row in rows}
    tiny = stratified_sample("Marin:tiny", rows[:3])
    assert len(tiny.selected) == tiny.population == 3
    with pytest.raises(ValueError, match="Repeated task ID"):
        stratified_sample("Marin:source", [rows[0], rows[0]])


def probes():
    panel = stratified_sample("Marin:source", candidates()[:3])
    ref = ArtifactRef(uri="s3://regional/sample.json", sha256="1" * 64)
    definition = FrozenDefinition(
        revision="a" * 40,
        tree_sha="b" * 40,
        definition_sha256="c" * 64,
        code=ArtifactRef(uri="s3://regional/code.tar", sha256="d" * 64),
    )
    old = DefinitionProbe(
        source_id=panel.source_id,
        definition=definition,
        sample=ref,
        tasks=tuple(TaskProbe(task_id=row.task_id, state="passed", outcome={"reward": 1}) for row in panel.selected),
        elapsed_seconds=1,
    )
    current = old.model_copy(update={"definition": definition.model_copy(update={"revision": "e" * 40})})
    return panel, ref, old, current


def test_only_completed_matching_outcomes_reseal_a_changed_definition():
    panel, ref, old, current = probes()
    assert compare_definitions(panel, ref, old, current).state is ComparisonState.MATCHED
    changed = current.tasks[0].model_copy(update={"outcome": {"reward": 0}})
    current = current.model_copy(update={"tasks": (changed, *current.tasks[1:])})
    result = compare_definitions(panel, ref, old, current)
    assert result.state is ComparisonState.RECIPE_DRIFT and result.changed_tasks == (changed.task_id,)


def test_missing_baseline_or_provider_failure_blocks_instead_of_demoting_or_passing():
    panel, ref, old, current = probes()
    missing = current.tasks[0].model_copy(update={"state": ProbeState.UNAVAILABLE, "outcome": None})
    current = current.model_copy(update={"tasks": (missing, *current.tasks[1:])})
    assert compare_definitions(panel, ref, old, current).state is ComparisonState.UNAVAILABLE
    with pytest.raises(ValueError, match="complete identical frozen sample"):
        compare_definitions(panel, ref, old, current.model_copy(update={"tasks": current.tasks[1:]}))


def test_sealed_oracle_baseline_preserves_reward_changes_between_two_passing_controls(tmp_path):
    document = task_document("oracle.sample")
    document["answer_type"] = "workspace_state"
    document["grader"]["answer_path"] = None
    task = TaskSpec.model_validate(document)
    task = task.model_copy(
        update={
            "resources": task.resources.model_copy(update={"oracle": (inline_resource("solution/solve.sh", b"true\n"),)})
        }
    )
    receipt = oracle_receipt([task]).model_dump(mode="json")
    entry = receipt["tasks"][task.id]
    for trial in (*entry["trials"], *entry["calibration"]["attempts"]):
        trial["result"]["verifier_result"]["rewards"]["quality"] = 0.25
        trial["result_sha256"] = canonical_sha256(trial["result"])
    path = tmp_path / "filter.json"
    path.write_text(json.dumps(receipt))
    reference = ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    panel = stratified_sample(
        "Marin:source",
        [
            SampleCandidate(
                task_id=task.id,
                task_sha256=canonical_sha256(task.model_dump(mode="json")),
                shard_uri="s3://regional/tasks.parquet",
                row_index=0,
                grader="script",
                backend="daytona",
                blocker_contract="shared",
            )
        ],
    )
    _, sample_ref, probe, _ = probes()
    declaration = {
        "oracle_filtration": {
            "oracle_filter": reference.model_dump(),
            "original_cohort": {"sha256": receipt["input_cohort_sha256"]},
            "original_count": 1,
            "oracle_filter_version": receipt["version"],
        }
    }
    old = baseline_from_filter(panel, sample_ref, probe.definition, reference, path, declaration, {})
    assert old.tasks[0].outcome == {"oracle": {"reward": 1, "quality": 0.25}, "noop": {"reward": 0}}
    changed = deepcopy(old.tasks[0].outcome)
    changed["oracle"]["quality"] = 0.75
    current = old.model_copy(update={"tasks": (old.tasks[0].model_copy(update={"outcome": changed}),)})
    assert compare_definitions(panel, sample_ref, old, current).state is ComparisonState.RECIPE_DRIFT


def test_provider_headroom_and_one_third_org_limit_both_bound_control_admission():
    usage = {
        "usage_source": "sandbox_inventory",
        "resources": {
            name: {"quota": quota, "available": available}
            for name, quota, available in (("cpu", 6000, 5000), ("memory_gib", 11000, 9000), ("disk_gib", 18000, 16000))
        },
    }
    assert admitted_control_concurrency(usage) == 64
    usage["resources"]["memory_gib"]["available"] = 80
    assert admitted_control_concurrency(usage) == 5
    assert admitted_control_concurrency(usage, unobserved_reserved_sandboxes=4) == 3
    usage["resources"]["memory_gib"]["available"] = 0
    assert admitted_control_concurrency(usage) == 0


def test_frozen_converter_arguments_and_enum_types_survive_separate_interpreters():
    function = partial(replace, changes={"grade": 1})
    restored = thaw_value(freeze_value(function))
    assert restored.func is replace and restored.keywords == function.keywords
    assert thaw_value(freeze_value(ComparisonState.MATCHED)) is ComparisonState.MATCHED


def test_retry_cannot_reuse_another_panel_or_bypass_blocked_admission(tmp_path):
    plan = control_plan()
    preparation = seal(str(tmp_path / "preparation.json"), {"source": "frozen-panel"})
    previous = {
        "kind": "atlas-definition-physical-controls-v1",
        "preparation": preparation.model_dump(mode="json"),
        "revision": plan.current_revision,
        "tree_sha": plan.current_tree_sha,
        "admission_blocked": None,
    }
    reference = seal(str(tmp_path / "previous.json"), previous)
    validate_control_retry(plan, preparation, "registered-retry", reference)
    with pytest.raises(ValueError, match="new registered job"):
        validate_control_retry(plan, preparation, plan.controls_job, reference)
    other = seal(str(tmp_path / "other-panel.json"), {"source": "another-panel"})
    with pytest.raises(ValueError, match="Retry evidence differs"):
        validate_control_retry(plan, other, "registered-retry", reference)
    blocked = seal(str(tmp_path / "blocked.json"), {**previous, "admission_blocked": "unresolved owned create"})
    with pytest.raises(ValueError, match="prior admission remains blocked"):
        validate_control_retry(plan, preparation, "registered-retry", blocked)


def test_full_owned_budget_queues_until_exact_control_cleanup(tmp_path, monkeypatch):
    observed_full = threading.Event()
    calls = []

    async def account(connection, limits):
        calls.append(None)
        if len(calls) == 2:
            observed_full.set()
        return {
            "usage_source": "sandbox_inventory",
            "resources": {
                name: {"quota": request * 6, "available": request * 6}
                for name, request in (("cpu", 4), ("memory_gib", 8), ("disk_gib", 10))
            },
        }

    monkeypatch.setattr(control_worker, "account_usage", account)
    monkeypatch.setattr(control_worker, "usage_report", lambda usage: usage)
    admission = ControlAdmission(None, StoragePath(str(tmp_path / "capacity")), maximum=64)
    # Establish the initial cleanup before exercising the independent shared-budget queue.
    admission.acquire()
    admission.release(True)
    calls.clear()
    admission.acquire()
    with ThreadPoolExecutor(max_workers=1) as workers:
        waiting = workers.submit(admission.acquire)
        assert observed_full.wait(timeout=5)
        with admission.condition:
            assert admission.stopped is None
            assert admission.active == 1
        admission.release(True)
        waiting.result(timeout=5)
    assert admission.active == 1
    assert len(calls) == 3
    admission.release(True)
    assert admission.active == 0 and admission.stopped is None


def test_no_shared_budget_without_owned_controls_still_blocks(tmp_path, monkeypatch):
    async def account(connection, limits):
        return {
            "usage_source": "sandbox_inventory",
            "resources": {name: {"quota": 0, "available": 0} for name in ("cpu", "memory_gib", "disk_gib")},
        }

    monkeypatch.setattr(control_worker, "account_usage", account)
    monkeypatch.setattr(control_worker, "usage_report", lambda usage: usage)
    admission = ControlAdmission(None, StoragePath(str(tmp_path / "capacity")), maximum=64)
    with pytest.raises(RuntimeError, match="no measured capacity"):
        admission.acquire()
    assert admission.active == 0 and admission.stopped is not None


def test_eval_cpu_budget_holds_the_next_control_until_owned_cleanup(tmp_path, monkeypatch):
    async def account(connection, limits):
        return {
            "usage_source": "sandbox_inventory",
            "resources": {name: {"quota": 12000, "available": 12000} for name in ("cpu", "memory_gib", "disk_gib")},
        }

    monkeypatch.setattr(control_worker, "account_usage", account)
    monkeypatch.setattr(control_worker, "usage_report", lambda usage: usage)
    admission = ControlAdmission(None, StoragePath(str(tmp_path / "capacity")), maximum=64, cpu_budget=256)
    admission.acquire()
    admission.release(True)
    for _ in range(32):
        admission.acquire()
    with ThreadPoolExecutor(max_workers=1) as workers:
        waiting = workers.submit(admission.acquire)
        try:
            with pytest.raises(TimeoutError):
                waiting.result(timeout=0.1)
            admission.release(True)
            waiting.result(timeout=5)
        finally:
            for _ in range(32):
                admission.release(True)


@pytest.mark.parametrize(
    "state,expected", [("passed", "CURRENT_QUALIFIED"), ("failed", "RECIPE_DRIFT"), ("unavailable", "UNAVAILABLE")]
)
def test_unreplayable_old_runtime_requires_conclusive_current_qualification(tmp_path, state, expected):
    panel, sample_ref, old, current = probes()
    failure = old.tasks[0].model_copy(
        update={
            "state": ProbeState.UNAVAILABLE,
            "outcome": None,
            "detail": "Frozen producer has no ownership logging API",
        }
    )
    old = old.model_copy(update={"tasks": (failure, *old.tasks[1:])})
    old_ref = seal(str(tmp_path / "old-failure.json"), old.model_dump(mode="json"))
    tasks = tuple(
        TaskProbe(
            task_id=row.task_id,
            state=state,
            outcome=(
                None
                if state == "unavailable"
                else {"oracle": {"reward": 1 if state == "passed" else 0}, "noop": {"reward": 0}}
            ),
        )
        for row in current.tasks
    )
    current = current.model_copy(update={"tasks": tasks})
    result = qualify_current_definition(panel, sample_ref, old, old_ref, current)
    assert result.state.value == expected
    assert result.state is not ComparisonState.MATCHED
    assert result.baseline_unreplayable is not None
    assert result.baseline_unreplayable.kind == "old-baseline-unreplayable"
    assert result.baseline_unreplayable.old_probe == old_ref
    assert result.baseline_unreplayable.task_errors == {failure.task_id: failure.detail}
    assert read_ref(old_ref)["tasks"][0]["state"] == "unavailable"
    if state == "passed":
        # A retained/static label is not an oracle+noop qualification.
        incomplete = current.model_copy(
            update={"tasks": tuple(row.model_copy(update={"outcome": {"retained": True}}) for row in tasks)}
        )
        assert (
            qualify_current_definition(panel, sample_ref, old, old_ref, incomplete).state is ComparisonState.UNAVAILABLE
        )


@pytest.mark.parametrize("foreign", ["sample", "population"])
def test_retry_reuses_only_the_exact_old_runtime_failure(tmp_path, foreign):
    panel, sample_ref, old, current = probes()
    old = old.model_copy(
        update={
            "tasks": tuple(
                row.model_copy(
                    update={
                        "state": ProbeState.UNAVAILABLE,
                        "outcome": None,
                        "detail": "Historical runtime import failed",
                    }
                )
                for row in old.tasks
            )
        }
    )
    old_ref = seal(str(tmp_path / "old.json"), old.model_dump(mode="json"))
    source = SourceReverification(
        source_id=panel.source_id,
        mode="controls",
        declaration={},
        population={},
        current_input={"measured_tasks": panel.population},
        recipe={},
        old_definition=old.definition,
        current_definition=current.definition,
    )
    plan = control_plan().model_copy(
        update={
            "current_revision": current.definition.revision,
            "current_tree_sha": current.definition.tree_sha,
            "sources": (source,),
        }
    )
    comparison = seal(
        str(tmp_path / "comparison.json"),
        {"current_input": source.current_input, "old": old_ref.model_dump(mode="json")},
    )
    previous = seal(
        str(tmp_path / "previous.json"),
        {
            "revision": plan.current_revision,
            "tree_sha": plan.current_tree_sha,
            "results": [{"source_id": source.source_id, "comparison": comparison.model_dump(mode="json")}],
        },
    )
    cached = unreplayable_baseline(plan, source, panel, sample_ref, previous)
    assert cached is not None
    assert cached.reference == old_ref and cached.probe == old
    if foreign == "sample":
        sample_ref = ArtifactRef(uri="s3://foreign/sample", sha256="f" * 64)
    else:
        source = source.model_copy(update={"current_input": {"measured_tasks": panel.population + 1}})
    with pytest.raises(ValueError, match="complete exact source and sampled panel"):
        unreplayable_baseline(plan, source, panel, sample_ref, previous)
