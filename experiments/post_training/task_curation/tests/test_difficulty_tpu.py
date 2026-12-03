# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise regional staging, versioned grading and submission guards before hardware rollout."""

import asyncio
import hashlib
import importlib
import json
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from finestore.rl.difficulty import LARGE_DYNAMIC_OUTPUT_PROTOCOL_ID, PROTOCOL_ID, SampleTask, Solver
from fray.iris_backend import convert_constraints
from iris.cli.job import run as iris_run_command
from iris.client.client import NamespacedEndpointRegistry
from iris.cluster.client.job_info import JobInfo, get_job_info, set_job_info
from iris.cluster.constraints import AttributeValue, Constraint, ConstraintOp, evaluate_constraint, merge_constraints
from iris.cluster.types import EndpointAccess, JobName, Namespace, TaskAttempt
from iris.rpc.proto_display import priority_band_value
from marin.inference.config import EffectiveServing, ObjectStoreLoadMode, VllmCompilationCacheMode, VllmLauncherType
from marin.inference.types import InferenceBackendState
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import ExponentialBackoff
from taskcompendium.grader import verifyit_package
from taskcompendium.harbor.runtime import read_source_runtime
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    judge_spec,
)
from verifyit.grade import GradingInfraError
from verifyit.modes.grade_judge import JudgeConnection, grade_judge_candidate
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation import difficulty_preparation
from experiments.post_training.task_curation.difficulty import campaign, engine_pool, remediate, tpu, tpu_launch
from experiments.post_training.task_curation.difficulty.importer import catalog_sources, population_revision, receipt_row
from experiments.post_training.task_curation.difficulty.ledger import append_rows, digest, read_rows
from experiments.post_training.task_curation.difficulty.planner import QualifyJudgeRoute
from experiments.post_training.task_curation.difficulty.state import (
    CatalogSource,
    CellStatus,
    CoveragePolicy,
    GapReason,
    cell_state,
)
from experiments.post_training.task_curation.difficulty.tpu_router import pool_router
from experiments.post_training.task_curation.difficulty_output_budget import LARGE_DYNAMIC_OUTPUT_PROTOCOL_ID
from experiments.post_training.task_curation.difficulty_protocol import PINS
from experiments.post_training.task_curation.tests.review_server import JudgeReply


def judged_task():
    return TaskSpec(
        id="judge-task",
        context=ConversationInput(events=(TextMessage(role="user", content="Original question"),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(
            JudgeSpec(model="unavailable-original-judge", references=("Four",), exact_gate=False)
        ).grader,
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
    )


def test_versioned_judge_prepares_original_panel_without_rewriting_its_identity(
    tmp_path, monkeypatch, difficulty_source
):
    task = judged_task()
    source = difficulty_source(task)
    frozen_sha = source.sample.tasks[0].task_sha256
    monkeypatch.setattr(difficulty_preparation, "panel_task_runtimes", lambda panel: ([task], [{}]))
    prepared = difficulty_preparation.prepare_source(source, tmp_path / "prepared", judge_version=campaign.JUDGE_VERSION)
    (result,) = prepared.tasks
    assert result.reason is None
    rewritten = TaskSpec.model_validate_json((Path(result.path) / "task-spec.json").read_text())
    assert judge_spec(rewritten.grader).model == campaign.SUBSTITUTE_JUDGE_MODEL
    assert judge_spec(rewritten.grader).references == ("Four",)
    assert source.sample.tasks[0].task_sha256 == frozen_sha
    assert (Path(result.path) / "judge-redeclaration.json").exists()
    read_source_runtime(Path(result.path)).require_task(rewritten)
    # A source contract mismatch still fails before staging, even with the new judge.
    changed = task.model_copy(update={"id": "different-task"})
    monkeypatch.setattr(difficulty_preparation, "panel_task_runtimes", lambda panel: ([changed], [{}]))
    with pytest.raises(ValueError, match="outside the frozen"):
        difficulty_preparation.prepare_source(source, tmp_path / "bad", judge_version=campaign.JUDGE_VERSION)


def test_regional_stage_creates_separate_campaign_and_valid_frozen_queue(tmp_path, monkeypatch, difficulty_source):
    task = judged_task()
    source = difficulty_source(task).model_dump(mode="json")
    panel_file = tmp_path / "panel.parquet"
    panel_file.write_bytes(b"frozen-panel-bytes")
    population = tmp_path / "population"
    population.mkdir()
    (population / ".artifact.json").write_text('{"result": {}}')
    inventory_path = tmp_path / "inventory.json"
    source["panel"].update(
        panel_path=str(panel_file),
        panel_sha256=hashlib.sha256(panel_file.read_bytes()).hexdigest(),
        input_artifact=str(population),
        evidence_url=str(inventory_path),
    )
    inventory_path.write_text(json.dumps(source["panel"]))
    queue_path = tmp_path / "sources.json"
    queue_path.write_text(json.dumps([source]))
    queue_sha = hashlib.sha256(queue_path.read_bytes()).hexdigest()
    original = catalog_sources(str(queue_path), queue_sha)[0]
    sealed = tmp_path / "seal"
    sealed.mkdir()
    catalog_payload = json.dumps([asdict(original)]).encode()
    (sealed / "catalog.json").write_bytes(catalog_payload)
    manifest = {
        "files": {"catalog.json": {"sha256": hashlib.sha256(catalog_payload).hexdigest()}},
        "sealed_at": "2026-11-24T23:00:00+00:00",
    }
    (sealed / "manifest.json").write_text(json.dumps(manifest))
    root = "gs://marin-us-central2/fixture"
    qualification = tmp_path / "qualified.json"
    qualification.write_text(json.dumps(judge_qualification_record()))

    def mapped(uri):
        return (
            StoragePath(str(tmp_path / "regional" / str(uri).removeprefix(root).lstrip("/")))
            if str(uri).startswith(root)
            else StoragePath(uri)
        )

    monkeypatch.setattr(campaign, "StoragePath", mapped)
    monkeypatch.setattr(tpu, "regional_worker", lambda: None)
    monkeypatch.setattr(campaign, "regional_worker", lambda: None)
    campaign.stage_campaign(
        root,
        str(sealed / "manifest.json"),
        hashlib.sha256((sealed / "manifest.json").read_bytes()).hexdigest(),
        str(qualification),
    )
    record = campaign.campaign_record(root + "/ledger")
    assert record["cell_key"][0] == "campaign_id"
    assert record["identity"]["judge"]["version"] == campaign.JUDGE_VERSION
    assert record["carry_forward"].startswith("none:")
    assert not read_rows(str(tmp_path / "regional/ledger"))
    new_queue, sha = record["queues"][0]
    rows = json.loads(StoragePath(new_queue).read_text())
    assert rows[0]["sample"] == source["sample"]
    assert rows[0]["panel"]["panel_path"].startswith(str(tmp_path / "regional"))
    assert hashlib.sha256(StoragePath(new_queue).read_bytes()).hexdigest() == sha
    (mapped(root + "/ledger/v1/campaign.json")).write_text(json.dumps({**record, "campaign_id": "wrong"}))
    with pytest.raises(ValueError, match="identity differs"):
        campaign.campaign_record(root + "/ledger")


def test_all_solver_configs_and_root_commands_fit_reserved_regional_allocation():
    assert sum(shape.chips * shape.replicas for shape in tpu.SHAPES.values()) == 256
    for solver, shape in tpu.SHAPES.items():
        config = tpu.tpu_config(solver, "gs://marin-us-central2/pinned-weights")
        assert config.instances == 1 and config.broker is None
        assert config.engine.launcher == VllmLauncherType.TPU
        assert config.engine.compilation_cache == VllmCompilationCacheMode.MANAGED
        assert config.model.object_store_load_mode == ObjectStoreLoadMode.STREAM
        assert config.model.tokenizer_revision == PINS[solver].revision
        assert config.iris.priority == priority_band_value("interactive")
        assert config.iris.worker_resources.regions == ["us-central2"]
        assert config.iris.worker_resources.device.variant == "v4-64"
        assert config.iris.worker_resources.replicas == 8
        assert config.iris.max_retries_failure > 0 and config.iris.max_retries_preemption > 0
        assert shape.tensor_parallel * shape.data_parallel * shape.attention_data_parallel == shape.chips
        model = tpu.tpu_model(solver, "gs://marin-us-central2/fixture")
        # Regression: attnDP16 previously expanded these into a 262k-token /
        # 2048-sequence compile, which exhausted v4 HBM at its 65k-token bucket.
        assert model.serve.max_num_batched_tokens * shape.attention_data_parallel <= 16384
        assert model.serve.max_num_seqs * shape.attention_data_parallel <= 128
        if solver == Solver.LARGE:
            # Regression: aligned prefix states required 159 GiB of cache;
            # the pilot slice had 66 GiB available for the frozen context.
            assert "--enable-prefix-caching" not in model.serve.vllm_extra_args
            assert "--no-enable-prefix-caching" in model.serve.vllm_extra_args
            assert model.serve.max_model_len == 65536
            arguments = list(config.engine.extra_args)
            blocks = int(arguments[arguments.index("--num-gpu-blocks-override") + 1])
            # The frozen 64K context must fit even after reducing runtime
            # cache pressure. Hybrid sizing uses 16-token attention pages.
            assert blocks // shape.data_parallel * 16 >= model.serve.max_model_len
            assert model.serve.max_num_seqs * shape.data_parallel <= 16
            assert model.serve.max_num_batched_tokens * shape.data_parallel <= 16384
        assert not any("eager" in argument for argument in config.engine.extra_args)
    # Snowball's 20 Q / 5 KV heads cannot be split across TP8 or TP16.
    assert tpu.SHAPES[Solver.SNOWBALL].tensor_parallel == 1
    for phase in ("stage", "pilot", "full"):
        commands = tpu_launch.commands_for_phase(phase, tpu.REGIONAL_ROOT, "fixture", "seal", "a" * 64, "qualified")
        for command in commands:
            assert command[command.index("--priority") + 1] == "interactive"
            assert command[command.index("--region") + 1] == "us-central2"
            assert command[command.index("--zone") + 1] == "us-central2-b"
            assert int(command[command.index("--max-retries") + 1]) > 0
            assert "--target-cluster=cw-us-east-08a" not in command
            # Use the real CLI parser: env flags consume KEY and VALUE separately.
            with iris_run_command.make_context("run", command[7:]) as context:
                assert context.params["env_vars"] == (("MARIN_TEMP_PREFIX", "gs://marin-us-central2"),)


def test_submission_gate_rejects_stale_validation_and_mac_staging(tmp_path):
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"passed": True, "source_digest": "stale"}))
    with pytest.raises(ValueError, match="stale"):
        tpu_launch.validate_gate(gate)
    with pytest.raises(ValueError, match="Iris worker"):
        tpu.regional_worker()


def test_versioned_grading_to_ledger_and_coverage_keeps_failed_grader_unscored(
    tmp_path, monkeypatch, difficulty_source, review_server
):
    first = judged_task()
    second = first.model_copy(update={"id": "bad-judge-task"})
    source = difficulty_source(first)
    sample = source.sample.model_copy(
        update={
            "population_count": 2,
            "tasks": [
                SampleTask(task_id=task.id, task_sha256=digest(task.model_dump(mode="json"))) for task in (first, second)
            ],
        }
    )
    source = source.model_copy(update={"sample": sample})
    monkeypatch.setattr(difficulty_preparation, "panel_task_runtimes", lambda panel: ([first, second], [{}, {}]))
    prepared = difficulty_preparation.prepare_source(source, tmp_path / "tasks", judge_version=campaign.JUDGE_VERSION)
    review_server.judge_replies.extend([JudgeReply("SCORE: 1"), JudgeReply("malformed"), JudgeReply("malformed")])
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture")
    ledger = tmp_path / "ledger"
    catalog = CatalogSource(
        source.sample.source_id,
        population_revision(sample.model_dump(mode="json")),
        tuple((task.task_id, task.task_sha256) for task in sample.tasks),
        "fixture:queue",
        "a" * 64,
    )
    for index, task in enumerate(prepared.tasks):
        spec = TaskSpec.model_validate_json((Path(task.path) / "task-spec.json").read_text())
        judge = judge_spec(spec.grader)
        if index == 0:
            reward = grade_judge_candidate(judge, "Four.", connection=connection, runtime=None)
            attempt = {"status": "scored", "reward": reward.reward}
        else:
            with pytest.raises(GradingInfraError):
                grade_judge_candidate(judge, "Four.", connection=connection, runtime=None)
            attempt = {"status": "not_measured", "reason": "grader_infrastructure_failure:fixture_malformed_judge"}
        attempt.update(task_id=task.task_id, result={"finished_at": f"2026-11-24T23:00:0{index}+00:00"})
        path = StoragePath(str(tmp_path / f"attempt-{index}.json"))
        path.write_text(json.dumps(attempt))
        row = receipt_row(
            {"uri": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            sample.model_dump(mode="json"),
            Solver.SMALL,
            "fixture:versioned-run",
            "unused",
        )
        append_rows(str(ledger), [row])
    rows = read_rows(str(ledger))
    assert [row.reward for row in rows] == [1.0, None]
    result = cell_state(rows, catalog, Solver.SMALL, CoveragePolicy())
    assert result.state == CellStatus.NEEDS_ATTEMPTS
    assert result.n_missing == 1
    assert result.gaps[0].reason == GapReason.GRADER_INFRASTRUCTURE_FAILURE


def test_slice_router_balances_live_requests_preserves_stream_and_does_not_replay_errors():
    async def run():
        calls = []
        all_started = asyncio.Event()

        class Body(httpx.AsyncByteStream):
            def __init__(self, payload):
                self.payload = payload

            async def __aiter__(self):
                for chunk in self.payload.splitlines(keepends=True):
                    yield chunk

        async def backend(request):
            calls.append((request.url.host, json.loads(request.content)))
            if len(calls) == 4:
                all_started.set()
            await all_started.wait()
            if request.url.host == "slice-a":
                return httpx.Response(503, stream=Body(b'{"error":"failed slice"}'))
            return httpx.Response(
                200,
                stream=Body(b'data: {"content":"Four"}\n\ndata: [DONE]\n\n'),
                headers={"content-type": "text/event-stream"},
            )

        app = pool_router(
            lambda: ["slice-a", "slice-b"], lambda name: "http://" + name, transport=httpx.MockTransport(backend)
        )
        payload = {"model": "frozen-solver", "stream": True, "messages": [{"role": "user", "content": "unchanged"}]}
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://pool") as client,
        ):
            responses = await asyncio.gather(*(client.post("/v1/chat/completions", json=payload) for _ in range(4)))
        assert sorted(response.status_code for response in responses) == [200, 200, 503, 503]
        assert sorted(host for host, body in calls) == ["slice-a", "slice-a", "slice-b", "slice-b"]
        assert all(body == payload for host, body in calls)
        assert all("data: [DONE]" in response.text for response in responses if response.status_code == 200)

    asyncio.run(run())


def _fixture_stream(payload: bytes) -> httpx.AsyncByteStream:
    """A real async byte stream: httpx pre-consumes responses built from json= content."""

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield payload

    return Body()


def test_slice_router_retries_the_next_live_slice_on_a_failed_connection():
    """A connection that never carried the request moves to the next qualified slice."""

    async def run():
        calls = []
        payload = b'{"data": [{"id": "frozen-solver"}]}'

        async def backend(request):
            calls.append(request.url.host)
            if request.url.host == "slice-a":
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, stream=_fixture_stream(payload))

        app = pool_router(
            lambda: ["slice-a", "slice-b"], lambda name: "http://" + name, transport=httpx.MockTransport(backend)
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://pool") as client,
        ):
            assert (await client.get("/v1/models")).status_code == 200
            assert (await client.post("/v1/chat/completions", json={"model": "frozen-solver"})).status_code == 200
            assert (await client.get("/v1/models")).status_code == 200
        # The first request pays the dead slice's refused connect, then serves from
        # the live one; the cooldown keeps later requests off the dead slice.
        assert calls == ["slice-a", "slice-b", "slice-b", "slice-b"]

    asyncio.run(run())


def test_slice_router_does_not_replay_a_post_that_failed_after_contact():
    """A failed POST whose connection was established is never re-sent to another slice."""

    async def run():
        calls = []

        async def backend(request):
            calls.append(request.url.host)
            if request.url.host == "slice-a":
                if request.method == "POST":
                    raise httpx.RemoteProtocolError("server disconnected without sending a response")
                return httpx.Response(503, stream=_fixture_stream(b'{"error": "engine unavailable"}'))
            return httpx.Response(200, stream=_fixture_stream(b'{"data": [{"id": "frozen-solver"}]}'))

        app = pool_router(
            lambda: ["slice-a", "slice-b"], lambda name: "http://" + name, transport=httpx.MockTransport(backend)
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://pool") as client,
        ):
            # The possibly accepted POST fails closed for the client's own retry
            # accounting to own; the idempotent GET then skips the cooling-down
            # slice and serves from the live one.
            assert (await client.post("/v1/chat/completions", json={"model": "frozen-solver"})).status_code == 503
            assert (await client.get("/v1/models")).status_code == 200
        assert calls == ["slice-a", "slice-b"]

    asyncio.run(run())


def test_slice_router_survives_a_slice_closing_an_idle_connection_under_a_post():
    """A healthy slice closing an idle connection must not fail-close a POST.

    Regression for the r20 pool: a slice's server-side keepalive close raced the
    router's checkout of a pooled connection, so the request was sent on a
    connection the router believed healthy, then hit EOF before any response. For
    a POST that error is correctly not replayable, so the router failed closed on
    63% of POSTs while every slice was healthy. The router reuses no connections,
    so an idle close has nothing to race and a fresh connection carries the POST.
    """

    async def run():
        requests_seen = {"count": 0}

        async def read_request(reader: asyncio.StreamReader) -> None:
            head = await reader.readuntil(b"\r\n\r\n")
            length = 0
            for line in head.decode("latin1").split("\r\n")[1:]:
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1])
            if length:
                await reader.readexactly(length)

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            served_on_connection = 0
            try:
                while True:
                    await read_request(reader)
                    served_on_connection += 1
                    requests_seen["count"] += 1
                    if served_on_connection >= 2:
                        # The slice's keepalive idle timer fires as the next request
                        # begins: the request was sent on a connection the client
                        # believed healthy, and the slice closes without responding.
                        writer.close()
                        return
                    body = b'{"ok": true}'
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(body)).encode()
                        + b"\r\n\r\n"
                        + body
                    )
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, OSError):
                pass

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            # Pre-fix, the second POST reuses the pooled connection, the slice
            # closes without responding, and the POST fails closed with 503.
            # Reusing no connections, both POSTs are carried and served.
            app = pool_router(lambda: ["slice-a"], lambda name: f"http://127.0.0.1:{port}")
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://pool") as client,
            ):
                first = await client.post("/v1/chat/completions", json={"model": "frozen-solver"})
                second = await client.post("/v1/chat/completions", json={"model": "frozen-solver"})
            assert first.status_code == 200 and second.status_code == 200
            assert requests_seen["count"] == 2
        finally:
            server.close()

    asyncio.run(run())


def test_staged_solver_can_qualify_while_other_regional_mirrors_finish():
    commands = tpu_launch.commands_for_phase("pilot", tpu.REGIONAL_ROOT, "fixture", "seal", "sha", "judge", Solver.SMALL)
    assert len(commands) == 1
    assert commands[0][commands[0].index("--solver") + 1] == "small"
    assert commands[0][commands[0].index("--replicas") + 1] == "1"


def test_runtime_rejects_non_unit_reward_without_changing_raw_attempt(tmp_path, difficulty_source):
    pytest.importorskip("harbor")
    ledger_worker = importlib.import_module("experiments.post_training.task_curation.difficulty.ledger_worker")
    source = difficulty_source(judged_task())
    path = StoragePath(str(tmp_path / "attempt.json"))
    raw = {"status": "scored", "task_id": "judge-task", "reward": 1.25}
    path.write_text(json.dumps(raw))
    meter = SimpleNamespace(finish=lambda key: 0.0, start=lambda key: None)
    ledger_worker.record_attempt(
        path,
        source=source,
        config=SimpleNamespace(solver=Solver.SMALL, solver_protocol_id=PROTOCOL_ID),
        output=StoragePath(str(tmp_path / "run/trials")),
        ledger=str(tmp_path / "ledger"),
        meter=meter,
        task_key="fixture",
    )
    (row,) = read_rows(str(tmp_path / "ledger"))
    assert row.outcome == ledger_worker.Outcome.UNSCORED
    assert row.reward is None and row.error_identity == "reward_outside_unit_interval"
    assert row.reason == GapReason.GRADER_INFRASTRUCTURE_FAILURE
    assert json.loads(path.read_text()) == raw


def test_tpu_judge_remediation_never_attempts_a_gpu_fallback(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger"
    identity = campaign.identity_bundle()
    campaign.immutable_json(
        StoragePath(str(ledger / "v1/campaign.json")), {"identity": identity, "campaign_id": digest(identity)}
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("A TPU judge repair must never launch a self-hosted GPU judge")

    monkeypatch.setattr(remediate.subprocess, "run", forbidden)
    result = remediate.repair_action(
        QualifyJudgeRoute("MiniMaxAI/MiniMax-M3-MXFP8", (("source", Solver.SMALL),), ()),
        tmp_path / "repair",
        str(ledger),
    )
    assert result["status"] == "blocked"
    assert result["reason"] == GapReason.JUDGE_ROUTE_UNQUALIFIED


def test_full_allocation_waits_for_cancelled_pilot_tasks_to_release_chips(tmp_path, monkeypatch):
    (tmp_path / "pools").mkdir()
    for solver in tpu.SHAPES:
        (tmp_path / "pools" / f"{solver.value}.json").write_text(
            json.dumps({"replicas": [{"engine_jobs": [solver.value]}]})
        )
    checks = []

    def status(command, **kwargs):
        checks.append(command[-1])
        state = "running" if len(checks) <= 3 else "killed"
        return SimpleNamespace(stdout=json.dumps({"job": {"task_state_counts": {state: 2}}}))

    monkeypatch.setattr(tpu_launch.subprocess, "run", status)
    monkeypatch.setattr(tpu_launch.time, "sleep", lambda seconds: None)
    tpu_launch.await_pilot_teardown(str(tmp_path))
    assert len(checks) == 6
    with pytest.raises(TimeoutError, match="refusing full allocation"):
        checks.clear()
        tpu_launch.await_pilot_teardown(str(tmp_path), timeout_seconds=0)


@pytest.mark.parametrize(
    "solver,protocol_id,sweep_max,throughput_per_chip",
    [
        (Solver.SMALL, PROTOCOL_ID, 512, 32),
        (Solver.LARGE, LARGE_DYNAMIC_OUTPUT_PROTOCOL_ID, 256, 16),
    ],
)
@pytest.mark.parametrize("registry_failure", [False, True])
@pytest.mark.parametrize("excluded_tpu_names", [(), ("failed-slice",)])
def test_tpu_owner_qualifies_registers_routes_retains_receipts_and_tears_down(
    tmp_path,
    monkeypatch,
    review_server,
    registry_failure,
    excluded_tpu_names,
    solver,
    protocol_id,
    sweep_max,
    throughput_per_chip,
):
    """Run the whole owner, including its real HTTP router and publication boundary."""
    model = tpu.SOLVER_MODELS[solver]
    review_server.model_ids = [model]
    endpoint = f"http://127.0.0.1:{review_server.server_port}/v1"
    (tmp_path / "staging").mkdir()
    (tmp_path / "staging" / (solver.value + ".json")).write_text(
        json.dumps(
            {
                "model": model,
                "revision": PINS[solver].revision,
                "weights": "gs://marin-us-central2/fixture",
            }
        )
    )
    lifecycle = []
    addresses = {}
    sweeps = []

    class EndOwner(Exception):
        pass

    @contextmanager
    def remote(config):
        info = get_job_info()
        child_constraints = merge_constraints(info.constraints, convert_constraints(config.iris.worker_resources))
        exclusions = [Constraint.from_proto(c.to_proto()) for c in child_constraints if c.key == "tpu-name"]
        assert len(exclusions) == len(excluded_tpu_names)
        for constraint in exclusions:
            assert constraint.op == ConstraintOp.NE and not constraint.is_soft
            assert not evaluate_constraint(AttributeValue("failed-slice"), constraint)
            assert evaluate_constraint(AttributeValue("healthy-slice"), constraint)
        lifecycle.append("slice_enter")
        try:
            yield SimpleNamespace(
                ready_direct_session=lambda: SimpleNamespace(
                    effective_serving=(
                        EffectiveServing(8, 4, 1, 8, 65536)
                        if solver == Solver.SMALL
                        else EffectiveServing(16, 2, 1, 16, 65536)
                    ),
                    model=SimpleNamespace(endpoint=SimpleNamespace(base_url=endpoint)),
                ),
                endpoint_name="slice-fixture",
                jobs=[SimpleNamespace(job_id="/benfeuer/atlas-difficulty-engines-small-v4-fixture-pilot/inference")],
            )
        finally:
            lifecycle.append("slice_exit")

    class Cluster:
        def register_endpoint(self, *, name, address, metadata, access, task_attempt):
            assert access == EndpointAccess.ENDPOINT_ACCESS_LINK
            assert metadata == {"model": model}
            lifecycle.append("register")
            if registry_failure:
                raise EndOwner("registry unavailable")
            addresses[name] = address
            return name

        def unregister_endpoint(self, endpoint_id):
            del addresses[endpoint_id]
            lifecycle.append("unregister")

    # Use the actual Iris namespace boundary. The receipt is consumed by sibling
    # reconcile jobs, which cannot resolve an owner's unqualified local name.
    registry = NamespacedEndpointRegistry(
        Cluster(), Namespace("benfeuer/pool-owner"), TaskAttempt.from_wire("/benfeuer/pool-owner/0:0")
    )

    async def warm(endpoint, model, chips, *, concurrency):
        sweeps.append(concurrency)
        return {"output_tokens_per_second": concurrency * 2, "output_tokens_per_second_per_gpu": concurrency * 2 / chips}

    publish = tpu.publish_pool_receipt

    def publish_then_exit(root, solver, receipt):
        # The actual socket, ASGI lifespan, discovery and streaming proxy all run.
        address = addresses[receipt["endpoint_name"]]
        response = httpx.get(address + "/models")
        assert response.status_code == 200
        assert response.json() == {"data": [{"id": model}]}
        publish(root, solver, receipt)
        raise EndOwner("qualified owner stopped by test")

    monkeypatch.setattr(tpu, "regional_worker", lambda: None)
    monkeypatch.setattr(tpu, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(tpu, "require_secret", lambda name: "fixture")
    monkeypatch.setattr(tpu, "remote_inference", remote)
    monkeypatch.setattr(tpu, "probe_endpoint", lambda *args: {"qualified": True})
    monkeypatch.setattr(tpu, "long_context_probe", lambda *args: {"prompt_tokens": 49009})
    monkeypatch.setattr(tpu, "warm_throughput", warm)
    monkeypatch.setattr(
        tpu,
        "iris_ctx",
        lambda: SimpleNamespace(
            client=SimpleNamespace(resolve_endpoint=lambda name: endpoint.removesuffix("/v1")),
            registry=registry,
            job_id=JobName.from_wire("/benfeuer/pool-owner"),
        ),
    )
    monkeypatch.setattr(tpu, "publish_pool_receipt", publish_then_exit)
    original_info = get_job_info()
    owner = JobInfo(task_id=JobName.from_wire("/benfeuer/pool-owner/0"), advertise_host="127.0.0.1")
    set_job_info(owner)
    try:
        with pytest.raises(EndOwner):
            argv = [
                "engine-pool",
                "--solver",
                solver.value,
                "--registry",
                str(tmp_path / "pools"),
                "--tpu-root",
                str(tmp_path),
                "--replicas",
                "1",
            ]
            if protocol_id != PROTOCOL_ID:
                argv.extend(["--solver-protocol-id", protocol_id])
            for name in excluded_tpu_names:
                argv.extend(["--exclude-tpu-name", name])
            monkeypatch.setattr(sys, "argv", argv)
            engine_pool.main()
        assert get_job_info() is owner
        assert owner.constraints == []
    finally:
        set_job_info(original_info)
    assert sweeps == [8, 32, 128, sweep_max]
    assert lifecycle == (
        ["slice_enter", "register", "slice_exit"]
        if registry_failure
        else ["slice_enter", "register", "unregister", "slice_exit"]
    )
    (qualification,) = (tmp_path / "qualification" / solver.value).glob("*.json")
    archived = json.loads(qualification.read_text())
    assert archived["excluded_tpu_names"] == list(excluded_tpu_names)
    assert archived["replicas"][0]["warm_throughput"]["output_tokens_per_second_per_chip"] == throughput_per_chip
    assert (tmp_path / "pools" / (solver.value + ".json")).exists() is not registry_failure

    assert archived.get("solver_protocol_id", PROTOCOL_ID) == protocol_id
    if protocol_id == PROTOCOL_ID:
        assert "solver_protocol_id" not in archived


def test_replica_exhaustion_serves_degraded_instead_of_dying(tmp_path, monkeypatch, review_server):
    """One replica exhausting its budget withdraws only that slice; the pool keeps serving."""
    model = tpu.SOLVER_MODELS[Solver.SMALL]
    review_server.model_ids = [model]
    endpoint = f"http://127.0.0.1:{review_server.server_port}/v1"
    (tmp_path / "staging").mkdir()
    (tmp_path / "staging" / "small.json").write_text(
        json.dumps(
            {"model": model, "revision": PINS[Solver.SMALL].revision, "weights": "gs://marin-us-central2/fixture"}
        )
    )
    launches = {"count": 0}
    launches_lock = threading.Lock()
    addresses: dict[str, str] = {}

    class EndOwner(Exception):
        pass

    @contextmanager
    def remote(config):
        # The first qualified launch serves for the whole test; every later launch
        # (the second replica's retries) fails fast until its budget exhausts.
        with launches_lock:
            launches["count"] += 1
            sick = launches["count"] > 1
        if sick:
            raise RuntimeError("TPU replica launch failed")
        yield SimpleNamespace(
            ready_direct_session=lambda: SimpleNamespace(
                effective_serving=EffectiveServing(8, 4, 1, 8, 65536),
                model=SimpleNamespace(endpoint=SimpleNamespace(base_url=endpoint)),
            ),
            endpoint_name="slice-fixture",
            jobs=[SimpleNamespace(job_id="/benfeuer/atlas-difficulty-engines-small-v4-fixture-pilot/inference")],
            check_alive=lambda: None,
            backend_state=lambda: InferenceBackendState.READY,
            direct_session=lambda: SimpleNamespace(model=SimpleNamespace(endpoint=SimpleNamespace(base_url=endpoint))),
        )

    class Cluster:
        def register_endpoint(self, *, name, address, metadata, access, task_attempt):
            assert access == EndpointAccess.ENDPOINT_ACCESS_LINK
            addresses[name] = address
            return name

        def unregister_endpoint(self, endpoint_id):
            del addresses[endpoint_id]

    registry = NamespacedEndpointRegistry(
        Cluster(), Namespace("benfeuer/pool-owner"), TaskAttempt.from_wire("/benfeuer/pool-owner/0:0")
    )
    receipts = []

    def publish_receipt(root, solver, receipt):
        receipts.append(receipt)
        raise EndOwner("degraded pool published; ending the test owner")

    async def warm_throughput(endpoint, model, chips, *, concurrency):
        return {"output_tokens_per_second": concurrency * 2, "output_tokens_per_second_per_gpu": concurrency * 2 / chips}

    monkeypatch.setattr(tpu, "regional_worker", lambda: None)
    monkeypatch.setattr(tpu, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(tpu, "require_secret", lambda name: "fixture")
    monkeypatch.setattr(tpu, "remote_inference", remote)
    monkeypatch.setattr(tpu, "probe_endpoint", lambda *args: {"qualified": True})
    monkeypatch.setattr(tpu, "long_context_probe", lambda *args: {"prompt_tokens": 49009})
    monkeypatch.setattr(tpu, "warm_throughput", warm_throughput)
    monkeypatch.setattr(
        tpu,
        "iris_ctx",
        lambda: SimpleNamespace(
            client=SimpleNamespace(resolve_endpoint=lambda name: endpoint.removesuffix("/v1")),
            registry=registry,
            job_id=JobName.from_wire("/benfeuer/pool-owner"),
        ),
    )
    monkeypatch.setattr(tpu, "publish_pool_receipt", publish_receipt)
    monkeypatch.setattr(tpu, "REPLICA_RETRY_BACKOFF", ExponentialBackoff(initial=0.01, maximum=0.01))
    monkeypatch.setattr(tpu, "REPLICA_HEALTH_INTERVAL", 0.05)
    monkeypatch.setattr(tpu, "REPLICA_ATTEMPTS", 2)
    original_info = get_job_info()
    owner = JobInfo(task_id=JobName.from_wire("/benfeuer/pool-owner/0"), advertise_host="127.0.0.1")
    set_job_info(owner)
    try:
        with pytest.raises(EndOwner):
            tpu.run_tpu_pool(Solver.SMALL, str(tmp_path), 2, solver_protocol_id=PROTOCOL_ID)
        assert get_job_info() is owner
        assert owner.constraints == []
    finally:
        set_job_info(original_info)
    (receipt,) = receipts
    assert receipt["chip_count"] == 64  # the allocation target, unchanged by degradation
    assert receipt["active_chip_count"] == 32  # one slice keeps serving
    assert len(receipt["exhausted_replica_indices"]) == 1
    assert receipt["recovering_replica_indices"] == receipt["exhausted_replica_indices"]
    assert receipt["owner_job"] == "/benfeuer/pool-owner"

def test_full_rollout_preserves_pilot_hardware_exclusions(tmp_path):
    pools = tmp_path / "pools"
    pools.mkdir()
    (pools / "large.json").write_text(
        json.dumps(
            {
                "platform": "tpu",
                "chip_count": 32,
                "excluded_tpu_names": ["failed-slice"],
                "replicas": [{"warm_throughput": {"output_tokens_per_second": 1}}],
            }
        )
    )
    with pytest.raises(ValueError, match=r"retain.*exclusions"):
        tpu_launch.validate_pilot(str(tmp_path), (Solver.LARGE,))
    tpu_launch.validate_pilot(str(tmp_path), (Solver.LARGE,), excluded_tpu_names=("failed-slice",))
    (command,) = tpu_launch.commands_for_phase(
        "full", "root", "generation", "seal", "sha", "judge", Solver.LARGE, ("failed-slice",)
    )
    assert command[command.index("--exclude-tpu-name") + 1] == "failed-slice"
    assert command[command.index("--replicas") + 1] == "4"


def test_pilot_teardown_uses_receipt_owners_across_generations_and_rejects_foreign_jobs(tmp_path):
    (tmp_path / "pools").mkdir()
    owners = []
    for index, solver in enumerate(tpu.SHAPES):
        owner = f"/benfeuer/atlas-difficulty-engines-{solver.value}-v4-r{index}-pilot"
        owners.append(owner)
        (tmp_path / "pools" / f"{solver.value}.json").write_text(
            json.dumps({"replicas": [{"engine_jobs": [owner + "/inference-a", owner + "/inference-b"]}]})
        )
    assert tpu_launch.pilot_owners(str(tmp_path)) == sorted(owners)
    (tmp_path / "pools/small.json").write_text(
        json.dumps({"replicas": [{"engine_jobs": ["/someone/foreign/inference"]}]})
    )
    with pytest.raises(ValueError, match="owned pilot"):
        tpu_launch.pilot_owners(str(tmp_path))


def test_full_solver_rollout_replaces_only_its_qualified_pilot(monkeypatch):
    calls = []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tpu_launch",
            "full",
            "--solver",
            "small",
            "--generation",
            "fixture",
            "--gate",
            "fixture",
            "--secrets-env",
            "fixture",
            "--sealed-manifest",
            "fixture",
            "--sealed-sha256",
            "a" * 64,
            "--judge-qualification",
            "fixture",
        ],
    )
    monkeypatch.setattr(tpu_launch, "validate_gate", lambda path: None)
    monkeypatch.setattr(tpu_launch, "validate_staging", lambda root, solvers: calls.append(("stage", solvers)))
    monkeypatch.setattr(tpu_launch, "validate_pilot", lambda root, solvers, **kwargs: calls.append(("qualify", solvers)))
    monkeypatch.setattr(
        tpu_launch, "pilot_owners", lambda root, solvers: ["/benfeuer/atlas-difficulty-engines-small-v4-old-pilot"]
    )
    monkeypatch.setattr(tpu_launch, "await_pilot_teardown", lambda root, *, solvers: calls.append(("released", solvers)))
    monkeypatch.setattr(tpu_launch, "controller_environment", lambda path: {})
    monkeypatch.setattr(tpu_launch.subprocess, "run", lambda command, **kwargs: calls.append(("command", command)))
    tpu_launch.main()
    selected = (Solver.SMALL,)
    assert ("stage", selected) in calls and ("qualify", selected) in calls and ("released", selected) in calls
    commands = [value for kind, value in calls if kind == "command"]
    assert len(commands) == 2
    assert commands[0] == [
        "iris-cancel-own",
        "--cluster",
        "marin",
        "/benfeuer/atlas-difficulty-engines-small-v4-old-pilot",
    ]
    assert commands[1][commands[1].index("--solver") + 1] == "small"
    assert commands[1][commands[1].index("--replicas") + 1] == "2"


def judge_qualification_record():
    return {
        "judge_identity": campaign.identity_bundle()["judge"],
        "fixtures": [
            {
                "expected": verdict,
                "reward": float(verdict == "CORRECT"),
                "class": "reasoning-budget-stress" if index == 0 else "basic",
                "source_max_completion_tokens": 64 if index == 0 else 8192,
                "detail": {
                    "verdict": verdict,
                    "judge_request": {"max_completion_tokens": 8192},
                },
            }
            for index, verdict in enumerate(("CORRECT", "INCORRECT", "NOT_ATTEMPTED", "INCORRECT"))
        ],
        "tokenization": {
            "tools_thinking_probe": {"completion": {"usage": {"prompt_tokens": 3}}, "pinned_prompt_tokens": 3}
        },
    }


def test_campaign_judge_recovers_truncated_verdict_without_changing_frozen_task(
    tmp_path, monkeypatch, difficulty_source, review_server
):
    task = judged_task().model_copy(
        update={
            "grader": (
                verifyit_package(
                    JudgeSpec(
                        model="original",
                        references=("Four",),
                        max_completion_tokens=64,
                        exact_gate=False,
                        parse_attempts=1,
                    )
                ).grader
            )
        }
    )
    frozen = task.model_dump(mode="json")
    source = difficulty_source(task)
    monkeypatch.setattr(difficulty_preparation, "panel_task_runtimes", lambda panel: ([task], [{}]))
    prepared = difficulty_preparation.prepare_source(source, tmp_path / "prepared", judge_version=campaign.JUDGE_VERSION)
    path = Path(prepared.tasks[0].path)
    derived = TaskSpec.model_validate_json((path / "task-spec.json").read_text())
    review_server.judge_replies.extend([JudgeReply("SCORE: 1", "length"), JudgeReply("SCORE: 1")])
    reward = grade_judge_candidate(
        judge_spec(derived.grader),
        "Four.",
        connection=JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture"),
        runtime=None,
    )
    assert reward.reward == 1
    assert [(r["max_completion_tokens"], r.get("reasoning_effort")) for r in review_server.requests] == [
        (8192, None),
        (16384, None),
    ]
    assert task.model_dump(mode="json") == frozen
    assert derived.environment_requirements == task.environment_requirements
    declaration = json.loads((path / "judge-redeclaration.json").read_text())
    assert declaration["original_judge"]["max_completion_tokens"] == 64
    assert declaration["effective_judge"]["max_completion_tokens"] == 8192
    assert declaration["original_task_sha256"] == digest(frozen)


def test_campaign_judge_preserves_larger_script_budget_and_rubric(review_server):
    task = judged_task()
    task = task.model_copy(
        update={
            "grader": ScriptGrader(
                argv=("python", "/tests/grade.py"),
                environment=EnvironmentRequirements(
                    docker_image="ubuntu@sha256:" + "a" * 64, command_semantics=CommandSemantics.LINUX_PROCESS
                ),
                judge=JudgeSpec(
                    model="original",
                    references=("Four",),
                    exact_gate=False,
                    max_completion_tokens=32768,
                    incomplete_retry_tokens=65536,
                ),
            )
        }
    )
    frozen = task.model_dump(mode="json")
    derived = campaign.redeclare_judge(task)
    review_server.judge_replies.append(JudgeReply("SCORE: 1"))
    result = grade_judge_candidate(
        judge_spec(derived.grader),
        "Four.",
        connection=JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture"),
        runtime=None,
    )
    assert result.reward == 1
    assert review_server.requests[0]["max_completion_tokens"] == 32768
    assert judge_spec(derived.grader).incomplete_retry_tokens == 65536
    assert task.model_dump(mode="json") == frozen
    assert judge_spec(derived.grader).references == judge_spec(task.grader).references


@pytest.mark.parametrize(
    "defect", ["source-sized-budget", "reasoning-override", "no-stress-fixture", "unstressed-source-budget"]
)
def test_judge_qualification_rejects_profile_that_did_not_exercise_substitute_budget(tmp_path, defect):
    record = judge_qualification_record()
    if defect == "source-sized-budget":
        record["fixtures"][0]["detail"]["judge_request"]["max_completion_tokens"] = 64
    elif defect == "reasoning-override":
        record["fixtures"][0]["detail"]["judge_request"]["reasoning_effort"] = "none"
    elif defect == "no-stress-fixture":
        record["fixtures"][0]["class"] = "basic"
    else:
        record["fixtures"][0]["source_max_completion_tokens"] = 8192
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="qualification"):
        campaign.qualified_judge(str(path))


@pytest.mark.parametrize("solver_drift", [False, True])
def test_regional_judge_rebind_reuses_inputs_and_preserves_old_ledger(tmp_path, monkeypatch, solver_drift):
    prefix = "gs://marin-us-central2/rebind-fixture"

    def mapped(uri):
        return StoragePath(str(tmp_path / str(uri).removeprefix(prefix).lstrip("/")))

    monkeypatch.setattr(campaign, "StoragePath", mapped)
    monkeypatch.setattr(campaign, "regional_worker", lambda: None)
    queue_uri = prefix + "/old/sources.json"
    queue = [{"panel": {key: prefix + "/old/" + key for key in ("panel_path", "input_artifact", "evidence_url")}}]
    mapped(queue_uri).parent.mkdirs()
    mapped(queue_uri).write_text(json.dumps(queue))
    queue_sha = hashlib.sha256(mapped(queue_uri).read_bytes()).hexdigest()
    seal_uri = prefix + "/seal.json"
    mapped(seal_uri).write_text(json.dumps({"sealed_at": "2026-11-24T23:00:00+00:00"}))
    previous_identity = json.loads(json.dumps(campaign.identity_bundle()))
    previous_identity["judge"] = {"version": "previous-judge-policy"}
    if solver_drift:
        previous_identity["solvers"]["small"]["pin"]["revision"] = "different-weights"
    previous = {
        "campaign_id": digest(previous_identity),
        "identity": previous_identity,
        "cell_key": ["campaign_id", "source_id", "solver", "registry_revision"],
        "queues": [[queue_uri, queue_sha]],
        "parent_seal": {"uri": seal_uri, "sha256": hashlib.sha256(mapped(seal_uri).read_bytes()).hexdigest()},
        "holds": [
            {"source_id": "held-source", "registry_revision": "frozen", "reason": "EXECUTABILITY_ADMISSION_PENDING"}
        ],
    }
    previous_uri = prefix + "/old/ledger/v1/campaign.json"
    mapped(previous_uri).parent.mkdirs()
    mapped(previous_uri).write_text(json.dumps(previous))
    raw = mapped(previous_uri).read_bytes()
    old_rows = mapped(prefix + "/old/ledger/v1/rows/historical.jsonl")
    old_rows.parent.mkdirs()
    old_rows.write_text('{"historical-score": 1}\n')
    qualification_uri = prefix + "/qualification.json"
    mapped(qualification_uri).write_text(json.dumps(judge_qualification_record()))
    for solver in (Solver.SMALL, Solver.LARGE, Solver.SNOWBALL):
        path = mapped(prefix + "/old/staging/" + solver.value + ".json")
        path.parent.mkdirs()
        path.write_text(json.dumps({"revision": PINS[solver].revision, "weights": prefix + "/weights/" + solver.value}))
    if solver_drift:
        with pytest.raises(ValueError, match="identical frozen solvers"):
            campaign.rebind_regional_campaign(
                prefix + "/new", previous_uri, hashlib.sha256(raw).hexdigest(), qualification_uri
            )
        assert not (tmp_path / "new").exists()
    else:
        campaign.rebind_regional_campaign(
            prefix + "/new", previous_uri, hashlib.sha256(raw).hexdigest(), qualification_uri
        )
        rebound = campaign.campaign_record(prefix + "/new/ledger")
        assert rebound["campaign_id"] != previous["campaign_id"]
        assert rebound["queues"] == previous["queues"]
        assert mapped(queue_uri).read_text() == json.dumps(queue)
        assert rebound["holds"] == previous["holds"]
        rows = read_rows(str(tmp_path / "new/ledger"))
        assert len(rows) == 4 and all(row.outcome.value == "observation" for row in rows)
        assert all(row.source_id == "held-source" for row in rows)
    assert mapped(previous_uri).read_bytes() == raw
    assert old_rows.read_text() == '{"historical-score": 1}\n'


@pytest.mark.parametrize(
    "solver,protocol_id", [(Solver.SMALL, LARGE_DYNAMIC_OUTPUT_PROTOCOL_ID), (Solver.LARGE, "unknown-policy")]
)
def test_pool_policy_mismatch_fails_before_regional_allocation(tmp_path, solver, protocol_id):
    # Outside Iris, reaching placement would fail with a missing-context error.
    # A bad declared policy must fail before staging, placement or registry writes.
    with pytest.raises(ValueError, match="Unknown solver protocol"):
        tpu.run_tpu_pool(solver, str(tmp_path), 1, solver_protocol_id=protocol_id)
    assert not list(tmp_path.iterdir())
