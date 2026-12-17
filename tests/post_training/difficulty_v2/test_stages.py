# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contracts for pinned panels, resumable trials and live Atlas seals."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from finestore.rl.difficulty import DifficultyGap, MeasurementStatus
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from sqlalchemy import func, insert, select, update
from sqlalchemy.exc import IntegrityError
from taskcompendium.task_key import format_task_key

from experiments.post_training.atlas_v2.adapters.s3_store import S3ObjectStore
from experiments.post_training.atlas_v2.db import SEAL_CELLS, SEAL_LOADS, SEALS, TABLES, SqlAtlasDb
from experiments.post_training.atlas_v2.models import IntegrityError as ObjectIntegrityError
from experiments.post_training.atlas_v2.models import LockHeldError
from experiments.post_training.atlas_v2.server import LocalAtlasServerFactory
from experiments.post_training.atlas_v2.storage import LocalObjectStore, MissingObjectError
from experiments.post_training.difficulty_v2.cli import main
from experiments.post_training.difficulty_v2.db import (
    LOCKS,
    PANELS,
    TRIALS,
    DifficultyDb,
    postgres_schema,
)
from experiments.post_training.difficulty_v2.models import CellSelection, SolverConfig, SourcePin, Trial, TrialStatus
from experiments.post_training.difficulty_v2.run_trials import (
    RuntimeExecutor,
    TrialExecution,
    run_trials,
    run_with_runtime,
)
from experiments.post_training.difficulty_v2.sample_panel import panel_id, read_tasks, sample_panel
from experiments.post_training.difficulty_v2.seal import seal
from experiments.post_training.difficulty_v2.status import status


def mock_solver_client(replies: list[str | Exception]) -> openai.AsyncOpenAI:
    items = iter(replies)
    call_idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        reply = next(items)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(
            200,
            json={
                "id": f"resp-{call_idx}",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            },
        )

    return openai.AsyncOpenAI(
        base_url="https://fixture/v1",
        api_key="fixture-secret",
        default_headers={"x-priority": "bulk"},
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


class Solver:
    def __init__(self, replies: list[str | Exception]):
        self.replies = replies


def execute(
    db: DifficultyDb, store: LocalObjectStore, source: SourcePin, solver: SolverConfig, provider: Solver, size: int = 2
) -> int:
    panel = sample_panel(db, store, sample_size=size)[0]
    client = mock_solver_client(provider.replies)

    async def run():
        async with client, ShellboxContext() as machines:
            return await run_trials(
                db,
                store,
                panel_id=panel.panel_id,
                config=solver,
                tasks=read_tasks(store, source),
                execute=RuntimeExecutor(machines, client, solver),
                trace_root="s3://regional/traces",
                iris_job_id="fixture-job",
            )

    return asyncio.run(run())


def test_panel_stratifies_and_reuses_unchanged_content_across_loads(db, store, source, tmp_path):
    panel = sample_panel(db, store, sample_size=2)[0]
    assert len(panel.task_keys) == 2
    assert any(key.task_id == "task::0" for key in panel.task_keys)
    assert all(key.source_id == source.source_id for key in panel.task_keys)
    with db.engine.begin() as conn:
        load = dict(conn.execute(select(TABLES["loads"])).mappings().one())
        load["load_id"] = "load-2"
        conn.execute(insert(TABLES["loads"]).values(**load))
        conn.execute(update(TABLES["current"]).values(load_id="load-2"))
        row = dict(conn.execute(select(TABLES["load_sources"])).mappings().one())
        row["load_id"] = "load-2"
        conn.execute(insert(TABLES["load_sources"]).values(**row))
    (tmp_path / "objects/regional/tasks.parquet").unlink()  # The unchanged panel must not reread its task object.
    assert sample_panel(db, store, sample_size=2) == [panel]
    changed = replace(source, tasks_sha256="f" * 64)
    assert panel_id(changed, 2, 0) != panel.panel_id
    assert panel_id(source, 2, 1) != panel.panel_id


def test_trials_resume_missing_slots_and_retry_infrastructure_without_overwriting_scores(
    db, store, source, solver, monkeypatch
):
    provider = Solver(["B", ConnectionError("capacity"), "B"])
    original = store.write_bytes_immutable
    uploads = 0

    def upload(uri, data, expected_sha256=None):
        nonlocal uploads
        uploads += 1
        if uploads == 3:
            raise RuntimeError("worker interrupted")
        return original(uri, data, expected_sha256)

    monkeypatch.setattr(store, "write_bytes_immutable", upload)
    with pytest.raises(RuntimeError, match="worker interrupted"):
        execute(db, store, source, solver, provider)
    with db.engine.connect() as conn:
        before = conn.execute(select(TRIALS).order_by(TRIALS.c.attempt_idx)).mappings().all()
    assert [row["status"] for row in before] == ["scored", "infra_error"]
    assert before[1]["reward"] is None
    assert before[1]["gap_reason"] == DifficultyGap.HOSTED_DISPATCH_INTERRUPTED.name
    monkeypatch.setattr(store, "write_bytes_immutable", original)
    resumed = Solver(["C", "B", "B"])
    assert execute(db, store, source, solver, resumed) == 3
    assert execute(db, store, source, solver, Solver([])) == 0
    with db.engine.connect() as conn:
        rows = conn.execute(select(TRIALS)).mappings().all()
    assert len(rows) == 4 and sum(row["reward"] for row in rows) == 3.0
    assert next(row for row in rows if row["trace_sha256"] == before[0]["trace_sha256"]) == before[0]
    for row in rows:
        trace = json.loads(store.read_bytes_verified(row["trace_uri"], row["trace_sha256"]))
        assert trace["task_key"] == row["task_key"]
        assert row["task_key"].startswith(source.source_id + "::")
        assert trace["grade"]["status"] == "graded"
    with pytest.raises(ValueError, match="configuration changed"):
        execute(db, store, source, replace(solver, model="another-model"), Solver([]))


def test_trial_writes_reject_unmapped_gaps_and_stale_owners(db, store, source, solver):
    panel = sample_panel(db, store, sample_size=1)[0]
    trial = Trial(
        panel.panel_id,
        panel.task_keys[0],
        solver.solver_id,
        solver.fingerprint,
        0,
        TrialStatus.INFRA_ERROR,
        None,
        DifficultyGap.PROVIDER_CAPACITY_WAIT,
        "s3://regional/trace",
        "a" * 64,
        0,
        0,
        1,
    )
    with db.cell_lease(panel.panel_id, solver, "worker-1", "iris", 60) as lease:
        with pytest.raises(LockHeldError):
            with db.cell_lease(panel.panel_id, solver, "worker-2", "iris", 60):
                pass
        with pytest.raises(ValueError, match="Unmapped DifficultyGap"):
            db.write_trial(lease, replace(trial, gap_reason="made_up_gap"), 60)
        # The SQL constraint rejects bypassing the typed API too.
        with pytest.raises(IntegrityError):
            with db.engine.begin() as conn:
                conn.execute(
                    insert(TRIALS).values(
                        panel_id=panel.panel_id,
                        task_key=format_task_key(source.source_id, panel.task_keys[0].task_id),
                        solver_id=solver.solver_id,
                        solver_fingerprint=solver.fingerprint,
                        attempt_idx=0,
                        status="infra_error",
                        reward=None,
                        gap_reason="made_up_gap",
                        trace_uri=trial.trace_uri,
                        trace_sha256=trial.trace_sha256,
                        prompt_tokens=0,
                        completion_tokens=0,
                        latency_ms=1,
                        created_at=db.now(),
                    )
                )
        db.now = lambda: lease.expires_at + timedelta(seconds=1)
        with db.cell_lease(panel.panel_id, solver, "worker-2", "iris", 60) as replacement:
            with pytest.raises(LockHeldError):
                db.write_trial(lease, trial, 60)
            db.write_trial(replacement, trial, 60)
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(TRIALS)).scalar_one() == 1
        assert conn.execute(select(func.count()).select_from(LOCKS)).scalar_one() == 0


def test_seal_publishes_cells_and_keeps_old_snapshots(db, store, source, solver):
    execute(db, store, source, solver, Solver(["B", "C", "B", ConnectionError("capacity")]))
    selection = CellSelection((solver,), sample_size=2)
    (partial,) = status(db, selection=selection)["cells"]
    assert partial["pass_rate"] == pytest.approx(2 / 3)
    # Three scored attempts across clusters of sizes two and one give an effective size of 9/5.
    assert partial["wilson_95"]["low"] == pytest.approx(0.1479638235)
    assert partial["wilson_95"]["high"] == pytest.approx(0.9583916457)
    assert execute(db, store, source, solver, Solver(["B"])) == 1
    receipt = seal(db, store, selection=selection, manifest_root="s3://regional/seals")
    assert seal(db, store, selection=selection, manifest_root="s3://regional/seals") == receipt
    atlas = SqlAtlasDb(str(db.engine.url))
    try:
        with LocalAtlasServerFactory(atlas).start(pinned_load_id="load-1") as url:
            response = httpx.get(f"{url}/api/difficulty").raise_for_status().json()
            assert response["load_id"] == "load-1"
            (published,) = response["seals"]
            assert published["snapshot_id"] == receipt["snapshot_id"]
            (cell,) = published["cells"]
            assert httpx.get(f"{url}/api/difficulty", params={"load_id": "other"}).json()["seals"] == []
            next_receipt = seal(
                db, store, selection=replace(selection, sample_size=3), manifest_root="s3://regional/seals"
            )
            (current,) = httpx.get(f"{url}/api/difficulty").raise_for_status().json()["seals"]
            assert current["snapshot_id"] == next_receipt["snapshot_id"] != published["snapshot_id"]
    finally:
        atlas.close()
    assert (cell["state"], cell["measured"], cell["measurement_status"]) == (
        "MEASURED",
        True,
        MeasurementStatus.MEASURED.value,
    )
    assert (cell["scored_tasks"], cell["scored_attempts"], cell["solved_attempts"]) == (2, 4, 3)
    assert (cell["pass_rate"], cell["mean_reward"], cell["difficulty"]) == (0.75, 0.75, 0.25)
    # Two equally weighted task clusters give an effective sample size of two.
    assert cell["wilson_95"]["low"] == pytest.approx(0.1978674558)
    assert cell["wilson_95"]["high"] == pytest.approx(0.9733226580)
    assert cell["gaps"] == [] and cell["missing_attempts"] == 0
    manifest = store.read_json_verified(receipt["manifest_uri"], receipt["manifest_sha256"])
    assert manifest["cells"] == [cell]
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(SEALS)).scalar_one() == 2
        assert conn.execute(select(SEAL_LOADS.c.snapshot_id)).scalar_one() == next_receipt["snapshot_id"]
        assert (
            conn.execute(
                select(SEAL_CELLS.c.cell).where(SEAL_CELLS.c.snapshot_id == receipt["snapshot_id"])
            ).scalar_one()
            == cell
        )


def test_status_cli_since_reports_recent_delta_and_missing_panel_gaps(db, store, source, solver, tmp_path, capsys):
    assert execute(db, store, source, solver, Solver(["B", "B", "B", "B"])) == 4
    with db.engine.begin() as conn:
        conn.execute(update(TRIALS).where(TRIALS.c.attempt_idx == 0).values(created_at=db.now() - timedelta(hours=25)))
    report = status(db, selection=CellSelection((solver,), sample_size=2), since="24h")
    assert report["solvers"]["small"]["scored_attempts_since"] == 2
    assert report["solvers"]["small"]["scored_attempts"] == 4
    config_file = tmp_path / "solvers.json"
    config_file.write_text(json.dumps([solver.to_json()]))
    main(["--dsn", str(db.engine.url), "status", "--solvers", str(config_file), "--sample-size", "3", "--since", "24h"])
    actual = json.loads(capsys.readouterr().out)
    assert actual["cells"][0]["state"] == "NEEDS_ATTEMPTS"
    assert actual["cells"][0]["gaps"] == [{"reason": DifficultyGap.AWAITING_SCORED_COVERAGE.name, "count": 6}]
    assert actual["solvers"]["small"]["scored_attempts"] == 0


def test_partial_and_blocked_cells_exclude_unscored_rewards(db, store, source, solver):
    panel = sample_panel(db, store, sample_size=2)[0]
    selection = CellSelection((solver,), sample_size=2)
    with db.cell_lease(panel.panel_id, solver, "worker", "iris", 60) as lease:
        for key in panel.task_keys:
            for attempt_idx in range(solver.attempts):
                scored = key == panel.task_keys[0]
                db.write_trial(
                    lease,
                    Trial(
                        panel.panel_id,
                        key,
                        solver.solver_id,
                        solver.fingerprint,
                        attempt_idx,
                        TrialStatus.SCORED if scored else TrialStatus.INVALID_TASK,
                        0.5 if scored else None,
                        None if scored else DifficultyGap.INVALID_REFERENCE,
                        "s3://regional/trace",
                        "a" * 64,
                        0,
                        0,
                        1,
                    ),
                    60,
                )
            if key == panel.task_keys[0]:
                partial = status(db, selection=selection)["cells"][0]
                assert (partial["state"], partial["scored_attempts"], partial["missing_attempts"]) == ("PARTIAL", 2, 2)
    report = status(db, selection=selection)
    cell = report["cells"][0]
    assert (cell["state"], cell["measurement_status"], cell["measured"]) == ("BLOCKED", "blocked", False)
    assert (cell["scored_tasks"], cell["scored_attempts"], cell["pass_rate"], cell["mean_reward"]) == (1, 2, 0.0, 0.5)
    assert cell["gaps"] == [{"reason": DifficultyGap.INVALID_REFERENCE.name, "count": 2}]
    # An unattempted solver has coverage gaps, without being labelled a bad source.
    empty = status(db, selection=replace(selection, solvers=(replace(solver, solver_id="large"),)))["cells"][0]
    assert (empty["state"], empty["pass_rate"], empty["mean_reward"]) == ("NEEDS_ATTEMPTS", None, None)
    assert empty["missing_attempts"] == 4


def test_failed_manifest_upload_preserves_published_seal(db, store, source, solver, monkeypatch):
    selection = CellSelection((solver,), sample_size=2)
    old = seal(db, store, selection=selection, manifest_root="s3://regional/seals")
    execute(db, store, source, solver, Solver(["B", "B", "B", "B"]))

    def unavailable(uri, payload):
        raise OSError("object storage unavailable")

    monkeypatch.setattr(store, "write_json_immutable", unavailable)
    with pytest.raises(OSError, match="object storage unavailable"):
        seal(db, store, selection=selection, manifest_root="s3://regional/seals")
    with db.engine.connect() as conn:
        assert conn.execute(select(SEAL_LOADS.c.snapshot_id)).scalar_one() == old["snapshot_id"]
        assert conn.execute(select(func.count()).select_from(SEALS)).scalar_one() == 1
        assert conn.execute(select(SEAL_CELLS.c.cell)).scalar_one()["state"] == "NEEDS_ATTEMPTS"


def test_sample_checks_pins_filters_population_and_clamps_small_sources(db, store, source):
    with db.engine.begin() as conn:
        conn.execute(
            insert(TABLES["load_sources"]).values(
                load_id="load-1",
                source_id="excluded",
                status="Excluded",
                final_tasks_uri="unreadable",
                final_tasks_sha256="f" * 64,
                final_task_count=100,
                receipts_json="[]",
            )
        )
    panel = sample_panel(db, store, sample_size=100)[0]
    assert len(panel.task_keys) == source.task_count
    assert panel.source_id == source.source_id
    with db.engine.begin() as conn:
        conn.execute(
            update(TABLES["load_sources"])
            .where(TABLES["load_sources"].c.source_id == source.source_id)
            .values(final_task_count=source.task_count + 1)
        )
    with pytest.raises(ValueError, match="task count"):
        sample_panel(db, store, sample_size=101)
    with db.engine.begin() as conn:
        conn.execute(
            update(TABLES["load_sources"])
            .where(TABLES["load_sources"].c.source_id == source.source_id)
            .values(final_tasks_sha256="f" * 64)
        )
    with pytest.raises(ObjectIntegrityError, match="integrity failure"):
        sample_panel(db, store, sample_size=101)


def test_equal_task_ids_from_different_sources_remain_distinct(db, store, source, solver):
    with db.engine.begin() as conn:
        row = dict(conn.execute(select(TABLES["load_sources"])).mappings().one())
        row["source_id"] = "another/source"
        conn.execute(insert(TABLES["load_sources"]).values(**row))
    panels = sample_panel(db, store, sample_size=1)
    assert len(panels) == 2
    assert panels[0].task_keys[0].source_id != panels[1].task_keys[0].source_id
    first_source = replace(source, source_id=panels[0].source_id)
    execute(db, store, first_source, solver, Solver(["B", "B"]), size=1)
    cells = status(db, selection=CellSelection((solver,), sample_size=1))["cells"]
    assert [(cell["source_id"], cell["scored_attempts"]) for cell in cells] == [
        ("another/source", 2),
        ("fixture/source", 0),
    ]


def test_runtime_uses_openai_transport_and_canonical_verifier(db, store, source, solver):
    requests: list[tuple[dict[str, Any], str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((json.loads(request.content), request.headers.get("x-priority")))
        return httpx.Response(
            200,
            json={
                "id": f"resp-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": solver.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "B"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8},
            },
        )

    client = openai.AsyncOpenAI(
        base_url="https://fixture/v1",
        api_key="fixture-token",
        timeout=60,
        default_headers={"x-priority": "bulk"},
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    panel = sample_panel(db, store, sample_size=1)[0]
    assert (
        run_with_runtime(
            db,
            store,
            panel_id=panel.panel_id,
            config=solver,
            tasks=read_tasks(store, source),
            client=client,
            deployment=ShellboxConfig(),
            trace_root="s3://regional/traces",
            iris_job_id="iris-fixture",
        )
        == 2
    )
    assert len(requests) == 2 and all(body["model"] == solver.model and prio == "bulk" for body, prio in requests)
    report = status(db, selection=CellSelection((solver,), sample_size=1))
    assert report["cells"][0]["pass_rate"] == 1.0
    with db.engine.connect() as conn:
        assert conn.execute(select(func.sum(TRIALS.c.prompt_tokens))).scalar_one() == 14


def test_deployment_ddl_matches_the_writer_and_gap_taxonomy():
    assert Path("experiments/post_training/difficulty_v2/schema.sql").read_text() == postgres_schema()


def test_sampling_rejects_non_roundtripping_task_identity_before_persistence(db, store, source):
    with db.engine.begin() as conn:
        conn.execute(update(TABLES["load_sources"]).values(source_id="source:"))
    with pytest.raises(ValueError, match="source"):
        sample_panel(db, store, sample_size=1)
    with db.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(PANELS)).scalar_one() == 0


def test_partial_solver_publication_keeps_the_full_existing_seal(db, store, source, solver):
    selection = CellSelection((solver,), sample_size=2)
    first = seal(
        db,
        store,
        selection=replace(selection, solvers=(solver, replace(solver, solver_id="large"))),
        manifest_root="s3://regional/seals",
    )
    with pytest.raises(ValueError, match="full solver set"):
        seal(db, store, selection=selection, manifest_root="s3://regional/seals")
    with db.engine.connect() as conn:
        assert conn.execute(select(SEAL_LOADS.c.snapshot_id)).scalar_one() == first["snapshot_id"]


def test_read_tasks_filters_to_requested_panel_keys_while_verifying_population(db, store, source):
    panel = sample_panel(db, store, sample_size=1)[0]
    wanted = {format_task_key(ref.source_id, ref.task_id) for ref in panel.task_keys}
    subset = read_tasks(store, source, only_task_keys=wanted)
    assert set(subset) == wanted
    assert subset[next(iter(wanted))].id == panel.task_keys[0].task_id
    with pytest.raises(ValueError, match="Final task count differs"):
        read_tasks(store, replace(source, task_count=source.task_count + 1), only_task_keys=wanted)


def test_sample_panel_filters_by_source_id_and_skips_missing_objects(db, store, source):
    with db.engine.begin() as conn:
        load_id = db.active_load(conn)
        conn.execute(
            insert(TABLES["load_sources"]).values(
                load_id=load_id,
                source_id="Legacy:unmaterialized",
                status="Available",
                final_tasks_uri="s3://regional/deduped/legacy/tasks.parquet",
                final_tasks_sha256="0" * 64,
                final_task_count=10,
                receipts_json="{}",
            )
        )
    filtered = sample_panel(db, store, sample_size=1, source_ids=[source.source_id])
    assert [p.source_id for p in filtered] == [source.source_id]
    with pytest.raises(ValueError, match="Unknown or non-Available"):
        sample_panel(db, store, sample_size=1, source_ids=["NoSuch:source"])
    skipped: list[SourcePin] = []
    panels = sample_panel(db, store, sample_size=1, on_missing=skipped.append)
    assert [p.source_id for p in panels] == [source.source_id]
    assert [s.source_id for s in skipped] == ["Legacy:unmaterialized"]
    # Corrupt hash must still raise IntegrityError even when on_missing is configured.
    with db.engine.begin() as conn:
        conn.execute(
            update(TABLES["load_sources"])
            .where(TABLES["load_sources"].c.source_id == source.source_id)
            .values(final_tasks_sha256="f" * 64)
        )
    with pytest.raises(ObjectIntegrityError, match="integrity failure"):
        sample_panel(db, store, sample_size=1, source_ids=[source.source_id], on_missing=skipped.append)


def test_run_trials_executes_concurrently_up_to_limit(db, store, source, solver):
    panel = sample_panel(db, store, sample_size=2)[0]
    tasks = read_tasks(store, source)
    in_flight = 0
    peak_in_flight = 0
    reached_parallel = asyncio.Event()

    async def execute(_task):
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        if in_flight >= 2:
            reached_parallel.set()
        await asyncio.wait_for(reached_parallel.wait(), timeout=5.0)
        in_flight -= 1
        return TrialExecution(TrialStatus.SCORED, 1.0, None, {"grade": {"status": "graded"}})

    written = asyncio.run(
        run_trials(
            db,
            store,
            panel_id=panel.panel_id,
            config=solver,
            tasks=tasks,
            execute=execute,
            trace_root="s3://regional/traces",
            iris_job_id="iris-concurrent",
            concurrency=2,
        )
    )
    assert written == 4
    assert peak_in_flight == 2


def test_open_verified_file_streams_and_cleans_up_temp_file(tmp_path):
    store = S3ObjectStore()
    uri, digest = store.write_bytes_immutable(f"file://{tmp_path}/obj.bin", b"streamed-payload")
    with store.open_verified_file(uri, digest) as temp_path:
        assert temp_path.read_bytes() == b"streamed-payload"
    assert not temp_path.exists()
    with pytest.raises(ObjectIntegrityError, match="integrity failure"), store.open_verified_file(uri, "0" * 64):
        pass
    with (
        pytest.raises(MissingObjectError),
        store.open_verified_file(f"file://{tmp_path}/missing.bin", digest),
    ):
        pass
