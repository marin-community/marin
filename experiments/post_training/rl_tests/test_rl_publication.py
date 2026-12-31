# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, local
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from evalrecords.records import EvalRunRecord, TaskCoverage, read_record, write_record
from finestore.rl.rl_progress import Verdict
from finestore.rl.rollouts import RolloutAttempt, RolloutLog, RolloutOutcome, RolloutRecord
from finestore.rl.run_records import (
    AttemptRecord,
    CheckpointReference,
    LaunchState,
    RolloutMetadata,
    read_evaluations,
    run_records_root,
    write_attempt,
    write_evaluations,
)
from fsspec.core import url_to_fs
from iris.cluster.backends.k8s.tasks import POD_DELETED_TERMINAL_REASON
from iris.cluster.types import JobCategory
from iris.resources.state import JobState, TaskState
from marin.execution.artifact import RECORD_FILENAME
from marin.execution.lazy import ArtifactStep
from marin.execution.step_status import StatusFile
from marin.rl.skyrl_records import read_stored_skyrl_attempts, recorded_launch
from rigging.filesystem.step_status import STATUS_SUCCESS
from rolloutengine.agents.pi.agent import PI_HARNESS
from taskcompendium.evaluation.spec import Metrics, SummaryKind

from experiments.evaluation.pipeline import EvaluationResult
from experiments.post_training import rl as runner
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_index, rl_mini_scoring
from experiments.post_training import rl_nightly_controls as nightly
from experiments.post_training import rl_publication as publication
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.mochi_rl import MOCHI
from experiments.post_training.rl_index import APPLET_ID
from experiments.post_training.rl_index import list_attempts as read_progress_index
from experiments.post_training.rl_measurements import lineage_gpu_hours
from experiments.post_training.rl_mini import MINI_LITE_EVALUATIONS, MINI_VERSION, mini_evaluations
from experiments.post_training.rl_presets import UPDATE_SECONDS_METRIC
from experiments.post_training.rl_tests.fixtures import (
    FakeIris,
    FakeLauncher,
    FakeMarina,
    nightly_tick,
    replace_evaluations,
    write_artifact_record,
    write_json,
    write_metrics,
)
from experiments.post_training.rl_tests.fixtures import controls as write_controls
from experiments.post_training.skyrl_test_support import read_skyrl_metrics, selection_summary
from infra.marina.tests.rl_progress_fixtures import grader_report
from vendor.skyrl.marinskyrl.checkpoint_paths import checkpoint_scores_path

pytestmark = pytest.mark.usefixtures("source_provenance")


@pytest.mark.parametrize(
    "case, steps, elapsed, gpu_hours, failed",
    [
        ("composed", 2, 3600, 40, []),
        ("control-archive-provenance", 2, 3600, 40, []),
        ("missing-evaluation", None, 3600, 40, ["evaluation_records_available"]),
        ("unknown-accelerator", 2, 3600, 40, []),
        ("lineage", 4, 7200, 60, []),
        ("unknown-grandparent", None, None, None, []),
        ("unknown-allocation", 2, None, None, []),
        ("untracked", None, 3600, 40, ["eval_lite/grader_error_fraction", "eval_lite/initial/grader_error_fraction"]),
    ],
)
def test_publish_cli_rebuilds_stored_measurements(
    preset_table, recorded_runs, monkeypatch, case, steps, elapsed, gpu_hours, failed
):
    updates = 4 if case == "lineage" else 2
    preset = replace(snowball_model.SNOWBALL.by_name["learning-medium"], updates=updates, measured=range(1, updates + 1))
    table = preset_table(preset)
    untracked = case in {"missing-evaluation", "untracked"}
    control = case == "control-archive-provenance"
    fields = {"config.skyrl.trainer.logger": ["console", "files"]} if untracked else {}
    path = recorded_runs(
        preset.name, "tests/stored-progress", attempt_id="native-attempt", table=table, receipt=fields, control=control
    )
    export = str(path / "exports")
    record = read_stored_skyrl_attempts(str(path))[1]["native-attempt"]
    if control:
        config = deepcopy(record.native.config)
        [source] = config["inputs"]["train_data"]
        staged = str(Path(source["local_path"]) / source["relative_path"])
        artifact = str(Path(source["uri"]) / source["relative_path"])
        model = config["inputs"]["model"]
        config["skyrl"]["data"]["train_data"] = [staged]
        config["skyrl"].setdefault("runtime", {}).update(
            input_artifacts={staged: [artifact, source["identity"]]},
            tokenizer_source={
                "uri": (model.get("tokenizer_uri") or model["uri"]).removeprefix("hf://"),
                "revision": model.get("tokenizer_revision"),
            },
        )
        write_attempt(export, record.model_copy(update={"config": config}))
    if case in {"lineage", "unknown-grandparent", "unknown-allocation"}:
        config = deepcopy(record.native.config)
        config["run"]["attempt_id"] = "ancestor"
        if case == "lineage":
            config["iris"]["allocation"]["gpus_per_node"] = 4
        if case == "unknown-allocation":
            config["iris"]["allocation"].pop("gpus_per_node")
        result = record.native.result.model_copy(
            update={
                "state": LaunchState.FAILED,
                "started_at": "2026-11-06T16:40:00+00:00",
                "finished_at": "2026-11-06T17:40:00+00:00",
            }
        )
        ancestor = AttemptRecord(
            run_id=record.run_id,
            attempt_id="ancestor",
            config=config,
            result=result,
            metrics_started_at=result.started_at,
            elapsed_excluding_eval_seconds=123,
        )
        if case == "unknown-grandparent":
            parent = CheckpointReference(export_root=str(path / "unavailable"), attempt_id="grandparent", step=1)
            ancestor = ancestor.model_copy(update={"resumed_step": 1, "parent": parent})
        write_attempt(export, ancestor)
        write_attempt(
            export,
            AttemptRecord(
                run_id=record.run_id,
                attempt_id=record.attempt_id,
                resumed_step=1,
                elapsed_excluding_eval_seconds=321,
                parent=CheckpointReference(export_root=export, attempt_id=ancestor.attempt_id, step=1),
            ),
        )
        metrics = read_skyrl_metrics(str(path))
        metrics[1]["attempt_id"] = ancestor.attempt_id
        if case == "lineage":
            for step, seconds in ((1, 1800), (2, 360), (4, 720)):
                metrics[step]["async/performance/cycle_seconds"] = seconds
            metrics[1][UPDATE_SECONDS_METRIC] = 100
            metrics[2].update({"reward/avg_raw_reward": 0.4, UPDATE_SECONDS_METRIC: 300, "timing/step": 310})
            metrics[3].update({"reward/avg_raw_reward": 0.0, "timing/step": 0.0})
            metrics[4]["reward/avg_raw_reward"] = 0.7
        write_metrics(path, metrics)
    if case == "unknown-accelerator":
        config = deepcopy(record.native.config)
        del config["iris"]["allocation"]["gpu_variant"]
        write_attempt(export, record.model_copy(update={"config": config}))
    if untracked:
        write_metrics(path, {})
        write_attempt(export, record.model_copy(update={"metrics_started_at": None}))
    if case == "missing-evaluation":
        replace_evaluations(path, [])
    if case == "composed":
        write_json(path / "exports/grader_reports/native-attempt/grader_report.json", grader_report())
        metrics = read_skyrl_metrics(str(path))
        metrics[1].update(
            {
                "timing/step_wall/policy_training": 9,
                "timing/step_wall/weight_sync": 3,
                "timing/step_wall/group_admission": 7,
            }
        )
        metrics[2].update({"timing/step_wall/policy_training": 11, "timing/step_wall/group_admission": 5})
        metrics[2]["eval/all/length_stop_fraction"] = 0.25
        write_metrics(path, metrics)
        metadata = RolloutMetadata(
            tokenizer_uri="hf://fixture", tokenizer_fingerprint="fixture", inference_backend="vllm"
        )
        write_attempt(export, record.model_copy(update={"rollout_metadata": metadata}))
        rollout = RolloutAttempt(
            attempt_id=record.attempt_id,
            rollout_id="pi-rollout",
            phase="train",
            group_id="training-group",
            repetition_index=0,
            retry_index=0,
            finished_at_ms=1,
            task_id="fixture-task",
            native_uid="fixture-uid",
            harness=PI_HARNESS,
            sampling_json="{}",
            stop_reason="stop",
            outcome=RolloutOutcome(status="graded", reward=1),
        )
        with closing(RolloutLog(run_records_root(export))) as rollouts:
            rollouts.write([RolloutRecord(rollout, ())], {})
    marina = FakeMarina(monkeypatch)
    result = _publish_cli(table, preset.name, path, "native-attempt")
    assert result.exit_code == 0, result.output
    row = marina.by_attempt("native-attempt")
    assert (row.optimizer_steps, row.elapsed_seconds, row.failed_facts) == (steps, elapsed, failed)
    assert row.status == ("failed" if failed else "succeeded")
    if failed:
        assert row.diagnostics.failure is None
    if control:
        assert record.index is not None
        assert row.is_control and row.preset_version == record.index.preset_version
    if case in {"lineage", "unknown-grandparent", "unknown-allocation"}:
        attempt = read_stored_skyrl_attempts(str(path))[1]["native-attempt"]
        assert lineage_gpu_hours(attempt, recorded_launch(attempt)) == gpu_hours
    if case == "lineage":
        assert row.elapsed_excluding_eval_seconds == 444
        assert row.compute is not None
        assert (row.compute.accelerator, row.compute.devices) == ("H100", 40)
        assert row.compute.reserved_gpu_hours == 40
        assert row.compute.training_gpu_hours == pytest.approx(321 * 40 / 3600)
        assert row.compute.step_gpu_hours == {2: 4, 4: 12}
        assert row.training_steps is not None
        assert [step.model_dump() for step in row.training_steps] == [
            {"step": 2, "reward": 0.4, "update_seconds": 300},
            {"step": 3, "reward": 0.0, "update_seconds": 0.0},
            {"step": 4, "reward": 0.7},
        ]
    if case == "unknown-accelerator":
        assert row.compute is None
    if case == "composed":
        assert (
            row.engine["vllm_version"] == "fixture-vllm" and row.grader_report.model_dump(mode="json") == grader_report()
        )
        assert any(point.step == 2 and point.truncated == 0.25 for point in row.evals)
        assert row.diagnostics.step_seconds == {"training": 10, "weight sync": 3, "waiting": 6}
        assert row.diagnostics.rollout_archive
        assert row.comparison_config["skyrl.trainer.max_steps"] == 2
        assert row.comparison_config["run.attempt_id"] == "<identity:run.attempt_id>"


def _publish_cli(table, preset, output, attempt, *options):
    return CliRunner().invoke(
        publication.command(table), ["--preset", preset, "--run-output", str(output), "--attempt", attempt, *options]
    )


def test_stored_evaluation_keeps_its_original_selection_and_comparability(preset_table, recorded_runs):
    preset = replace(snowball_model.SNOWBALL.by_name["learning-medium"], updates=2, measured=range(1, 3))
    table = preset_table(preset)
    built = runner.build_experiment(preset, table=table)
    source = recorded_runs(preset.name, "tests/eval-coverage", attempt_id="recorded", inputs=built.inputs)
    attempt = read_stored_skyrl_attempts(str(source))[1]["recorded"]
    baseline = publication.build_record(str(source), preset, table=table, attempt=attempt)
    newer = replace(
        preset,
        held_out_tasks="eval-lite@2026.11.24.99",
        evaluations=(replace(preset.evaluations[0], name="renamed_eval", every=preset.checkpoint_every),),
    )
    write_json(Path(recipe.selection_artifact(newer.held_out_tasks).path()) / "summary.json", selection_summary(40))
    row = publication.build_record(str(source), newer, table=preset_table(newer), attempt=attempt)
    assert row.status == "succeeded" and row.failed_facts == [], (row.failed_facts, row.evidence)
    native = recorded_launch(attempt)
    (selection,) = native.validation_data
    expected_source = f"{selection.identity}/{selection.relative_path}"
    assert row.evaluation_data_identity == baseline.evaluation_data_identity == expected_source
    assert {point.suite for point in row.evals} == {"eval_lite"}
    assert row.result_step == preset.updates

    def family_identity(summary):
        return next(
            point.comparability
            for point in summary.evals
            if point.step == summary.result_step and not point.benchmark and point.metric == "family_mean"
        )

    identity = family_identity(baseline)
    assert identity is not None and family_identity(row) == identity

    release = preset.held_out_tasks
    assert release is not None
    overlap = recorded_runs(
        preset.name,
        "tests/eval-overlap",
        attempt_id="overlap",
        inputs=built.inputs.model_copy(update={"allowed_eval_overlap": release}),
    )
    overlap_attempt = read_stored_skyrl_attempts(str(overlap))[1]["overlap"]
    overlap_row = publication.build_record(str(overlap), preset, table=table, attempt=overlap_attempt)
    assert overlap_row.status == "succeeded", overlap_row.evidence
    assert any(point.step == overlap_row.result_step for point in overlap_row.evals)
    assert all(point.comparability is None for point in overlap_row.evals)
    assert any(release in evidence for evidence in overlap_row.evidence)

    outputs = read_evaluations(native.export_root, attempt_id=attempt.attempt_id, evaluation="eval/")
    item = next(item for item in outputs if item.step == preset.updates)
    unanswered = item.answers[0].model_copy(update={"verification_status": "unavailable", "verifier_score": None})

    def score_identity(record=attempt):
        return family_identity(publication.build_record(str(source), preset, table=table, attempt=record))

    write_evaluations(native.export_root, [item.model_copy(update={"answers": [unanswered, *item.answers[1:]]})])
    assert score_identity() != identity
    write_evaluations(
        native.export_root,
        [
            item.model_copy(update={"strata": item.strata.model_copy(update={"family": "alternate-family"})})
            for item in outputs
            if item.task_id == outputs[0].task_id
        ],
    )
    grouped = score_identity()
    assert grouped != identity

    source_path = Path(selection.uri) / selection.relative_path
    samples = pq.read_table(source_path).to_pylist()
    task = json.loads(samples[0]["task_spec"])
    task.setdefault("labels", {})["comparison_fixture"] = "changed-content-with-same-id"
    samples[0]["task_spec"] = json.dumps(task)
    pq.write_table(pa.Table.from_pylist(samples), source_path)
    changed_tasks = score_identity()
    assert changed_tasks != grouped
    altered = deepcopy(attempt.native.config)
    altered["skyrl"]["generator"]["eval_sampling_params"]["temperature"] = 0.314
    assert score_identity(attempt.model_copy(update={"config": altered})) != changed_tasks


def test_running_publication_adds_checkpoint_measurements(recorded_runs, monkeypatch):
    table = snowball_model.SNOWBALL
    preset = table.by_name["learning-medium"]
    root = recorded_runs(
        preset.name, "tests/checkpoint-evals", attempt_id="live", coordinator="watcher", state="submitted"
    )
    marina = FakeMarina(monkeypatch)
    cache, published = {}, {}
    score_root = checkpoint_scores_path(str(root))
    native_run_id = read_stored_skyrl_attempts(str(root))[1]["live"].run_id
    endpoint = "https://iris.oa.dev/proxy/runner.watcher.hublot/"
    native_link = AttemptRecord(run_id=native_run_id, attempt_id="live", hublot_url=endpoint)
    write_attempt(str(root / "exports"), native_link)
    (root / "checkpoint-scores" / "live").mkdir(parents=True)
    write_json(root / "checkpoint-scores/live/0.json", dict(attempt_id="live", step=0, status="incomplete", scores={}))
    lite = tuple(MINI_LITE_EVALUATIONS)
    full = tuple(item.name for group in mini_evaluations("full") for item in group)
    measurements, excused = {}, {}
    monkeypatch.setattr(rl_mini_scoring, "ReadView", lambda path: SimpleNamespace(path=path, read_blob=lambda _: b"{}"))
    monkeypatch.setattr(rl_mini_scoring, "benchmark_scores", lambda reader, **_: measurements[reader.path])
    monkeypatch.setattr(rl_mini_scoring, "_excused_outages", lambda reader: excused.get(reader.path, 0))

    def receipt(step, *, final=False, outage=False, excused_outage=False, missing=False, temperature=0.6, partial=False):
        names = full if final and not partial else lite
        export = root / f"policy-{step}-{final}"
        export.mkdir()
        sample = {"temperature": temperature, "top_p": 0.95}
        write_json(export / "generation_config.json", sample)
        prefix = str(root / "eval-records")
        run_names = {}
        for index, name in enumerate(names):
            run_id = f"eval-{step}-{int(final)}-{index}"
            run_names[run_id] = name
            if missing and index == 0:
                continue
            failed = outage and index == 0
            expected, count = 5, 4 if failed else 5
            record = EvalRunRecord.model_validate(
                {
                    "run_id": run_id,
                    "group_id": f"eval-{step}",
                    "created_at": "2026-12-01T00:00:00Z",
                    "user": "test",
                    "version": MINI_VERSION,
                    "rl_attempt": {
                        "run_id": native_run_id,
                        "attempt_id": "live",
                        "step": step,
                        "sampling_defaults": sample,
                    },
                    "eval": {
                        "name": name,
                        "mechanism": "curated",
                        "curated": {
                            "datasets": [name],
                            "settings": {"source_rows": ["fixture:0"]},
                        },
                    },
                    "model": {"name": "fixture", "location": "s3://example/policy", "backend": "vllm"},
                    "hardware": {"platform": "cw", "accelerator": "H100", "region_or_cluster": None},
                    "status": "failed" if failed else "succeeded",
                    "error": "fixture outage" if failed else None,
                    "results_path": str(root / run_id),
                    "metrics": {name: {"accuracy": 0.01, "length_stop_fraction": 0.0}},
                    "jobs": {},
                    "log_tails": {},
                    "provenance": {"git_sha": "fixture", "launch_host": "fixture"},
                }
            )
            write_record(record, prefix)
            value = 0.25 if name in lite else 0.9
            measurements[record.results_path] = {
                name: SimpleNamespace(
                    protocol=SimpleNamespace(
                        primary_metric="accuracy",
                        trials=SimpleNamespace(count=expected),
                        metrics=(Metrics.ACCURACY,),
                        summary=SummaryKind.MEAN,
                    ),
                    metrics={"accuracy": value, "length_stop_fraction": 0.1},
                    coverage=TaskCoverage(n_scored=count, n_attempted=expected, errors={"infra_error": int(failed)}),
                    primary_trials={(name, str(trial), 0): (value, 1) for trial in range(count)},
                )
            }
            if failed and excused_outage:
                excused[record.results_path] = 1
        evaluation = ArtifactStep.adopt(
            f"eval-{step}-{final}",
            "fixture-dev",
            str(root / f"evaluation-{step}-{final}"),
            kind=EvaluationResult,
            read_only=True,
        )
        result = EvaluationResult(
            path=evaluation.path(),
            group_id="fixture",
            records_prefix=prefix,
            run_ids=tuple(run_names),
            results_paths=(),
            eval_names=run_names,
        )
        output = Path(evaluation.path())
        write_artifact_record(
            output,
            evaluation.name,
            evaluation.version,
            EvaluationResult,
            fingerprint=evaluation.fingerprint(),
            result=result.result_payload(),
        )
        StatusFile(str(output), "fixture").write_status(STATUS_SUCCESS)
        rl_mini_scoring.record_mini_receipt(
            score_root / "final" if final else score_root,
            dict(attempt_id="live", step=step, export_path=str(export)),
            [evaluation],
            monotonic(),
        )

    receipt(1, outage=True)
    publication.publish_running(str(root), preset, table, "watcher", None, published, cache)
    live_record = marina.by_attempt("live")
    assert live_record.hublot_url == endpoint
    first = live_record.evals
    assert any(point.step == 0 and point.value is None for point in first)
    partial = next(point for point in first if point.step == 1 and point.benchmark is None)
    assert (partial.value, partial.n_scored, partial.n_expected, partial.complete) == (None, 15, 16, False)
    failed = next(point for point in first if point.record == "eval-1-0-0")
    assert (failed.value, failed.complete, failed.truncated, failed.n_scored, failed.n_expected) == (
        0.25,
        False,
        0.1,
        4,
        5,
    )

    receipt(2, outage=True, excused_outage=True, temperature=0.8)
    receipt(3, missing=True)
    receipt(3, final=True)
    receipt(4, temperature=0.8)
    receipt(4, final=True, partial=True)
    unreadable = json.loads((root / "checkpoint-scores/live/3.json").read_text())["scores"][lite[0]]["record_path"]

    def read_one(path):
        if path == unreadable:
            raise OSError("temporary evaluation record read failure")
        return read_record(path)

    write_attempt(str(root / "exports"), native_link.model_copy(update={"hublot_url": None}))
    with monkeypatch.context() as reader:
        reader.setattr("experiments.post_training.rl_eval_points.read_record", read_one)
        publication.publish_running(str(root), preset, table, "watcher", None, published, cache)
    assert len(marina.history) == 2
    live_record = marina.by_attempt("live")
    assert live_record.hublot_url is None
    live = live_record.evals
    second = next(point for point in live if point.step == 2 and point.benchmark is None)
    native = json.loads((root / "checkpoint-scores/live/2.json").read_text())
    assert (second.value, second.complete) == (native["pooled_score"], True)
    fourth = next(point for point in live if point.step == 4 and point.panel is None and point.benchmark is None)
    assert fourth.complete and fourth.comparability != second.comparability
    assert json.loads((root / "checkpoint-scores/live/4.json").read_text())["settings_key"] == native["settings_key"]
    recovered = next(point for point in live if point.record == "eval-2-0-0")
    assert recovered.complete and recovered.comparability != failed.comparability
    assert (
        next(point for point in live if point.step == 3 and point.panel is None and point.benchmark is None).value
        is None
    )
    terminal = [point for point in live if point.panel == "final" and point.step == 3]
    *members, full_pool = terminal
    assert len(members) == 23 and {row.benchmark for row in members} == set(full)
    assert (full_pool.suite_name, full_pool.n_expected, full_pool.complete) == ("Full mini", 23, True)
    assert full_pool.value == pytest.approx((16 * 0.25 + 7 * 0.9) / 23)
    assert full_pool.value != json.loads((root / "checkpoint-scores/final/live/3.json").read_text())["pooled_score"]
    incomplete = next(point for point in live if point.panel == "final" and point.step == 4 and point.benchmark is None)
    assert (incomplete.suite_name, incomplete.n_expected, incomplete.n_scored, incomplete.complete) == (
        "Full mini",
        23,
        16,
        False,
    )

    monkeypatch.setattr(publication, "checkpoint_points", Mock(side_effect=OSError("temporary read failure")))
    publication.publish_running(str(root), preset, table, "watcher", None, published, cache)
    assert len(marina.history) == 2


def test_concurrent_issue_claims_keep_one_lineage_issue(tmp_path, monkeypatch):
    export_root = str(tmp_path / "exports")
    read_attempts = publication.read_attempts
    barrier = Barrier(2, timeout=10)
    thread = local()

    def read_with_race(path, *, view=None):
        attempts = read_attempts(path, view=view)
        if view is not None and not getattr(thread, "read", False):
            thread.read = True
            barrier.wait()
        return attempts

    monkeypatch.setattr(publication, "read_attempts", read_with_race)

    def claim(issue):
        try:
            return publication.assign_issue(export_root, "same-run", f"attempt-{issue}", issue)
        except publication.IssueConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(claim, (73, 74)))
    [winner] = [claim for claim in claims if claim is not None]
    assert {attempt.issue for attempt in read_attempts(export_root).values()} == {winner}


def test_nightly_retries_publication_and_refills_deficit(
    recorded_runs, monkeypatch, tmp_path, subtests, cache_native_compositions
):
    table = snowball_model.SNOWBALL
    preset = table.by_name["speed-short"]
    state_dir = tmp_path / "pending"
    state_dir.mkdir()
    pending = state_dir / f"snowball-{preset.name}.json"
    for run in ("old-1", "old-2"):
        recorded_runs(preset.name, run, control=True)
    marina = FakeMarina(monkeypatch, initial=rl_index.list_attempts())
    launcher = FakeLauncher(monkeypatch, table=table)
    description = "--control-handoff=notes"

    def launch_with_description(argv, *, check):
        return launcher.run([*argv, "--description", description], check=check)

    monkeypatch.setattr(nightly.subprocess, "run", launch_with_description)

    submissions = iter((("first", "3"), ("refill", "2")))

    def observe_submit(job, request):
        expected = next(submissions, None)
        assert expected is not None, "Unexpected coordinator submission"
        batch, count = expected
        coordinator = ["python", "-m", snowball_model.__name__, "--preset", preset.name]
        cohort = ["--control", batch, "--replicates", count, "--version", recipe.RUN_ARTIFACT_VERSION, "--run"]
        tracking = ["--tracking-category", JobCategory.CI_TESTING.value, "--description", description]
        assert request["entrypoint"].command == coordinator + cohort + tracking
        assert request["description"] == description
        assert not pending.exists()

    iris = FakeIris(monkeypatch, on_submit=observe_submit)

    def tick(batch):
        return nightly_tick(monkeypatch, state_dir, batch, f"snowball/{preset.name}")

    assert tick("first") == 0
    handoff = publication.ControlSubmission.model_validate_json(pending.read_text())
    assert launcher.requests == {(preset.name, "first"): 3} and len(handoff.outputs) == 3
    root = str(iris.set_job(handoff.job, JobState.RUNNING))

    def write(output, attempt, state, **receipt):
        name = Path(output).parent.relative_to(tmp_path).as_posix()
        return recorded_runs(
            preset.name, name, control=True, coordinator=root, attempt_id=attempt, state=state, receipt=receipt
        )

    accepted, lost, _ = handoff.outputs
    write(accepted, "accepted", "submitted")
    assert tick("running") == 0
    assert marina.by_attempt("accepted").status == "running" and len(launcher.requests) == 1
    iris.set_job(root, JobState.FAILED)
    write(accepted, "accepted", "succeeded")
    write(lost, "preempted", "failed", **{"result.iris_job_state": "worker_failed"})
    marina.fail_once.add("accepted")
    assert tick("publication-error") == 1
    assert publication.ControlSubmission.model_validate_json(pending.read_text()) == handoff
    assert marina.by_attempt("preempted").status == "failed" and len(launcher.requests) == 1
    # Iris has pruned the child job. The terminal receipt still reconciles, and
    # the unresolved failure makes the nightly red while the cohort refills.
    assert tick("refill") == 1
    assert marina.by_attempt("accepted").status == "succeeded"
    assert launcher.requests == {(preset.name, "first"): 3, (preset.name, "refill"): 2}
    refill = publication.ControlSubmission.model_validate_json(pending.read_text())
    assert refill.job != root
    pending.unlink()
    assert tick("lost-reply") == 0
    assert len(launcher.requests) == 2

    with subtests.test(mode="scheduled"):
        clock = Mock()
        clock.now.side_effect = [datetime(2026, 12, day, tzinfo=UTC) for day in (1, 2)]
        monkeypatch.setattr(nightly, "datetime", clock)
        launcher = FakeLauncher(monkeypatch)
        iris.set_job(refill.job, JobState.SUCCEEDED)
        mochi_job = "/runner/checkpoints-mochi-rl-controls-speed-medium-incomplete-coordinator"
        iris.set_job(mochi_job, JobState.FAILED)
        iris.set_job(mochi_job + "/training", JobState.WORKER_FAILED, tasks={TaskState.PREEMPTED: 1})
        output = recorded_runs(
            "speed-medium",
            "mochi-incomplete",
            table=MOCHI,
            control=True,
            coordinator=mochi_job,
            attempt_id="mochi-attempt",
            state="failed",
            receipt={"result.iris_job_state": "worker_failed"},
        )
        mochi_pending = state_dir / "mochi-speed-medium.json"
        mochi_pending.write_text(publication.ControlSubmission(job=mochi_job, outputs=(str(output),)).model_dump_json())
        selectors = "snowball/speed-short mochi"
        assert nightly_tick(monkeypatch, state_dir, "dec-1", selectors, nightly=True) == 0
        assert launcher.requests == {("speed-short", "dec-1"): 2, ("learning-medium", "dec-1"): 1}
        health = marina.control_health["mochi", "learning-medium"]
        assert health["nightly_at"] == datetime(2026, 12, 1, tzinfo=UTC)
        assert health["nightly_result"] == "submitted" and health["version"]
        assert marina.by_attempt("mochi-attempt").status == "failed" and not mochi_pending.exists()
        launcher.requests.clear()
        assert nightly_tick(monkeypatch, state_dir, "dec-2", selectors, nightly=True) == 0
        assert launcher.requests == {("speed-short", "dec-2"): 2, ("speed-medium", "dec-2"): 1}
        launcher.requests.clear()
        assert nightly_tick(monkeypatch, state_dir, "manual", selectors) == 0
        assert launcher.requests == {
            ("speed-short", "manual"): 2,
            ("speed-medium", "manual"): 5,
            ("learning-medium", "manual"): 5,
        }


def test_nightly_distinguishes_interruptions_and_failures(
    recorded_runs, monkeypatch, tmp_path, subtests, cache_native_compositions
):
    scenarios = (
        ("preempted-task", JobState.WORKER_FAILED, {TaskState.PREEMPTED: 1}, "", 0),
        ("deleted-pod", JobState.WORKER_FAILED, {}, POD_DELETED_TERMINAL_REASON, 0),
        ("unknown-worker-failure", JobState.WORKER_FAILED, {}, "", 1),
        ("worker-crash", JobState.FAILED, {TaskState.FAILED: 1}, "", 1),
        ("failed-and-preempted", JobState.WORKER_FAILED, {TaskState.FAILED: 1, TaskState.PREEMPTED: 1}, "", 1),
        ("killed-after-preparing", JobState.KILLED, {}, "", 1),
        ("unschedulable", JobState.UNSCHEDULABLE, None, "", 1),
        ("succeeded-without-receipt", JobState.SUCCEEDED, None, "", 1),
        ("lost-before-preparing", None, None, "", 1),
    )
    for scenario, state, tasks, reason, expected in scenarios:
        with subtests.test(scenario=scenario), monkeypatch.context() as patch:
            directory = tmp_path / scenario
            directory.mkdir()
            marina, iris = FakeMarina(patch), FakeIris(patch)
            FakeLauncher(patch)
            root = f"/runner/checkpoints-snowball-rl-controls-speed-medium-{scenario}-coordinator"
            output = tmp_path / scenario / recipe.RUN_ARTIFACT_VERSION
            if tasks is not None:
                output = recorded_runs(
                    "speed-medium",
                    scenario,
                    state="submitted" if state == JobState.KILLED else "failed",
                    control=True,
                    coordinator=root,
                    receipt={"result.iris_job_state": None if state == JobState.KILLED else state},
                )
                iris.set_job(
                    root + "/training",
                    state,
                    tasks=tasks,
                    terminal_reason=reason,
                    preemptions=int(scenario == "unknown-worker-failure"),
                )
            if state is not None:
                iris.set_job(root, state if tasks is None or state == JobState.KILLED else JobState.FAILED)
            pending = directory / "snowball-speed-medium.json"
            pending.write_text(publication.ControlSubmission(job=root, outputs=(str(output),)).model_dump_json())
            assert nightly_tick(patch, directory, "reconcile", "snowball/learning-medium") == expected
            assert not pending.exists()
            assert len(marina.rows) == int(tasks is not None)


@pytest.mark.parametrize(
    "merged, permission, selection, error",
    [
        (False, "admin", "mochi", "merged pull request"),
        (True, "read", "mochi", "write permission"),
        (True, "write", "mochi snowball/data-medium", "snowball/data-medium"),
        (True, "write", "mochi <unknown>", "&lt;unknown&gt;"),
        (True, "write", "", "at least one model"),
        (True, "write", None, None),
        (True, "write", "mochi snowball/learning-medium", None),
        (True, "admin", "snowball/speed-medium mochi/learning-medium", None),
    ],
)
def test_control_comment_checks_repository_access_and_dispatches_main(
    monkeypatch, tmp_path, merged, permission, selection, error
):
    event = tmp_path / "comment.json"
    body = "can we run /rl-controls mochi?" if selection is None else f"/rl-controls {selection}".strip()
    write_json(
        event, {"issue": {"number": 14, "pull_request": {}}, "comment": {"body": body, "user": {"login": "contributor"}}}
    )
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/marin")
    calls = []
    pull = "repos/example/marin/pulls/14"
    access = "repos/example/marin/collaborators/contributor/permission"
    comments = "repos/example/marin/issues/14/comments"

    def github(command, **options):
        calls.append((command, options.get("input")))
        if pull in command:
            return json.dumps({"merged": merged}).encode()
        if access in command:
            return json.dumps({"permission": permission}).encode()
        return b'{"html_url":"https://github.com/example/marin/actions/runs/145"}'

    monkeypatch.setattr(nightly.subprocess, "check_output", github)
    monkeypatch.setattr("sys.argv", ["nightly", "--comment-event", str(event), "271"])
    assert nightly.main() == 0
    if selection is None:
        assert calls == []
    elif error:
        *checks, (reply, _) = calls
        assert [command[-1] for command, _ in checks] == ([pull, access] if merged else [pull])
        assert comments in reply
        assert reply[-1].startswith("body=🤖 <code>") and error in reply[-1]
        assert len(reply[-1].splitlines()) == 1
    else:
        (pull_request, _), (permissions, _), (dispatch, payload), (reply, _) = calls
        assert pull_request[-1] == pull and permissions[-1] == access
        assert "repos/example/marin/actions/workflows/271/dispatches" in dispatch
        assert json.loads(payload) == {"ref": "main", "inputs": {"controls": "true", "presets": selection}}
        assert comments in reply
        assert reply[-1] == "body=🤖 [RL control run](https://github.com/example/marin/actions/runs/145)"


def test_publication_qualifies_terminal_evidence(recorded_runs, monkeypatch, tmp_path, subtests):
    table = snowball_model.SNOWBALL
    preset = table.by_name["speed-medium"]
    write_controls(recorded_runs, preset.name)
    control_rows = rl_index.list_attempts()
    marina = FakeMarina(monkeypatch)
    root = tmp_path / "report"

    def save_report(attempt):
        report = gate.GateReport(
            preset=preset.name,
            verdict=Verdict.FAIL,
            effect=None,
            reason="control guard failed",
            run=gate.RunMetadata(preset_name=preset.name, replicates=1, attempt_ids=(attempt,)),
            control=gate.ControlMetadata(version="1234abcd", attempts=()),
            invariants=(),
            comparisons=(),
            gaps=(),
        )
        write_artifact_record(root, "report", gate.GATE_REVISION, gate.GateReport, result=report.result_payload())

    for case in (
        "stale-gate",
        "guard-fail",
        "storage-fault",
        "invalid-provenance",
        "missing-receipt",
        "issue-conflict",
        "interrupted-without-report",
    ):
        with subtests.test(case=case), monkeypatch.context() as patch:
            marina.rows.clear()
            fields = {"result.provenance": None} if case == "invalid-provenance" else {}
            path = recorded_runs(preset.name, f"tests/{case}", attempt_id=case, receipt=fields)
            save_report("different-attempt" if case == "stale-gate" else case)
            gate_path = root
            if case == "invalid-provenance":
                for control in control_rows:
                    marina.publish(control, None)
                result = CliRunner().invoke(
                    gate.command(table), ["--preset", preset.name, "--candidate", f"tests/{case}"]
                )
                assert "no recorded source provenance" in result.output, result.output
                gate_path = Path(json.loads(result.stdout.splitlines()[-1])["report"]).parent
                marina.rows.clear()
            if case == "missing-receipt":
                (path / "terminal.json").unlink()
                (path / "resolved-launch.yaml").unlink()
                shutil.rmtree(run_records_root(str(path / "exports")))
            if case == "storage-fault":
                filesystem = type(url_to_fs(str(root))[0])
                exists = filesystem.exists

                def read_with_fault(self, key, exists=exists, **kwargs):
                    if str(key) == str(root / RECORD_FILENAME):
                        raise OSError("Gate storage unavailable")
                    return exists(self, key, **kwargs)

                patch.setattr(filesystem, "exists", read_with_fault)
            if case == "issue-conflict":
                accepted = _publish_cli(
                    table, preset.name, path, case, "--tracking-gh-issue", "marin-community/marin#73"
                )
                assert accepted.exit_code == 0, accepted.output
                refused = _publish_cli(table, preset.name, path, case, "--tracking-gh-issue", "74")
                assert refused.exit_code == 1, refused.output
                attempt = publication.read_attempt(str(path / "exports"), case)
                assert attempt is not None and attempt.issue == 73
                assert marina.by_attempt(case).issue == 73
                continue
            interrupted = case == "interrupted-without-report"
            if interrupted:
                gate_path = tmp_path / "unwritten-report"
            outcome = publication.publish_runs(
                [str(path)], preset, table=table, gate_path=str(gate_path), interrupted=interrupted
            )
            if case in {"stale-gate", "storage-fault", "missing-receipt"}:
                assert outcome.unserved_records and not marina.rows
            else:
                assert not outcome.unserved_records
                row = marina.by_attempt(case)
                if interrupted:
                    assert row.status == "failed" and row.failed_facts == ["required_gate_report"]
                    continue
                assert row.status == "succeeded" and row.failed_facts == []
                assert row.gate_result.verdict == ("invalid" if case == "invalid-provenance" else "fail")


@pytest.mark.integration
@pytest.mark.timeout(180)
def test_snowball_publication_updates_attempts_and_publishes_controls(rl_progress_client, recorded_runs, monkeypatch):
    client, request = rl_progress_client
    table = snowball_model.SNOWBALL
    preset = table.by_name["speed-medium"]
    outputs = [str(path) for path in write_controls(recorded_runs, preset.name, cohort_run_id="nightly-batch")]
    unavailable = True

    def lost_response(origin, method, path, **kwargs):
        nonlocal unavailable
        response = request(origin, method, path, **kwargs)
        if method == "POST" and path.endswith("/api/runs") and unavailable:
            unavailable = False
            raise RuntimeError("Response unavailable after insert")
        return response

    monkeypatch.setattr("marina.client.marina_request", lost_response)

    def publish():
        return publication.publish_runs(outputs, preset, table=table, service_url="http://localhost")

    assert len(publish().unserved_records) == 1
    assert not publish().unserved_records
    rows = client.get(f"/a/{APPLET_ID}/api/runs").json()["runs"]
    assert len(rows) == gate.CONTROL_COUNT
    assert len({row["native_run_id"] for row in rows}) == gate.CONTROL_COUNT
    assert {row["run_id"] for row in rows} == {"nightly-batch"}

    def wrong_identity(origin, method, path, **kwargs):
        response = request(origin, method, path, **kwargs)
        return response | {"attempt_id": "wrong"} if method == "POST" else response

    monkeypatch.setattr("marina.client.marina_request", wrong_identity)
    assert len(publish().unserved_records) == gate.CONTROL_COUNT
    monkeypatch.setattr("marina.client.marina_request", request)
    monkeypatch.setattr(rl_index, "list_attempts", read_progress_index)
    index = read_stored_skyrl_attempts(outputs[0])[1]["control-r0"].index
    controls = gate.select_controls(index, service_url="http://localhost")
    assert {attempt.attempt_id for attempt in controls.attempts} == {row["attempt_id"] for row in rows}


@pytest.mark.parametrize(
    ("state", "error", "code", "reason"),
    [
        ("worker_failed", "Task preempted", None, "preempted"),
        ("failed", "Exit code 137: OOM killed (container exceeded memory limit)", 137, "out of memory"),
        ("failed", "Task deadline exceeded", 137, "timeout"),
        ("failed", "ValueError: preemption budget must be positive", 1, "crash"),
        ("failed", "", 139, "crash"),
        ("worker_failed", "Worker unreachable: task timed out", None, "infrastructure"),
        ("killed", "Exit code 137: OOM killed (container exceeded memory limit)", 137, "cancelled"),
        ("failed", "", 137, "unknown"),
    ],
)
def test_publication_classifies_recorded_terminal_evidence(state, error, code, reason):
    assert publication._failure_reason(state, error, code) == reason


def test_terminal_storage_reuses_its_cached_listing(tmp_path):
    root = f"memory://tracker-fixture/{tmp_path.as_posix().strip('/')}/run"
    fs, path = url_to_fs(root)
    try:
        fs.pipe(f"{path}/checkpoint/tensor", b"x" * 31)
        fs.pipe(f"{path}/rollouts/table", b"x" * 23)
        fs.pipe(f"{path}-another/tensor", b"x" * 100)
        assert publication._storage_bytes(root, "final") == 54
        fs.rm(f"{path}/checkpoint/tensor")
        assert publication._storage_bytes(root, "final") == 54
        assert publication._storage_bytes(root, "retry") == 23
    finally:
        fs.rm(path, recursive=True)
        fs.rm(f"{path}-another", recursive=True)
