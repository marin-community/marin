# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import fcntl
import json
import math
import re
import shutil
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from finestore.rl.rl_progress import (
    ComparisonRole,
)
from finestore.rl.run_records import (
    read_evaluations,
    write_evaluations,
)
from finestore.rl.strata import (
    MembershipState,
    SelectionDefinition,
    SelectionTaskRow,
    read_selection_manifest,
)
from finestore.schema import arrow_schema
from marin.execution.lazy import ArtifactStep, materialized_config, run
from marin.rl.skyrl import SkyRLRun, run_skyrl_cpu
from marin.rl.skyrl_records import RecordedLaunch
from scipy.stats import t
from taskcompendium.identity import canonical_sha256

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import rl_measurements as measurements
from experiments.post_training import rl_scoring as scoring
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.rl_measurements import (
    run_inputs,
)
from experiments.post_training.rl_tests.fixtures import (
    KL,
    RL_TEST_MARKS,
    cohort_from_fixtures,
    compare,
    controls,
    edit_metrics,
    edit_receipt,
    evaluation_task_rows,
    pin_fixture_manifest,
    write_metrics,
    write_receipt,
)
from experiments.post_training.rl_tests.fixtures import answer as _answer
from experiments.post_training.rl_tests.fixtures import write_json as _json
from experiments.post_training.skyrl_test_support import read_skyrl_metrics
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TASK_MANIFEST_FILENAME,
)

pytestmark = RL_TEST_MARKS


def test_compare_rebuilds_a_draft_opt_out_against_drafted_controls(recorded_runs):
    preset = "speed-short"
    controls(recorded_runs, preset)
    recorded_runs(
        preset, "users/test/plain-decoding", speed=102, inputs=measurements.RunInputs(preset_name=preset, draft="none")
    )
    report = compare(preset, "--candidate", "users/test/plain-decoding")
    assert report["verdict"] == "pass", report
    assert any(key.startswith("skyrl.generator.speculative_decoding") for key in report["run"]["config_changes"])


def test_extra_requirements_cannot_widen_existing_guards(recorded_runs):
    preset = snowball_model.SNOWBALL.by_name["speed-medium"]
    key = "policy/raw_grad_norm"
    for index, root in enumerate(controls(recorded_runs, preset.name)):
        edit_metrics(root, lambda row, i=index: row.update({key: 100 + i}))
    names = ("users/test/requirements-r0", "users/test/requirements-r1")
    roots = [
        recorded_runs(preset.name, name, speed=108, metrics={key: value})
        for name, value in zip(names, (0, 0.01), strict=True)
    ]
    candidates = tuple(
        ArtifactStep.adopt(name, recipe.RUN_ARTIFACT_VERSION, str(root), kind=SkyRLRun)
        for name, root in zip(names, roots, strict=True)
    )
    inputs = run_inputs(
        preset.name,
        preset=preset,
        requirements=(f"{key}<=control", f"{key}<=control", f"{key}<=0", "speed/update_seconds<=control"),
    )

    def gate_for_candidates():
        return gate.gate_step(
            preset,
            candidates,
            inputs=inputs,
            cohort=cohort_from_fixtures(roots[0]),
            group_name="users/test/requirements",
        )

    def required_outcomes(report):
        return [fact.holds for fact in report.invariants if fact.name == "require/" + key]

    report = run(gate_for_candidates())[0]
    assert report.verdict == "fail" and report.effect == "regression"
    speed_guard = next(row for row in report.comparisons if row.metric == "speed/update_seconds")
    assert speed_guard.passes is False
    assert speed_guard.tolerance == pytest.approx(t.ppf(1 - 0.025 / 2, 4) * math.sqrt(2.5) * math.sqrt(0.7))
    requirement = report.rows(ComparisonRole.REQUIREMENT)
    assert len(requirement) == 1 and requirement[0].passes
    assert requirement[0].tolerance == pytest.approx(t.ppf(0.975, 4) * math.sqrt(2.5) * math.sqrt(0.7))
    assert required_outcomes(report) == [True, False]
    edit_metrics(roots[1], lambda row: row.update({key: 0.0}))
    updated = run(gate_for_candidates())[0]
    assert updated.path != report.path and required_outcomes(updated) == [True, True]

    other = cohort_from_fixtures(roots[0]).attempts[1]
    with edit_receipt(Path(other.path)) as receipt:
        receipt["config"]["skyrl"]["trainer"]["policy"]["optimizer_config"]["lr"] *= 2
    stale = run(gate_for_candidates())[0]
    assert stale.path != updated.path
    assert stale.verdict == "invalid" and "stored control config version" in stale.reason


@pytest.mark.parametrize("preset_name", ["speed-long", "speed-short"])
def test_measurements_use_selected_tokens_and_check_training_health(recorded_runs, preset_table, subtests, preset_name):
    preset = snowball_model.SNOWBALL.by_name[preset_name]
    if preset_name == "speed-long":
        preset = replace(preset, updates=3, measured=range(2, 4))
    preset_table(preset)
    root = recorded_runs(preset.name, "users/test/measurements")
    if preset_name == "speed-short":
        export = str(root / "exports")
        rows = read_evaluations(export, attempt_id="recorded-attempt", evaluation="eval/")

        def facts():
            return {fact.name: fact.holds for fact in measurements.read_measurements(str(root), preset).invariants}

        def changed(row, **fields):
            return row.model_copy(update={"answers": [answer.model_copy(update=fields) for answer in row.answers]})

        held_out = read_evaluations(export, attempt_id="recorded-attempt", evaluation="eval/eval_lite/")[0]
        write_evaluations(export, [changed(held_out, error_treatment="passthrough")])
        with edit_receipt(root) as receipt:
            launch = receipt["config"]
            source = launch["inputs"]["evaluation_data"]["eval_lite"][0]
            for callback in launch["skyrl"]["trainer"]["callbacks"]:
                if named := callback.get("additional_evaluations", {}).get("eval_lite"):
                    named["data_files"] = [str(Path(source["local_path"]) / source["relative_path"])]
        launch["skyrl"]["generator"]["eval_n_samples_per_prompt"] = 7
        protocol = measurements.evaluation_protocol(
            RecordedLaunch.from_document(launch, attempt="recorded-attempt"), "eval_lite"
        )
        assert (protocol["n_samples_per_prompt"], protocol["sampling_params"]["max_generate_length"]) == (1, 8192)
        assert not facts()["eval_lite/task_coverage"] and facts()["eval_lite/grader_error_fraction"]
        write_evaluations(export, [changed(rows[0], response_token_count=4095)])
        assert not facts()["fixed_reply_tokens"]
        write_evaluations(export, [changed(row, response_token_count=None) for row in rows])
        metrics = read_skyrl_metrics(str(root))
        tokens = 4096 * sum(len(row.answers) for row in rows)
        for delta in (-1, 0):
            metrics[0].update({"eval/all/response_tokens_max": 4096, "eval/all/response_tokens": tokens + delta})
            write_metrics(root, metrics)
            assert facts()["fixed_reply_tokens"] == (delta == 0)
        return
    metrics = read_skyrl_metrics(str(root))
    prefix = KL.rsplit("/", 1)[0]
    for step, admission, kl, count in ((1, 1e9, 1e9, 1000), (2, 5, 0.5, 1), (3, 9, 0, 9)):
        metrics[step].update(
            {
                "timing/step_wall/group_admission": admission,
                "timing/step_wall/policy_training": 2,
                "timing/step_wall/checkpoint_work": 900,
                "timing/step_wall/evaluation": 700,
                KL: kl,
                prefix + "/selected_tokens": count,
                prefix + "/finite_fraction": 1,
                "policy/mismatch/pooled/kl_k3": 0,
            }
        )
    for label, field, value, kl, bad in (
        ("weighted", None, None, 0.05, None),
        ("empty", prefix + "/selected_tokens", 0, None, None),
        ("nonfinite-kl", prefix + "/finite_fraction", 0, None, None),
        ("no-pooling", KL, 0.2, 0.2, None),
        ("loss", "loss/total", float("nan"), 0.05, "finite_losses_and_gradients"),
        ("policy-loss", "policy/policy_loss", float("nan"), 0.05, "finite_losses_and_gradients"),
        ("unavailable-and-overlap", "outcome-union", None, 0.05, "grader_error_fraction"),
        ("missing-counter", "missing-graded", None, 0.05, "grader_error_fraction"),
        ("updates", "missing-step", None, 0.5, "planned_updates"),
    ):
        with subtests.test(label=label):
            measured = deepcopy(metrics)
            if field == "missing-step":
                measured.pop(3)
            elif field == "outcome-union":
                for row in measured.values():
                    row.update(
                        {
                            "generate/outcome/graded": 99,
                            "generate/outcome/unavailable": 1,
                            "generate/outcome/rollout_failure": 1,
                        }
                    )
            elif field == "missing-graded":
                measured[3].pop("generate/outcome/graded")
            elif field:
                for step in (2, 3):
                    measured[step][field] = value
            write_metrics(root, measured)
            result = measurements.read_measurements(str(root), preset)
            if bad:
                assert not next(fact.holds for fact in result.invariants if fact.name == bad)
            else:
                assert result.values["speed/update_seconds"] == 9
                assert result.values.get(KL) == (None if kl is None else pytest.approx(kl))


def test_eval_lite_scores_join_permuted_answers_and_aggregate_tasks(tmp_path, recorded_runs):
    answers = [
        _answer("bounded", 2, low=1, high=5)
        | {"score": 0.8, "output_response": "first\u2028second\u2029third\u0085fourth"},
        _answer("bounded", None, status="error", error="TimeoutError"),
        _answer("mixed", 0),
        _answer("mixed", 1),
        _answer("stem", 0),
        _answer("stem", 0.8) | {"error_treatment": "passthrough"},
        _answer("general", 1),
        {key: value for key, value in _answer("general", 1).items() if key != "verification"},
        _answer("coding", 0.8),
        _answer("coding", 0.4),
        _answer("agents", 1),
        _answer("agents", 1),
    ]
    normalized = [0.25, None, 0, 1, 0, 0.8, 1, None, 0.8, 0.4, 1, 1]
    families = {
        "mixed": ("structural", "format", "hard"),
        "bounded": ("structural", "format", "learnable"),
        "stem": ("stem", "scientific_reasoning", "hard"),
        "general": ("general", "general", "easy"),
        "coding": ("competitive_coding", "coding", "learnable"),
        "agents": ("agents", "agents", "easy"),
    }
    root = recorded_runs("learning-medium", "users/test/score-order")
    native = json.loads((root / "terminal.json").read_text())
    launch = native["config"]
    launch["skyrl"]["generator"]["eval_n_samples_per_prompt"] = 2
    source = launch["inputs"]["validation_data"][0]
    base = json.loads(pq.read_table(Path(source["uri"]) / source["relative_path"])["task_spec"][0].as_py())
    selection = tmp_path / "selection"
    specs = {task_id: {**base, "id": task_id} for task_id in families}
    manifest = [
        SelectionTaskRow(
            task_id=task_id,
            task_digest=canonical_sha256(specs[task_id]),
            family=family,
            aai_category=category,
            difficulty=difficulty,
            agentic=False,
            state=MembershipState.ACTIVE,
        )
        for task_id, (family, category, difficulty) in families.items()
    ]

    retired = {**base, "id": "retained-inactive"}
    manifest.append(
        SelectionTaskRow(task_id=retired["id"], task_digest=canonical_sha256(retired), state=MembershipState.RETIRED)
    )
    selection.mkdir()
    validation = pa.table({"task_spec": [json.dumps(specs[key]) for key in families]})
    for filename in (FULL_VALIDATION_FILENAME, "validation.parquet"):
        pq.write_table(validation, selection / filename)
    pq.write_table(
        pa.Table.from_pylist([row.model_dump(mode="json") for row in manifest], schema=arrow_schema(SelectionTaskRow)),
        selection / TASK_MANIFEST_FILENAME,
    )
    pq.write_table(
        pa.table({"task_spec": [json.dumps(task) for task in (*specs.values(), retired)]}), selection / "pool.parquet"
    )
    definition = SelectionDefinition(
        name="permuted", version="2026.11.17.1", sampling="all", task_files=("pool.parquet",)
    )
    _json(selection / "summary.json", {"selection_strata": definition.model_dump(mode="json")})
    strata = read_selection_manifest(str(selection))
    launch["artifacts"]["export_root"] = str(tmp_path / "configured-export")
    source.update(uri=str(selection), relative_path=FULL_VALIDATION_FILENAME)
    write_receipt(tmp_path, native)
    evaluation = snowball_model.EVALUATIONS["eval_lite_100"]
    export, attempt_id = launch["artifacts"]["export_root"], launch["run"]["attempt_id"]
    task_rows = [
        row
        for step in (-1, 25)
        for row in evaluation_task_rows(
            answers, attempt_id=attempt_id, step=step, evaluation="eval/", selection=strata, normalized=normalized
        )
    ]
    write_evaluations(
        export,
        [
            *task_rows,
            *(
                row.model_copy(
                    update={
                        "attempt_id": "other-attempt",
                        "answers": [answer.model_copy(update={"verifier_score": 0.0}) for answer in row.answers],
                    }
                )
                for row in task_rows
            ),
        ],
    )
    current = measurements.read_answers(evaluation, str(tmp_path))
    assert set(current["task_id"].to_pylist()) == set(specs)
    statistics = scoring.score_answers(current.filter(pc.equal(current["step"], 25)))
    expected = {
        "mean": 109 / 180,
        "family_mean": 0.595,
        "mixed_fraction": 1 / 6,
        "all_right_fraction": 1 / 3,
        "all_wrong_fraction": 0.5,
        "scored_fraction": 0.75,
        "scored": 9,
        "attempted": 12,
        "aai_category/format/mean": 0.375,
        "difficulty/hard/mean": 0.25,
        "aai_weighted_mean": 0.72,
        "aai_category_weight_coverage": 1,
        "aai_category/scientific_reasoning/weight": 0.2,
        "aai_category/coding/weight": 0.2,
        "aai_category/general/weight": 0.3,
        "aai_category/agents/weight": 0.3,
    }
    assert {key: statistics["eval_lite_100/" + key] for key in expected} == pytest.approx(expected)
    unavailable = current.set_column(
        current.schema.get_field_index("scored"),
        "scored",
        pa.array([row["scored"] and row["task_id"] != "stem" for row in current.to_pylist()]),
    ).filter(pc.equal(current["step"], 25))
    assert "eval_lite_100/aai_weighted_mean" not in scoring.score_answers(unavailable)


@pytest.mark.timeout(15)
@pytest.mark.parametrize("exit_early", [False, True], ids=["timeout", "nonzero-exit"])
def test_native_failure_stops_build_child(tmp_path, exit_early):
    lock = tmp_path / "build.lock"
    lock.touch()
    worker = Path(__file__).with_name("native_build_child.py")
    deadline = monotonic() + 6
    command = [sys.executable, "-I", str(worker), "exit" if exit_early else "wait", str(lock)]
    if exit_early:
        result = run_skyrl_cpu(command, timeout=2, stream_stderr=True)
        assert result.returncode == 7
        assert "build child ready" in result.stderr
    else:
        with pytest.raises(subprocess.TimeoutExpired, match="timed out after 2") as error:
            run_skyrl_cpu(command, timeout=2)
        assert b"build child ready" in error.value.stderr
    with lock.open("r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
    assert monotonic() < deadline, "native failure waited for the build child to finish"


@pytest.mark.parametrize(
    "case, expected",
    [
        ("redacted-timeout", "[REDACTED]"),
        ("invalid-json", "returned invalid JSON"),
        ("wrong-shape", "expected 1 configuration objects"),
        ("prepare-timeout", "Prepare SkyRL CPU environment"),
    ],
)
def test_native_composition_reports_failure(monkeypatch, case, expected):
    def prepare(timeout, **_):
        if case == "prepare-timeout":
            raise subprocess.TimeoutExpired("prepare", timeout)
        return sys.executable

    def compose(command, *, timeout):
        Path(command[command.index("--progress-file") + 1]).write_text("Compose document 1/1")
        if case == "redacted-timeout":
            raise subprocess.TimeoutExpired("compose", timeout, stderr="sk\x1b-fixture-abcdefghijklmnopqrstuvwxyz")
        return subprocess.CompletedProcess([], 0, "{" if case == "invalid-json" else "[null]", "")

    monkeypatch.setattr(gate, "prepare_skyrl_cpu_python", prepare)
    monkeypatch.setattr(gate, "run_skyrl_cpu", compose)
    with pytest.raises(gate.InvalidComparison, match=re.escape(expected)) as failure:
        gate.compose_configs(["launch.yaml"])
    assert "fixture-abcdefghijklmnopqrstuvwxyz" not in str(failure.value)
    if case == "redacted-timeout":
        assert "Compose document 1/1" in str(failure.value)
        assert "120" in str(failure.value)


def test_reused_native_composer_matches_fresh_process(selection, native_composer, monkeypatch, tmp_path):
    paths = []
    for name in ("speed-short", "learning-medium"):
        preset = snowball_model.SNOWBALL.by_name[name]
        (step,) = snowball.build_experiment(preset, table=snowball_model.SNOWBALL).runs
        path = tmp_path / f"{name}.yaml"
        path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)
        paths.append(str(path))
    monkeypatch.setattr(gate, "run_skyrl_cpu", native_composer.run_skyrl_cpu)
    gate.compose_configs(paths[:1])
    monkeypatch.setenv("SKYRL_RUN_ID", "reused-composer-fixture")

    reused = gate.compose_configs(paths, validate_driver=True)
    monkeypatch.setattr(gate, "run_skyrl_cpu", run_skyrl_cpu)
    assert gate.compose_configs(paths, validate_driver=True) == reused


@pytest.mark.timeout(15)
def test_streaming_launcher_can_cancel_its_job_on_interrupt(tmp_path):
    marker = tmp_path / "cancellation"
    worker = Path(__file__).with_name("native_build_child.py")
    with pytest.raises(KeyboardInterrupt):
        run_skyrl_cpu([sys.executable, "-I", str(worker), "interrupt", str(marker)], stream_stderr=True)
    assert marker.read_text() == "cancelled"


def test_task_set_content_hash_is_order_independent_and_checked(recorded_runs):
    preset = "learning-medium"
    controls(recorded_runs, preset)
    source = recorded_runs(preset, "users/test/task-content")
    receipt = json.loads((source / "terminal.json").read_text())
    descriptor = receipt["config"]["inputs"]["validation_data"][0]
    original = Path(descriptor["uri"]) / descriptor["relative_path"]
    rows = pq.read_table(original).to_pylist()
    inactive = json.loads(rows[0]["task_spec"])
    inactive["id"] = "retained-inactive"
    panel_root = original.parent
    pool_filename = "retained_pool.parquet"
    manifest_path = panel_root / TASK_MANIFEST_FILENAME
    annotations = pq.read_table(manifest_path).to_pylist()
    summary_path = panel_root / "summary.json"
    summary = json.loads(summary_path.read_text())
    pool = pq.read_table(panel_root / summary["selection_strata"]["task_files"][0]).to_pylist()
    annotations.append(
        SelectionTaskRow(
            task_id=inactive["id"],
            task_digest=canonical_sha256(inactive),
            state=MembershipState.RETIRED,
        ).model_dump(mode="json")
    )
    pq.write_table(pa.Table.from_pylist(annotations, schema=arrow_schema(SelectionTaskRow)), manifest_path)
    pin_fixture_manifest(panel_root.parent.name, panel_root)
    pq.write_table(pa.Table.from_pylist([*pool, {"task_spec": json.dumps(inactive)}]), panel_root / pool_filename)
    summary["selection_strata"]["task_files"] = [pool_filename]
    summary_path.write_text(json.dumps(summary))
    evaluation = snowball_model.SNOWBALL.by_name[preset].evaluations[0]
    answers = measurements.read_answers(evaluation, str(source))
    task_ids = set(answers["task_id"].to_pylist())
    assert task_ids == {json.loads(row["task_spec"])["id"] for row in rows}
    assert inactive["id"] not in task_ids
    pq.write_table(pa.Table.from_pylist(list(reversed(rows))), original)
    report = compare(preset, "--candidate", "users/test/task-content")
    assert report["verdict"] == "pass", report
    changed = recorded_runs(preset, "users/test/task-content-edited")
    with edit_receipt(changed) as receipt:
        descriptor = receipt["config"]["inputs"]["validation_data"][0]
        copied = changed / "task-set-copy"
        shutil.copytree(descriptor["uri"], copied)
        descriptor["uri"] = str(copied)
        receipt["config"]["skyrl"]["data"]["val_data"] = [dict(descriptor)]
        path = copied / descriptor["relative_path"]
        rows = pq.read_table(path).to_pylist()
        task = json.loads(rows[0]["task_spec"])
        task["context"]["events"][0]["content"] = "Return dog."
        rows[0]["task_spec"] = json.dumps(task)
        pq.write_table(pa.Table.from_pylist(rows), path)
        annotations = pq.read_table(copied / TASK_MANIFEST_FILENAME).to_pylist()
        for annotation in annotations:
            if annotation["task_id"] == task["id"]:
                annotation["task_digest"] = canonical_sha256(task)
        pq.write_table(
            pa.Table.from_pylist(annotations, schema=arrow_schema(SelectionTaskRow)), copied / TASK_MANIFEST_FILENAME
        )
        for filename in {pool_filename, *summary["selection_strata"]["active_files"]}:
            pool = pq.read_table(copied / filename).to_pylist()
            for row in pool:
                if json.loads(row["task_spec"])["id"] == task["id"]:
                    row["task_spec"] = json.dumps(task)
            pq.write_table(pa.Table.from_pylist(pool), copied / filename)
    report = compare(preset, "--candidate", "users/test/task-content-edited")
    assert report["verdict"] == "invalid" and "TaskSpec content differs" in report["reason"], report
