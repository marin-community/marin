# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.run_records import (
    read_evaluations,
    write_evaluations,
)
from finestore.rl.strata import (
    SelectionTaskRow,
)
from finestore.schema import arrow_schema
from marin.execution.lazy import ArtifactStep, run
from marin.rl import skyrl as skyrl_api
from marin.rl.skyrl import ArtifactHfModel, SkyRLRun
from skyrlrecipe.model_staging import DEFAULT_TOKENIZER_REVISION, model_metadata_relative_path
from taskcompendium.identity import canonical_sha256

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training import task_sets
from experiments.post_training.rl_measurements import (
    RUN_INPUTS_FILENAME,
    run_inputs,
)
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    compare,
    comparisons,
    controls,
    edit_receipt,
    fake_s3_checkpoint,
    write_hf_export,
    write_metrics,
)
from experiments.post_training.skyrl_test_support import read_skyrl_metrics
from experiments.post_training.task_curation.selection import (
    TASK_MANIFEST_FILENAME,
)

pytestmark = RL_TEST_MARKS


@pytest.mark.parametrize("preset_name", ["speed-short", "learning-medium"])
def test_compare_classifies_candidate_variants(
    recorded_runs,
    preset_table,
    monkeypatch,
    tmp_path,
    cache_native_compositions,
    subtests,
    preset_name,
):
    preset = snowball_model.SNOWBALL.by_name[preset_name]
    members = controls(recorded_runs, preset_name)

    def candidate(name, *, verdict="pass", effect="no change", reason="", **options):
        path = recorded_runs(preset_name, f"users/test/{name}", **options)
        assert_verdict(name, verdict, effect, reason)
        return path

    def assert_verdict(name, verdict="pass", effect="no change", reason=""):
        report = compare(preset_name, "--candidate", f"users/test/{name}")
        assert report["verdict"] == verdict, report
        if reason:
            assert reason in report["reason"], report
        else:
            assert report["effect"] == effect, report
        return report

    root = candidate("current-generation")
    prefix = "eval/all/outcome/" if preset_name == "learning-medium" else "eval/eval_lite/all/outcome/"
    metrics = read_skyrl_metrics(str(root))
    metrics[preset.updates].update({prefix + "graded": 19, prefix + "unavailable": 1})
    write_metrics(root, metrics)
    report = assert_verdict("current-generation", "fail")
    assert any(row["name"] == "eval_lite/grader_error_fraction" and not row["holds"] for row in report["invariants"])
    if preset_name == "speed-short":
        _assert_staged_model_and_draft(recorded_runs, members, assert_verdict)
        return

    edits = (
        ("unbound-data", "config.skyrl.data.train_data", ["/unbound/train.parquet"], "skyrl.data.train_data"),
        (
            "allocation",
            "config.iris.allocation.num_nodes",
            preset.recipe.layout.workload.plan.num_nodes + 1,
            "iris.allocation.num_nodes",
        ),
        ("protocol", "config.skyrl.generator.eval_sampling_params.temperature", 0.5, "evaluation protocol"),
        ("seed", "config.skyrl.trainer.seed", None, "malformed recorded configuration"),
    )
    for name, key, value, reason in edits:
        with subtests.test(case=name):
            candidate(name, verdict="invalid", reason=reason, receipt={key: value})
    candidate("baseline")
    candidate("improves", score=0.8, effect="improves")
    candidate("trade-off", score=0.65, completed_at="2026-11-06T23:40:00+00:00", effect="trade-off")
    omitted = recorded_runs(preset_name, "users/test/omitted-default")
    with edit_receipt(omitted) as receipt:
        receipt["config"]["skyrl"]["generator"].pop("chat_template_kwargs")
    assert_verdict("omitted-default", "invalid", reason="skyrl.generator.chat_template_kwargs")

    source = recorded_runs(preset_name, "users/test/new-groups")
    export = str(source / "exports")
    rows = read_evaluations(export, attempt_id="recorded-attempt", evaluation="eval/")
    for step in (0, preset.updates):
        row = next(row for row in rows if row.step == step)
        write_evaluations(export, [row.model_copy(update={"strata": row.strata.model_copy(update={"family": "other"})})])
        assert_verdict("new-groups", "invalid", reason="scoring groups differ")
        write_evaluations(export, [row])
    with edit_receipt(source) as receipt:
        receipt["result"]["model"] = None
    write_evaluations(
        export,
        [
            row.model_copy(
                update={
                    "answers": [answer.model_copy(update={"error_treatment": "passthrough"}) for answer in row.answers]
                }
            )
            for row in rows
        ],
    )
    report = assert_verdict("new-groups", "fail")
    assert any(row["name"] == "eval_lite/task_coverage" and not row["holds"] for row in report["invariants"])

    options = replace(preset, recipe=replace(preset.recipe, layout=replace(preset.recipe.layout, priority="production")))
    candidate("priority", inputs=run_inputs(preset_name, preset=options), table=preset_table(options))
    preset_table(preset)
    baseline = assert_verdict("baseline")
    promoted = replace(
        preset,
        recipe=replace(
            preset.recipe,
            config=preset.recipe.config.with_settings(("trainer.policy.optimizer_config.weight_decay=0.1",)),
        ),
    )
    preset_table(promoted)
    changed = assert_verdict("baseline", "invalid", reason="weight_decay")
    assert changed["report"] != baseline["report"]
    preset_table(preset)
    _assert_panel_identity(recorded_runs, monkeypatch)
    controls(recorded_runs, preset_name, score=0.5)
    candidate("zero-spread", verdict="invalid", reason="variation is zero")


def _assert_staged_model_and_draft(recorded_runs, members, assert_verdict):
    def stage(path, *, wrong_tokenizer=False, wrong_mirror=False):
        with edit_receipt(path) as receipt:
            launch = receipt["config"]
            model = launch["inputs"]["model"]
            stage_root = Path("/tmp/skyrl-worker")
            model_path = stage_root / model_metadata_relative_path(model["uri"], model["identity"])
            revision = "different" if wrong_tokenizer else model["tokenizer_revision"] or DEFAULT_TOKENIZER_REVISION
            tokenizer_path = stage_root / model_metadata_relative_path(model["tokenizer_uri"], revision)
            for role in ("policy", "ref"):
                launch["skyrl"]["trainer"][role]["model"].update(
                    path=str(model_path),
                    tokenizer_path=str(tokenizer_path),
                    tokenizer_revision=None,
                )
            draft = launch["skyrl"]["generator"]["speculative_decoding"]["model"]
            commit = draft["source_identity"]
            uri, identity = "s3://test-bucket/draft-mirror", "sha256:" + "f" * 64
            launch["inputs"]["hugging_face_models"] = [
                {
                    "model_id": draft["source_uri"].removeprefix("hf://"),
                    "revision": commit,
                    "resolved_revision": "a" * 40 if wrong_mirror else commit,
                    "uri": uri,
                    "identity": identity,
                }
            ]
            draft.update(source_uri=uri, source_identity=identity)

    for path in members:
        stage(path)
    for case, flags, reason in (
        ("staged", {}, ""),
        ("wrong-tokenizer", {"wrong_tokenizer": True}, "skyrl.trainer.policy.model.tokenizer_path"),
        ("wrong-mirror", {"wrong_mirror": True}, "skyrl.generator.speculative_decoding.model"),
    ):
        stage(recorded_runs("speed-short", f"users/test/{case}", speed=102), **flags)
        assert_verdict(case, "invalid" if reason else "pass", reason=reason)


def _assert_panel_identity(recorded_runs, monkeypatch):
    preset, name = "learning-medium", "users/test/task-content"
    source = recorded_runs(preset, name)
    descriptor = json.loads((source / "terminal.json").read_text())["config"]["inputs"]["validation_data"][0]
    pool = Path(descriptor["uri"])
    original = pool / descriptor["relative_path"]
    rows = pq.read_table(original).to_pylist()
    pq.write_table(pa.Table.from_pylist(rows[::-1]), original)
    measured, read_control = {}, gate._control_measurements

    def baseline(preset, cohort, member, attempt):
        if member.path not in measured:
            measured[member.path] = read_control(preset, cohort, member, attempt)
        return measured[member.path]

    with monkeypatch.context() as context:
        context.setattr(gate, "_control_measurements", baseline)
        assert compare(preset, "--candidate", name)["verdict"] == "pass"
        task = json.loads(rows[0]["task_spec"])
        task["context"]["events"][0]["content"] = "Return dog."
        summary = json.loads((pool / "summary.json").read_text())["selection_strata"]
        for filename in {descriptor["relative_path"], *summary["task_files"], *summary["active_files"]}:
            path = pool / filename
            contents = pq.read_table(path).to_pylist()
            next(row for row in contents if json.loads(row["task_spec"])["id"] == task["id"])["task_spec"] = json.dumps(
                task
            )
            pq.write_table(pa.Table.from_pylist(contents), path)
        path = pool / TASK_MANIFEST_FILENAME
        annotations = pq.read_table(path).to_pylist()
        next(row for row in annotations if row["task_id"] == task["id"])["task_digest"] = canonical_sha256(task)
        pq.write_table(pa.Table.from_pylist(annotations, schema=arrow_schema(SelectionTaskRow)), path)
        recorded_runs(preset, name + "-edited")
        report = compare(preset, "--candidate", name + "-edited")
        assert report["verdict"] == "invalid" and "TaskSpec content differs" in report["reason"], report


@pytest.mark.parametrize("preset_name", ["learning-medium", "data-medium"])
def test_python_run_saves_typed_inputs_for_comparison(
    preset_table, recorded_runs, selection, tmp_path, monkeypatch, preset_name
):
    preset = snowball_model.SNOWBALL.by_name[preset_name]
    gain_key = "eval_lite/family_mean/gain_per_gpu_hour"
    model = tmp_path / "model"
    model.mkdir()
    model_uri = f"s3://marin-test/models/{tmp_path.name}"

    fake_s3_checkpoint(monkeypatch, model_uri, model)
    model_step = replace(preset.model.step, adopt_source=model_uri)
    preset = replace(
        preset,
        model=replace(preset.model, step=model_step),
        guards=snowball_model.SNOWBALL.by_name["learning-medium"].guards,
    )
    preset_table(preset)
    controls(recorded_runs, preset_name)
    tasks = selection if preset_name == "data-medium" else None
    settings = ("trainer.policy.optimizer_config.lr=2.0e-6",) if tasks is None else ()
    step = ArtifactStep.adopt(
        "tests/noncanonical-initializer",
        "2026.11.17",
        model_uri,
        kind=model_step.artifact_type,
        config={"tokenizer_uri": "tests/own-tokenizer"},
    )
    initializer = ArtifactHfModel(step, "tests/own-tokenizer", "own-tokenizer-revision") if preset.accepts_init else None
    if initializer is not None:
        inputs = run_inputs(preset.name, preset=preset, init=recipe.stored_initializer(initializer, preset=preset))
        with monkeypatch.context() as planning:
            planning.setattr(skyrl_api, "discover_hf_checkpoints", lambda _: pytest.fail("read unbuilt HF export"))
            assert gate.compose_preset(preset, inputs)["inputs"]["model"]["uri"].endswith("/<terminal-hf-export>")
    write_hf_export(model / "selected-hf")
    built = snowball.build_experiment(
        preset,
        settings=settings,
        tasks=tasks,
        init=initializer,
        requirements=("policy/raw_grad_norm<=10",),
        table=snowball_model.SNOWBALL,
    )
    source = recorded_runs(
        preset.name,
        built.runs[0].name,
        fingerprint=built.runs[0].fingerprint(),
        inputs=built.inputs,
        receipt={"result.started_at": "2026-11-06T17:40:00+00:00"},
        attempt_started_at="2026-11-06T18:40:00+00:00",
    )
    staged = source.with_name("native-staging")
    source.rename(staged)
    (staged / RUN_INPUTS_FILENAME).unlink()

    def native(config, *, forward_env=()):
        shutil.copytree(staged, source, dirs_exist_ok=True)
        return SkyRLRun.raw_load(str(source))

    monkeypatch.setattr(snowball, "run_skyrl", native)
    monkeypatch.setattr(sys, "argv", ["unrelated-command", "--preset", "train-long", "--require", "unrelated"])
    run(*built.runs)
    if initializer is not None:
        write_hf_export(model / "newer-hf")
    if tasks is not None:
        name = tasks.name.rsplit("/", 1)[-1]
        (task_sets.TASK_SETS_DIRECTORY / f"{name}.lock.json").unlink()
    report = compare(preset_name, "--candidate", built.runs[0].name)
    assert report["verdict"] == "pass", report
    assert report["run"]["attempt_ids"] == ["recorded-attempt"]
    assert comparisons(report)[gain_key]["run"] == pytest.approx(0.005)
    if tasks is None:
        assert {"inputs.model.uri", "skyrl.trainer.policy.optimizer_config.lr"} <= set(report["run"]["config_changes"])
