# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
import re
import shutil
import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import click
import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from botocore.exceptions import NoCredentialsError
from click.testing import CliRunner
from finestore.rl.run_records import (
    AttemptRecord,
    LaunchResult,
    RunIndexIdentity,
    read_attempt,
    write_attempt,
)
from iris.resources.state import JobState
from marin.execution.artifact import Artifact
from marin.execution.lazy import OUT, ArtifactStep, apply, materialized_config, run
from marin.rl import skyrl as skyrl_api
from marin.rl.cli import RUN_INDEX_ENV
from marin.rl.skyrl import ArtifactHfModel
from marin.training.training import LevanterCheckpoint
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import Provenance

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training import task_sets
from experiments.post_training.mochi_rl import MOCHI
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    SELECTION_IDENTITY,
    append_metrics,
    cohort_from_fixtures,
    controls,
    fake_iris,
    fake_publication,
    fake_s3,
    fake_s3_checkpoint,
    printed_status,
    write_published_artifact,
)
from experiments.post_training.rl_tests.fixtures import write_json as _json
from experiments.post_training.skyrl_test_support import read_skyrl_metrics, run_native_test, selection_summary
from experiments.post_training.snowball_sft import OPENTHOUGHTS_32K_4NODE
from experiments.post_training.task_curation.selection import FULL_VALIDATION_FILENAME, VALIDATION_FILENAME
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME

pytestmark = RL_TEST_MARKS


def test_preset_table_rejects_duplicate_names():
    table = snowball_model.SNOWBALL
    with pytest.raises(ValueError, match="Duplicate preset name 'eval-short'"):
        replace(table, presets=(*table.presets, table.by_name["eval-short"]))


def test_preset_config_composes_from_s3_with_only_coreweave_credentials(
    selection, cache_native_compositions, tmp_path, monkeypatch, capsys
):
    # The gate rebuilds main's preset in a `_preset-config` subprocess, which reads
    # task-selection summaries from CoreWeave S3 with only CW_KEY_* credentials.
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ENDPOINT_URL",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "FSSPEC_S3",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("CW_KEY_ID", "cw-key")
    monkeypatch.setenv("CW_KEY_SECRET", "cw-secret")
    monkeypatch.setattr(fsspec.config, "conf", {"s3": {"skip_instance_cache": True}})
    bucket = "marin-test"
    monkeypatch.setattr(recipe, "SELECTION_ROOT", f"s3://{bucket}/{recipe.SELECTION_PREFIX}")

    def open_object(filesystem, path, mode="rb", **kwargs):
        if (filesystem.key, filesystem.secret) != ("cw-key", "cw-secret"):
            raise NoCredentialsError()
        return (tmp_path / path.removeprefix("s3://").removeprefix(f"{bucket}/")).open(mode)

    monkeypatch.setattr("s3fs.S3FileSystem._open", open_object)

    assert snowball.main(snowball_model.SNOWBALL, argv=["_preset-config", "speed-medium"]) == 0
    launch = json.loads(capsys.readouterr().out)
    assert launch["run"]["id"]


@pytest.mark.parametrize("explicit_version", [False, True])
def test_launch_resolves_locked_task_set(selection, explicit_version):
    name, version = SELECTION_IDENTITY.split("@")
    lock = task_sets.TASK_SETS_DIRECTORY / f"{name}.lock.json"
    panel = StoragePath(selection.path())
    manifest = str(panel / task_sets.SELECTION_MANIFEST_FILENAME)
    pq.write_table(pa.table({"task_id": ["fixture"], "task_digest": ["0" * 64]}), manifest)
    locked_version = "2026.12.08.1" if explicit_version else version
    definition = {"kind": "selection"}
    _json(lock.parent / f"{name}.json", definition)
    digest = task_sets.canonical_sha256(definition)
    fields = dict(definition, version=locked_version, definition_sha256=digest)
    _json(lock, {**fields, "content_sha256": task_sets.content_sha256(panel)})
    reference = SELECTION_IDENTITY if explicit_version else name
    args = ["--preset", "data-medium", "--version", recipe.RUN_ARTIFACT_VERSION, "--tasks", reference, "--plan"]
    result = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(args)), args)
    assert result.exit_code == 0, (result.output, result.exception)
    status = printed_status(result.stdout)
    assert status["inputs"]["train_data"][0].partition(":")[0].endswith(f"/{name}@{version}")
    if not explicit_version:
        pq.write_table(pa.table({"task_id": ["fixture"], "task_digest": ["1" * 64]}), manifest)
        for stored_lock in (None, fields):
            if stored_lock is not None:
                _json(lock, stored_lock)
            result = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(args)), args)
            assert result.exit_code == 4 and f"{name}@{version} in storage differs from its lock" in result.output


@pytest.mark.parametrize(
    ("name", "message"), [("bfcl_parity", "has kind harbor_cohort"), ("eval-lite", "has kind eval_lite")]
)
def test_launch_refuses_non_training_task_sets(selection, name, message):
    lock = Path(task_sets.__file__).with_name(f"{name}.lock.json")
    (task_sets.TASK_SETS_DIRECTORY / lock.name).write_bytes(lock.read_bytes())
    args = ["--preset", "data-medium", "--version", recipe.RUN_ARTIFACT_VERSION, "--tasks", name, "--plan"]
    result = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(args)), args)
    assert result.exit_code == 4, (result.output, result.exception)
    assert f"{name} {message}" in result.output


def test_launch_refuses_explicit_task_set_version_without_a_lock(selection):
    args = [
        "--preset",
        "data-medium",
        "--version",
        recipe.RUN_ARTIFACT_VERSION,
        "--tasks",
        "unlocked@2026.12.08.1",
        "--plan",
    ]
    result = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(args)), args)
    assert result.exit_code == 4
    assert "unlocked has no lock in experiments/post_training/task_sets" in result.output

    missing = [*args[:-2], "unlocked", "--plan"]
    refusal = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(missing)), missing)
    assert "unlocked has no lock in experiments/post_training/task_sets" in refusal.output


def test_launch_refuses_stale_task_set_definitions(selection):
    name = SELECTION_IDENTITY.partition("@")[0]
    locks = task_sets.TASK_SETS_DIRECTORY
    _json(locks / f"{name}.json", {"kind": "selection"})
    args = ["--preset", "data-medium", "--version", recipe.RUN_ARTIFACT_VERSION, "--tasks", SELECTION_IDENTITY, "--plan"]
    refusal = CliRunner().invoke(snowball.command(snowball_model.SNOWBALL, argv=tuple(args)), args)
    assert refusal.exit_code == 4, (refusal.output, refusal.exception)
    assert f"Run `lock {name}`" in refusal.output
    # Presets resolve their defaults through the same reader when their module is imported.
    path = locks / "eval-lite.json"
    _json(path, {**json.loads(path.read_text()), "seed": 0})
    with pytest.raises(ValueError, match="Run `lock eval-lite`"):
        task_sets.task_set_ref("eval-lite", "eval_lite")


def test_snowball_plans_generation_and_training_launches(selection, tmp_path, monkeypatch):
    launch_paths = {}

    def collect_plan(paths, **_):
        # A status command discards the composed configs. Validate the emitted launches in one native process.
        planned, _nominal = paths
        shutil.copyfile(planned, launch_path)
        return [{}, {}]

    table = snowball_model.SNOWBALL
    name, version = "tests/evaluation-init", "2026.11.17"
    initializer = f"{name}@{version}"
    write_published_artifact(tmp_path, name, version, Artifact, source=str(tmp_path / name / version))
    for preset_name in ("speed-short", "eval-short", "train-long"):
        preset = table.by_name[preset_name]
        arguments = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION]
        if preset.tasks_input == "required":
            arguments += ["--tasks", SELECTION_IDENTITY]
        if preset.name == "eval-short":
            arguments += ["--init", initializer]
        launch_path = tmp_path / f"{preset.name}.yaml"
        launch_paths[preset.name] = str(launch_path)
        with monkeypatch.context() as capture:
            capture.setattr(gate, "compose_configs", collect_plan)
            result = CliRunner().invoke(snowball.command(table, argv=tuple(arguments)), arguments)
        assert result.exit_code == 0, (preset.name, result.output, result.exception)
        status = printed_status(result.stdout.partition("\nStepSpec(")[0])
        if preset.name == "eval-short":
            assert status["inputs"]["model"].partition(":")[0] == initializer
            assert status["updates"] == 0 and status["guards"] == []
        elif preset.name == "speed-short":
            invalid = [*arguments, "--init", initializer]
            result = CliRunner().invoke(snowball.command(table, argv=tuple(invalid)), invalid)
            assert result.exit_code == 4, result.output

    composed = gate.compose_configs(list(launch_paths.values()), validate_driver=True)
    configs = dict(zip(launch_paths, composed, strict=True))
    for name in ("speed-short", "eval-short"):
        assert configs[name]["runtime"]["entrypoint"] == "skyrl_train.entrypoints.main_generate"

    # Published train-long controls can contain retired defaults.
    planned = configs["train-long"]
    recorded = deepcopy(planned)
    recorded["skyrl"]["data"].update(task_cache_dir="~/.cache/marinskyrl/tasks", terminal_bench_data=[])
    del recorded["skyrl"]["environment"]["task_sessions"]["agent_harnesses"]
    del recorded["skyrl"]["trajectory_runner"]["max_concurrent_training_machine_tasks"]
    assert gate.config_version(recorded) == gate.config_version(planned)


def test_snowball_held_out_evaluations_use_full_eval_lite(selection, tmp_path):
    table = snowball_model.SNOWBALL
    speed = table.by_name["speed-short"]
    learning = table.by_name["learning-medium"]
    paths = []
    for preset in (speed, learning):
        (step,) = snowball.build_experiment(preset, table=table).runs
        path = tmp_path / f"{preset.name}.yaml"
        path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)
        paths.append(str(path))

    speed_config, learning_config = gate.compose_configs(paths)
    for preset, sources in (
        (speed, speed_config["inputs"]["evaluation_data"]["eval_lite"]),
        (learning, learning_config["inputs"]["validation_data"]),
    ):
        (source,) = sources
        held_out = recipe.selection_artifact(preset.held_out_tasks)
        assert (source["uri"], source["relative_path"]) == (held_out.path(), FULL_VALIDATION_FILENAME)

    # Best-checkpoint selection consumes evaluation metrics before the export callback runs.
    callbacks = [row["type"] for row in learning_config["skyrl"]["trainer"]["callbacks"]]
    evaluation = callbacks.index("evaluation")
    assert evaluation < callbacks.index("best_checkpoint") < callbacks.index("hf_model_save")


@pytest.mark.parametrize(("mode", "exit_code"), [("--plan", 0), ("--run", 4)])
def test_insufficient_controls_restates_the_exact_base_version(recorded_runs, mode, exit_code, monkeypatch):
    table = snowball_model.SNOWBALL
    expected_version = "missing-base-version"
    monkeypatch.setattr(snowball, "_base_preset", lambda *_: ("commit-one", expected_version))

    preset = table.by_name["learning-medium"]
    args = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, mode]
    result = CliRunner().invoke(
        snowball.command(table, argv=tuple(args), entry_module="experiments.post_training.snowball_rl"), args
    )
    assert result.exit_code == exit_code, (result.output, result.exception)
    if mode == "--plan":
        status = printed_status(result.stdout.partition("\nStepSpec(")[0])
        assert len(status["runs"]) == 1
        assert status["preset_version"]
    else:
        assert f"at base version {expected_version}: 0/5 completed main controls" in result.output


@pytest.mark.parametrize(
    ("mode", "recipe_settings", "override", "reason"),
    [
        (
            "--plan",
            ("trainer.policy_mini_batch_size=2", "generator.n_samples_per_prompt=8"),
            "trainer.train_batch_size=2",
            "lcm_dp_size=8",
        ),
        (
            "--run",
            ("trainer.policy_mini_batch_size=2", "generator.n_samples_per_prompt=8"),
            "trainer.train_batch_size=2",
            "lcm_dp_size=8",
        ),
    ],
    ids=["plan-batch-size", "run-batch-size"],
)
def test_launcher_refuses_invalid_driver_settings(
    selection, preset_table, monkeypatch, capsys, mode, recipe_settings, override, reason
):
    client, _ = fake_iris(monkeypatch, "invalid-driver-config")
    if mode == "--run":
        monkeypatch.setenv("WANDB_API_KEY", "test-only-mocked-submission")
    else:
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
    preset = snowball_model.SNOWBALL.by_name["train-long"]
    config = preset.recipe.config.with_settings(recipe_settings)
    table = preset_table(replace(preset, recipe=replace(preset.recipe, config=config)))

    exit_code = snowball.main(
        table,
        argv=["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, mode, "--set", override],
        entry_module="experiments.post_training.snowball_rl",
    )

    output = capsys.readouterr().out
    client.submit.assert_not_called()
    assert exit_code == 4, output
    result = json.loads(output)
    assert result["verdict"] == "invalid"
    assert reason in result["reason"]


@pytest.mark.parametrize(
    ("num_workers", "static_preferences", "exit_code"),
    [(5, False, 4), (4, False, 0), (5, True, 0)],
    ids=["overbooked", "fits", "static-preferences"],
)
def test_plan_checks_pinned_workers_against_driver_cpu_request(
    selection, preset_table, monkeypatch, num_workers, static_preferences, exit_code
):
    client, _ = fake_iris(monkeypatch, "rollout-worker-capacity")
    preset = snowball_model.SNOWBALL.by_name["train-long"]
    settings = (
        f"trajectory_runner.rollout_workers.num_workers={num_workers}",
        "trajectory_runner.rollout_workers.cpus_per_worker=8",
    )
    if static_preferences:
        settings += (
            "environment.env_class=preference_pair",
            "trainer.evaluation_runner=training",
            "generator.weight_sync_transport=broadcast",
            "trainer.rollout_buffer.max_staleness_steps=0",
        )
    layout = replace(preset.recipe.layout, host_cpu=32)
    if static_preferences:
        layout = replace(
            layout,
            workload=replace(
                layout.workload, plan=replace(layout.workload.plan, colocate_all=True, num_inference_engines=4)
            ),
        )
    config = preset.recipe.config.with_settings(settings)
    table = preset_table(replace(preset, recipe=replace(preset.recipe, layout=layout, config=config)))

    arguments = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, "--plan"]
    result = CliRunner().invoke(snowball.command(table, argv=tuple(arguments)), arguments)

    assert result.exit_code == exit_code, (result.output, result.exception)
    client.submit.assert_not_called()


def test_training_initializer_resolves_after_artifact_build(selection, tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))

    def export_model(output):
        destination = Path(output) / "hf"
        destination.mkdir(parents=True)
        for name in ("config.json", "tokenizer_config.json"):
            (destination / name).write_text("{}")
        return Artifact(path=output)

    producer = apply("tests/computed-init", export_model, version="2026.11.17", output=OUT)
    own_model = ArtifactHfModel(producer)
    train = snowball_model.SNOWBALL.by_name["train-long"]
    init = OPENTHOUGHTS_32K_4NODE.model()
    [sft_run] = snowball.build_experiment(train, init=init, table=snowball_model.SNOWBALL).runs
    sft_run.lower()
    assert init.step in sft_run.deps
    config = yaml.safe_load(materialized_config(sft_run, str(tmp_path)).launch_config_yaml)
    assert config["inputs"]["model"]["uri"] == f"{init.step.path(str(tmp_path))}/hf/step-9"

    dev_sft = replace(OPENTHOUGHTS_32K_4NODE, recipe=replace(OPENTHOUGHTS_32K_4NODE.recipe, version="dev"))
    with pytest.raises(click.BadParameter, match="the initializer requires an immutable artifact version"):
        snowball.build_experiment(train, init=dev_sft.model(), table=snowball_model.SNOWBALL)

    def reject_export_read(*args, **kwargs):
        raise AssertionError("planning read an unbuilt export")

    with monkeypatch.context() as planning:
        planning.setattr(skyrl_api, "discover_hf_checkpoints", reject_export_read)
        planned = snowball.build_experiment(train, init=own_model, table=snowball_model.SNOWBALL)
        assert producer in planned.runs[0].deps
        planned.runs[0].lower()
        cloud_model = replace(own_model, step=replace(producer, override_path="s3://fixture-models/computed-init"))
        assert (
            snowball.main(
                snowball_model.SNOWBALL,
                argv=["--preset", train.name, "--version", recipe.RUN_ARTIFACT_VERSION],
                init=cloud_model,
            )
            == 0
        )
    assert not Path(producer.path()).exists()
    run(producer)
    document = yaml.safe_load(materialized_config(planned.runs[0], str(tmp_path)).launch_config_yaml)
    assert document["inputs"]["model"]["uri"] == str(Path(producer.path()) / "hf")
    assert document["inputs"]["model"]["tokenizer_uri"] is None
    assert document["inputs"]["model"]["tokenizer_revision"] is None
    best = next(row for row in document["skyrl"]["trainer"]["callbacks"] if row["type"] == "best_checkpoint")
    assert best["initial_model_uri"] == document["inputs"]["model"]["uri"]


def test_shortened_training_preserves_final_evaluation_and_resolves_prompt_budget(selection, tmp_path):
    table = snowball_model.SNOWBALL
    (step,) = snowball.build_experiment(
        table.by_name["train-long"],
        settings=("trainer.max_steps=2", "context_budget.request_window_tokens=32768"),
        table=table,
    ).runs
    path = tmp_path / "launch.yaml"
    path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)
    (config,) = gate.compose_configs([str(path)])
    trainer = config["skyrl"]["trainer"]
    assert next(row for row in trainer["callbacks"] if row["type"] == "evaluation")["eval_on_train_end"] is True
    assert trainer["max_prompt_length"] == 24576


def test_training_refuses_selection_with_remote_judges(selection):
    learning = snowball_model.SNOWBALL.by_name["learning-medium"]
    summary = Path(recipe.selection_artifact(learning.tasks).path()) / recipe.SUMMARY_FILENAME
    content = json.loads(summary.read_text())
    content["grader_kind_counts"]["train"]["remote_judge"] = 1
    summary.write_text(json.dumps(content))
    with pytest.raises(click.BadParameter, match="AI-judge"):
        snowball.build_experiment(learning, table=snowball_model.SNOWBALL)


@pytest.mark.parametrize("retry_budget", [None, 0, 3], ids=["default-retry", "disabled-retry", "custom-retry"])
def test_checkpoint_cohort_coverage_controls_best_checkpoint(selection, tmp_path, retry_budget):
    table = snowball_model.SNOWBALL
    preset = table.by_name["train-long-checkpoint-eval"]
    spec = recipe.run_spec(
        preset,
        name="checkpoint-evaluation-coverage",
        model_name=table.model,
        settings=() if retry_budget is None else (f"environment.task_sessions.retry.max_retries={retry_budget}",),
    )
    step = recipe.run_step(preset, spec)
    path = tmp_path / "checkpoint-evaluation.yaml"
    path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)
    results = run_native_test(
        "cloud.iris.tests.native_checkpoint_coverage",
        [str(path), str(recipe.CHECKPOINT_RETRY_BUDGET if retry_budget is None else retry_budget)],
    )
    chosen, *rejected = results
    assert chosen["attempted"] == 190
    assert chosen["scored"] == 184
    assert chosen["accuracy"] == pytest.approx(65.75 / 184)
    assert rejected == [None] * 4


@pytest.mark.parametrize(
    ("kind", "record_config", "tokenizer", "revision"),
    [
        (LevanterCheckpoint, {"train_config": {"data": {"tokenizer": "legacy/tokenizer"}}}, None, None),
        (Artifact, {}, None, None),
        (
            Artifact,
            {
                "tokenizer_uri": "explicit/tokenizer",
                "tokenizer_revision": "explicit-revision",
                "train_config": {"data": {"tokenizer": "legacy/tokenizer"}},
            },
            "explicit/tokenizer",
            "explicit-revision",
        ),
    ],
    ids=("sft-export", "export", "record-override"),
)
def test_published_init_binds_export_tokenizer(
    selection, tmp_path, monkeypatch, kind, record_config, tokenizer, revision
):
    root = tmp_path / "published-checkpoint"
    export = root / "hf"
    export.mkdir(parents=True)
    for name in ("config.json", "tokenizer_config.json"):
        (export / name).write_text("{}")
    uri = "s3://marin-test/models/published-checkpoint"
    fake_s3_checkpoint(monkeypatch, uri, root)
    write_published_artifact(tmp_path, "tests/checkpoint", "2026.11.10", kind, source=uri, config=record_config)
    table = snowball_model.SNOWBALL
    preset = table.by_name["learning-medium"]
    model = recipe.published_model("tests/checkpoint@2026.11.10", preset=preset)
    step = snowball.build_experiment(preset, init=model, table=table).runs[0]
    launch_model = yaml.safe_load(materialized_config(step, str(tmp_path)).launch_config_yaml)["inputs"]["model"]
    assert (launch_model["uri"], launch_model["tokenizer_uri"], launch_model["tokenizer_revision"]) == (
        uri + "/hf",
        tokenizer,
        revision,
    )


@pytest.mark.parametrize(
    "table,preset_name",
    [
        pytest.param(MOCHI, "train-medium", id="mochi"),
        pytest.param(snowball_model.SNOWBALL, "speed-short", id="snowball"),
    ],
)
def test_draft_opt_out_preserves_other_generator_settings_and_inputs(selection, tmp_path, table, preset_name):
    preset = table.by_name[preset_name]
    settings = ("generator.speculative_decoding=null",)
    (draft_run,) = snowball.build_experiment(preset, table=table).runs
    (plain_run,) = snowball.build_experiment(preset, table=table, settings=settings).runs
    draft = yaml.safe_load(materialized_config(draft_run, str(tmp_path)).launch_config_yaml)
    plain = yaml.safe_load(materialized_config(plain_run, str(tmp_path)).launch_config_yaml)

    config = draft["skyrl"]["generator"]
    del config["speculative_decoding"]
    assert draft_run.name != plain_run.name
    assert plain["skyrl"]["generator"].pop("speculative_decoding", None) is None
    assert config == plain["skyrl"]["generator"]
    assert draft["inputs"] == plain["inputs"]


def test_mochi_three_rack_launch_configures_evaluation_without_model_exports(selection, tmp_path):
    preset = MOCHI.by_name["train-long-3rack"]
    (step,) = snowball.build_experiment(preset, table=MOCHI).runs
    path = tmp_path / "mochi.yaml"
    path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)

    (config,) = gate.compose_configs([str(path)], validate_driver=True)
    (source,) = config["inputs"]["validation_data"]
    held_out = recipe.selection_artifact(preset.held_out_tasks)
    assert (source["uri"], source["relative_path"]) == (held_out.path(), VALIDATION_FILENAME)
    assert not config["run"]["export_hf"]
    callbacks = {row["type"] for row in config["skyrl"]["trainer"]["callbacks"]}
    assert "evaluation" in callbacks
    assert callbacks.isdisjoint({"checkpoint", "best_checkpoint", "hf_model_save"})


def test_snowball_omits_default_draft_for_an_alternate_initializer(selection, tmp_path):
    table = snowball_model.SNOWBALL
    preset = table.by_name["eval-short"]
    initializer = ArtifactHfModel(
        ArtifactStep.adopt("tests/alternate-initializer", "2026.10.26", selection.path(), kind=LevanterCheckpoint),
        relative_path="",
    )
    [alternate] = snowball.build_experiment(preset, table=table, init=initializer).runs
    config = yaml.safe_load(materialized_config(alternate, str(tmp_path)).launch_config_yaml)

    assert config["skyrl"]["generator"].get("speculative_decoding") is None


def test_run_identity_tracks_code_inputs_and_replicates(selection, monkeypatch, tmp_path, recorded_runs):
    learning = snowball_model.SNOWBALL.by_name["learning-medium"]
    data = snowball_model.SNOWBALL.by_name["data-short"]
    with pytest.raises(click.BadParameter, match="accepts no --set"):
        snowball.build_experiment(
            replace(learning, accepts_settings=False),
            settings=("trainer.policy.optimizer_config.lr=2e-6",),
            table=snowball_model.SNOWBALL,
        )

    def run(preset=learning, *settings, **kwargs):
        return snowball.build_experiment(preset, settings=settings, **kwargs, table=snowball_model.SNOWBALL).runs[0]

    def name(preset=learning, *settings, **kwargs):
        return run(preset, *settings, **kwargs).name

    assert name(learning, "generator.engine_init_kwargs.probe={}") != name()
    repeated = snowball.build_experiment(learning, replicates=3, table=snowball_model.SNOWBALL)
    assert [
        step.name for step in snowball.build_experiment(learning, replicates=2, table=snowball_model.SNOWBALL).runs
    ] == [step.name for step in repeated.runs[:2]]
    assert len({step.name for step in repeated.runs}) == 3
    initializer = ArtifactStep.adopt("tests/initializer", "2026.10.26", selection.path(), kind=LevanterCheckpoint)
    task_set_name, task_set_version = task_sets.task_set_ref("eval-lite", "eval_lite").split("@")
    original_task_set = Path(recipe.selection_artifact(f"{task_set_name}@{task_set_version}").path())
    new_task_set = Path(recipe.selection_artifact(f"{task_set_name}@2026.11.05").path())
    new_task_set.mkdir(parents=True)
    (new_task_set / "summary.json").write_bytes((original_task_set / "summary.json").read_bytes())
    changed_task_set = replace(
        learning,
        held_out_tasks=f"{task_set_name}@2026.11.05",
    )
    pairs = [
        (name(), name(learning, "trainer.policy.optimizer_config.lr=2e-6")),
        (name(data, tasks=selection), name(data, tasks=replace(selection, version="2026.10.27"))),
        (name(), name(init=ArtifactHfModel(initializer, "tests/own-tokenizer", "tokenizer-revision", relative_path=""))),
        (name(), name(changed_task_set)),
    ]
    assert all(left != right for left, right in pairs), pairs
    assert name(
        learning,
        'trainer.policy.optimizer_config={"lr": 2e-06}',
        'trainer.policy.optimizer_config={"weight_decay": 0.1}',
    ) == name(
        learning, "trainer.policy.optimizer_config.lr=0.000002", "trainer.policy.optimizer_config.weight_decay=0.1"
    )
    assert name(learning, "trainer.policy.optimizer_config.lr=2e-6") == name(
        learning, "trainer.policy.optimizer_config.lr=0.000002"
    )
    index_sources = []
    table = snowball_model.SNOWBALL
    paths = (
        repeated.runs[0],
        repeated.runs[1],
        run(learning, "trainer.policy.optimizer_config.lr=2e-6"),
    )
    for index, step in enumerate(paths):
        source = tmp_path / f"index-{index}.yaml"
        prefix = recipe.artifact_prefix(learning.recipe.layout.cluster)
        source.write_text(materialized_config(step, prefix).launch_config_yaml)
        index_sources.append(str(source))
    provenance = replace(Provenance.capture(), branch=None)
    configs = gate.compose_configs(index_sources)
    first_index, repeated_index, changed_index = (
        snowball.run_index_identity(config, learning, table, provenance, user="test-user") for config in configs
    )
    assert first_index.run_id == repeated_index.run_id != changed_index.run_id
    assert first_index.preset_version == repeated_index.preset_version != changed_index.preset_version
    config = configs[0]
    config["iris"]["priority"] = "production"
    control_index = snowball.run_index_identity(config, learning, table, provenance, user="test-user", control=True)
    assert control_index.is_control and control_index.preset_version == first_index.preset_version
    controls(recorded_runs, "learning-medium")
    first = snowball.build_experiment(learning, requirements=("eval_lite/mean>=0",), table=snowball_model.SNOWBALL)
    second = snowball.build_experiment(learning, requirements=("eval_lite/mean>=0.1",), table=snowball_model.SNOWBALL)
    assert first.runs[0].name == second.runs[0].name == name()
    candidate = recorded_runs(learning.name, first.runs[0].name)
    cohort = cohort_from_fixtures(candidate)
    first_gate = gate.gate_step(learning, first.runs, inputs=first.inputs, cohort=cohort, group_name=first.group_name)
    second_gate = gate.gate_step(
        learning, second.runs, inputs=second.inputs, cohort=cohort, group_name=second.group_name
    )
    assert first_gate.name != second_gate.name
    original_name = name()
    monkeypatch.setenv("WANDB_ENTITY", "another-team")
    assert name() == original_name
    monkeypatch.setattr(
        Provenance, "capture", lambda *args, **kwargs: Provenance("tree-two", "commit-one", False, "branch", "test")
    )
    assert name() != original_name

    summary_path = Path(selection.path()) / "summary.json"
    summary = json.loads(summary_path.read_text())
    original_exclusions = summary["recipe"]["exclusions"]
    heldout = summary["recipe"]["heldout"]
    summary["recipe"]["heldout"] = [{"version": "different-development-input"}]
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(click.BadParameter, match="different development panel"):
        snowball.build_experiment(data, tasks=selection, table=snowball_model.SNOWBALL)
    default, _ = recipe.task_selections(data, selection)
    default_panel = {"uri": str(Path(default.path()) / FULL_VALIDATION_FILENAME), "version": default.version}
    summary["recipe"]["exclusions"] = [*original_exclusions, {**default_panel, "format": "task_digest"}]
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(click.BadParameter, match="different development panel"):
        snowball.build_experiment(data, tasks=selection, table=snowball_model.SNOWBALL)
    summary["recipe"]["exclusions"] = [*original_exclusions, {**default_panel, "format": "task_spec"}]
    summary_path.write_text(json.dumps(summary))
    assert snowball.build_experiment(data, tasks=selection, table=snowball_model.SNOWBALL).runs
    summary["recipe"]["exclusions"] = original_exclusions
    summary["recipe"]["heldout"] = heldout
    summary_path.write_text(json.dumps(summary))
    for current in (data, snowball_model.SNOWBALL.by_name["data-medium"]):
        selected = replace(current, held_out_tasks=f"{task_set_name}@2026.11.05")
        with pytest.raises(click.BadParameter, match="full held-out selection"):
            snowball.build_experiment(selected, tasks=selection, table=snowball_model.SNOWBALL)
        summary["recipe"]["exclusions"] = [
            {"uri": str(new_task_set / FULL_VALIDATION_FILENAME), "version": "2026.11.05"}
        ]
        summary_path.write_text(json.dumps(summary))
        assert snowball.build_experiment(selected, tasks=selection, table=snowball_model.SNOWBALL).runs
        summary["recipe"]["exclusions"] = original_exclusions
        summary_path.write_text(json.dumps(summary))
    summary["recipe"]["exclusions"] = []
    summary_path.write_text(json.dumps(summary))
    for tasks in (recipe.selection_artifact(snowball_model.SNOWBALL.by_name["learning-medium"].tasks), selection):
        with pytest.raises(click.BadParameter, match="full held-out selection"):
            snowball.build_experiment(data, tasks=tasks, table=snowball_model.SNOWBALL)
    with pytest.raises(ValueError, match="held-out evaluations require a held-out task selection"):
        replace(learning, held_out_tasks=None)
    training_only = replace(snowball_model.SNOWBALL.by_name["speed-medium"], tasks_input="required")
    assert snowball.build_experiment(training_only, tasks=selection, table=snowball_model.SNOWBALL).runs


def test_train_on_test_applies_to_the_recorded_eval_release(selection):
    table = snowball_model.SNOWBALL
    ungated = table.by_name["data-medium"]
    summary_path = Path(selection.path()) / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["recipe"].update(exclusions=[], allowed_eval_overlap=ungated.held_out_tasks)
    summary_path.write_text(json.dumps(summary))

    built = snowball.build_experiment(ungated, tasks=selection, table=table)
    assert built.inputs.allowed_eval_overlap == ungated.held_out_tasks

    newer = replace(ungated, held_out_tasks="eval-lite@2026.12.01")
    with pytest.raises(click.BadParameter, match="full held-out selection"):
        snowball.build_experiment(newer, tasks=selection, table=table)
    with pytest.raises(click.BadParameter, match="gated preset requires"):
        snowball.build_experiment(MOCHI.by_name["learning-medium"], tasks=selection, table=MOCHI)
    summary["recipe"]["heldout"] = [{"version": "different-development-input"}]
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(click.BadParameter, match="different development panel"):
        snowball.build_experiment(ungated, tasks=selection, table=table)


@pytest.mark.parametrize(
    "model,outcome,pr_number",
    [
        ("snowball", "succeeded", 124),
        ("snowball", "native-failure", 124),
        ("snowball", "interrupted", None),
        ("mochi", "succeeded", 124),
    ],
)
def test_detached_ungated_launch_indexes_prepared_then_terminal_attempt(
    preset_table, recorded_runs, monkeypatch, model, outcome, pr_number, tmp_path
):
    early_failure = outcome != "succeeded"
    real_archive = model == "snowball" and not early_failure
    entry_module = f"experiments.post_training.{model}_rl"
    if real_archive:
        entry_module = "experiments.post_training.rl_tests.archive_preset_fixture"
        monkeypatch.setenv("MARIN_RL_TEST_SELECTION_ROOT", recipe.SELECTION_ROOT)
        monkeypatch.setenv("MARIN_RL_TEST_TASK_SETS", str(task_sets.TASK_SETS_DIRECTORY))
    if model == "mochi":
        table = MOCHI
        preset = nominal = table.by_name["train-medium"]
        binding = recipe.selection_artifact(preset.tasks)
        path = Path(binding.path()) / "summary.json"
        if not path.is_file():
            _json(path, selection_summary(100))
        marker = StoragePath(preset.model.step.path()) / MODEL_MANIFEST_FILENAME
        fake_s3(monkeypatch, str(marker).removeprefix("s3://"))
    else:
        table = snowball_model.SNOWBALL
        nominal = table.by_name["train-long"]
        preset = replace(
            nominal.with_updates(2),
            checkpoints="none",
            export="none",
            checkpoint_every=None,
            evaluations=(),
        )
        table = preset_table(preset)
    git_output = snowball.git_output
    source_ref = git_output(["rev-parse", "HEAD"], cwd=recipe.REPO_ROOT)
    archive_tree = git_output(["rev-parse", "HEAD^{tree}"], cwd=recipe.REPO_ROOT)
    monkeypatch.setattr(
        Provenance, "capture", lambda *a, **kw: Provenance("tree-one", source_ref, False, "branch", "test")
    )

    def base_ref(args, cwd, **kwargs):
        if args[0] == "merge-base":
            assert args == ["merge-base", source_ref, "origin/main"]
            if outcome == "interrupted":
                raise RuntimeError("main merge base unavailable")
            return archive_tree
        return git_output(args, cwd, **kwargs)

    monkeypatch.setattr(snowball, "git_output", base_ref)
    built = snowball.build_experiment(preset, table=table)
    source = recorded_runs(preset.name, built.runs[0].name, inputs=built.inputs, attempt_id="native-old", table=table)
    receipt = json.loads((source / "terminal.json").read_text())
    launch = receipt["config"]
    historical_launch = json.loads(json.dumps(launch))
    historical_launch["skyrl"]["trainer"]["max_steps"] += 1
    if real_archive:
        historical_launch = gate.compose_preset(nominal)
    historical_version = gate.config_version(historical_launch)
    client, job = fake_iris(monkeypatch, "index-coordinator")
    monkeypatch.setenv("WANDB_API_KEY", "test-only-mocked-submission")
    monkeypatch.setattr(snowball, "_PUBLICATION_POLL_SECONDS", 0)
    publications = []
    unavailable = outcome == "interrupted"
    running_retries = outcome == "succeeded"

    def publish(record):
        nonlocal unavailable, running_retries
        if record.status == "running" and running_retries:
            running_retries = False
            raise RuntimeError("Marina unavailable during the running write")
        if record.attempt_id == "native-indexed" and record.status == "failed" and unavailable:
            unavailable = False
            raise RuntimeError("Marina unavailable during the terminal write")
        publications.append(record)

    fake_publication(monkeypatch, publish, "https://progress.test")
    followers = []

    def run_local(argv, **kwargs):
        if argv[0] == "gh":
            if pr_number is None:
                raise subprocess.CalledProcessError(1, argv)
            return subprocess.CompletedProcess(argv, 0, str(pr_number))
        if argv[:2] == ["git", "archive"]:
            assert argv[2] == archive_tree
        if argv[1:4] == ["-m", entry_module, "_preset-config"]:
            assert argv[4:] == [preset.name]
            assert (kwargs["cwd"] / "vendor/skyrl/cloud/iris/config_cli.py").is_file()
            assert str(kwargs["cwd"]) in kwargs["env"]["PYTHONPATH"]
            if not real_archive:
                return subprocess.CompletedProcess(argv, 0, json.dumps(historical_launch))
        return subprocess.run(argv, **kwargs)

    monkeypatch.setattr(
        snowball,
        "subprocess",
        SimpleNamespace(
            run=run_local,
            SubprocessError=subprocess.SubprocessError,
            DEVNULL=subprocess.DEVNULL,
            STDOUT=subprocess.STDOUT,
            Popen=lambda argv, **kwargs: followers.append(argv[3:]),
        ),
    )

    def native_prepared(**kwargs):
        run_id = launch["run"]["id"]
        index = RunIndexIdentity.model_validate(json.loads(kwargs["environment"].env_vars[RUN_INDEX_ENV])[run_id])
        launch["run"].update(attempt_id="native-indexed", coordinator_iris_job_id=str(job))
        other_config = {
            **launch,
            "run": {**launch["run"], "attempt_id": "other-coordinator", "coordinator_iris_job_id": "/test-user/other"},
        }
        export_root = launch["artifacts"]["export_root"]
        write_attempt(
            export_root,
            AttemptRecord(run_id=run_id, attempt_id="other-coordinator", config=other_config, index=index),
        )
        write_attempt(
            export_root,
            AttemptRecord(
                run_id=run_id,
                attempt_id="native-indexed",
                config=launch,
                index=index,
                metrics_started_at=None if early_failure else receipt["result"]["started_at"],
                elapsed_excluding_eval_seconds=None if early_failure else 123.0,
                result=(
                    LaunchResult(state="failed", iris_job_id="/test-user/unschedulable")
                    if outcome == "native-failure"
                    else None
                ),
            ),
        )
        return SimpleNamespace(job_id=job)

    def state():
        nonlocal running_observed
        if early_failure:
            return JobState.FAILED
        if running_observed < 2:
            running_observed += 1
            return JobState.RUNNING
        _json(source / "terminal.json", receipt)
        _json(source / "resolved-launch.yaml", {"config": launch})
        metrics = read_skyrl_metrics(str(source), attempt_id="native-old")
        for row in metrics.values():
            row["attempt_id"] = "native-indexed"
        append_metrics(source, metrics)
        return JobState.SUCCEEDED

    running_observed = 0
    client.submit.side_effect = native_prepared
    client.job.return_value.state_only.side_effect = state
    arguments = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, "--run"]
    result = CliRunner().invoke(snowball.command(table, argv=tuple(arguments), entry_module=entry_module), arguments)
    assert result.exit_code == 0, (result.output, result.exception)
    grafana_link = next(
        line.strip().removeprefix("run: ") for line in reversed(result.output.splitlines()) if "grafana.oa.dev" in line
    )
    [follower] = followers
    saved_attempt = ["--preset", preset.name, "--run-output", str(source), "--attempt", "native-indexed"]
    if outcome == "interrupted":
        still_prepared = CliRunner().invoke(snowball.rl_publication.command(table), [*saved_attempt, "--issue", "73"])
        assert still_prepared.exit_code == 1
        assert read_attempt(str(source / "exports"), "native-indexed").issue is None
        assert snowball.rl_publication.lineage_issue(str(source / "exports")) is None

    @click.command()
    def follow():
        raise click.exceptions.Exit(snowball.main(table, argv=follower))

    if outcome == "interrupted":
        with monkeypatch.context() as timeout:
            clock = iter((0.0, 1_000_000.0))
            timeout.setattr(snowball, "time", SimpleNamespace(monotonic=lambda: next(clock)))
            timeout.setattr(client.job.return_value, "state_only", lambda: JobState.RUNNING)
            timed_out = CliRunner().invoke(follow)
        assert timed_out.exit_code == 3 and "Check its Iris state before resubmitting" in timed_out.output
        assert read_attempt(str(source / "exports"), "native-indexed").interruption is None
        assert [row.status for row in publications] == ["running"]
        publications.clear()

    result = CliRunner().invoke(follow)
    assert result.exit_code == int(early_failure), (result.output, result.exception)
    if outcome == "interrupted":
        interrupted = read_attempt(str(source / "exports"), "native-indexed")
        assert interrupted.result is None and interrupted.interruption == "coordinator_terminated"
        replayed = CliRunner().invoke(snowball.rl_publication.command(table), saved_attempt)
        assert replayed.exit_code == 0, (replayed.output, replayed.exception)
        assert publications[-1].failed_facts == ["coordinator_interrupted"]
    assert {row.attempt_id for row in publications} == {"native-indexed"}
    running = [row for row in publications if row.status == "running"]
    assert [row.attempt_id for row in running] == ([] if outcome == "native-failure" else ["native-indexed"])
    terminal = next(row for row in publications if row.attempt_id == "native-indexed" and row.status != "running")
    assert terminal.status == ("failed" if early_failure else "succeeded")
    assert terminal.pr_number == pr_number
    assert all(row.run_id == terminal.run_id and row.pr_number == pr_number for row in running)
    assert parse_qs(urlsplit(grafana_link).query)["var-run"] == [terminal.run_id]
    assert re.fullmatch(rf"{model}-{preset.name}-[^/]+-[0-9a-f]{{8}}", terminal.run_id)
    assert terminal.source_revision == f"base={source_ref} tree=tree-one"
    expected_base = None if outcome == "interrupted" else historical_version
    assert terminal.base_preset_version == expected_base
    assert terminal.base_commit == (archive_tree if expected_base else None)
    assert terminal.preset_version == gate.config_version(launch) != historical_version
    assert all(row.base_preset_version == expected_base for row in running)
    if expected_base is None:
        assert "The base preset version is unavailable from the branch's main merge base." in terminal.evidence
    if not early_failure:
        assert parse_qs(urlsplit(terminal.grafana_url).query)["var-job"] == [receipt["result"]["iris_job_id"]]
    assert terminal.gate_result is None
    assert terminal.elapsed_excluding_eval_seconds == (None if early_failure else 123.0)
    assert terminal.artifact_uri == str(source)
    if outcome == "native-failure":
        result = CliRunner().invoke(snowball.rl_publication.command(table), saved_attempt)
        assert result.exit_code == 0, (result.output, result.exception)
        assert publications[-1].status == "failed"


@pytest.mark.parametrize("fault", ["untracked", "dirty"])
def test_control_refuses_actual_untracked_source_before_execution(selection, tmp_path, monkeypatch, fault):
    root = tmp_path / "git-source"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "experiments").mkdir()
    (root / "experiments/untracked.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(recipe, "REPO_ROOT", root)
    if fault == "dirty":
        subprocess.run(["git", "-C", str(root), "add", "experiments/untracked.py"], check=True)
        monkeypatch.setattr(
            Provenance, "capture", lambda *args, **kwargs: Provenance("tree", "commit", True, "branch", "test")
        )
    with pytest.raises(click.BadParameter, match="stage source" if fault == "untracked" else "clean checkout"):
        snowball.build_experiment(
            snowball_model.SNOWBALL.by_name["speed-medium"], control="test-batch", table=snowball_model.SNOWBALL
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ("--wait",),
        ("python-init-conflict",),
        ("python-init-compare",),
        ("--set", "trainer.dump_eval_results=false"),
        ("--set", "trainer.hf_hub_repo_id=org/model"),
        ("--set", 'trainer={"algorithm":{"off_policy_correction":"none"}}'),
        ("--set", "trainer.policy.optimizer_config.lr=wrong"),
        ("--require", "typo>=0"),
    ],
)
def test_refusals_use_exit_four(selection, arguments, capsys, tmp_path, request):
    if arguments == ("python-init-compare",):
        assert (
            snowball.main(snowball_model.SNOWBALL, argv=["compare"], init=snowball_model.SNOWBALL.presets[0].model) == 4
        )
        assert "Python init" in capsys.readouterr().err
        return
    initializer = snowball_model.SNOWBALL.presets[0].model if arguments == ("python-init-conflict",) else None
    preset_name = "speed-medium"
    if initializer is not None:
        preset_name = "train-long"
        name, version = "tests/valid-published-init", "2026.11.17"
        root = tmp_path / name / version
        write_published_artifact(tmp_path, name, version, Artifact, source=str(root))
        arguments = ("--init", f"{name}@{version}")
    if arguments == ("--require", "typo>=0"):
        record = request.getfixturevalue("recorded_runs")
        controls(record, preset_name)
        source = record(preset_name, "tests/required-metric")
        cohort = cohort_from_fixtures(source)
        request.getfixturevalue("monkeypatch").setattr(
            snowball, "_base_preset", lambda *_: ("commit-one", cohort.version)
        )
        arguments = (*arguments, "--run")
    result = CliRunner().invoke(
        snowball.command(
            snowball_model.SNOWBALL,
            argv=tuple(arguments),
            init=initializer,
            entry_module="experiments.post_training.snowball_rl",
        ),
        ["--preset", preset_name, "--version", recipe.RUN_ARTIFACT_VERSION, *arguments],
    )
    assert result.exit_code == 4, (result.output, result.exception)
    if initializer is not None:
        assert "Python init and --init" in result.output
    if "--require" in arguments:
        assert "does not compute" in result.output
    if "trainer.dump_eval_results=false" in arguments:
        assert "owned" in result.output
    if "trainer.hf_hub_repo_id=org/model" in arguments:
        assert "use the preset's declared owned keys" in result.output
