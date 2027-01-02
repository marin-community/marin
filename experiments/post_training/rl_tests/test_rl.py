# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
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
    RunIndexIdentity,
    read_attempt,
    write_attempt,
)
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.execution.artifact import Artifact
from marin.execution.lazy import OUT, ArtifactStep, apply, materialized_config, run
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
    FakeIris,
    FakeMarina,
    append_metrics,
    cli,
    cohort_from_fixtures,
    controls,
    fake_s3_checkpoint,
    printed_status,
    write_hf_export,
    write_published_artifact,
    write_receipt,
)
from experiments.post_training.rl_tests.fixtures import write_json as _json
from experiments.post_training.skyrl_test_support import read_skyrl_metrics, run_native_test
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
)

pytestmark = RL_TEST_MARKS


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
    for preset_name in ("speed-short", "eval-short", "learning-medium", "train-long", "data-scan"):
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

    mochi = MOCHI.by_name["train-long-3rack"]
    [mochi_step] = snowball.build_experiment(mochi, table=MOCHI).runs
    launch_path = tmp_path / f"{mochi.name}.yaml"
    launch_path.write_text(materialized_config(mochi_step, str(tmp_path)).launch_config_yaml)
    launch_paths[mochi.name] = str(launch_path)
    scan = MOCHI.by_name["data-scan"]
    [scan_step] = snowball.build_experiment(scan, table=MOCHI, tasks=recipe.selection_artifact(SELECTION_IDENTITY)).runs
    launch_path = tmp_path / "mochi-data-scan.yaml"
    launch_path.write_text(materialized_config(scan_step, str(tmp_path)).launch_config_yaml)
    assert yaml.safe_load(launch_path.read_text())["iris"].get("role_topology") == "nvlink.domain"
    launch_paths["mochi-data-scan"] = str(launch_path)
    composed = gate.compose_configs(list(launch_paths.values()), validate_driver=True)
    configs = dict(zip(launch_paths, composed, strict=True))
    assert configs["mochi-data-scan"]["iris"]["allocation"]["num_nodes"] == 32
    for name in ("data-scan", "mochi-data-scan"):
        launch = configs[name]
        store = launch["artifacts"]["export_root"]
        assert store.startswith(f'{recipe.artifact_prefix(launch["iris"]["cluster"])}/rl-data/task-scans/')
        selection_path = recipe.selection_artifact(SELECTION_IDENTITY).path()
        assert {(source["uri"], source["relative_path"]) for source in launch["inputs"]["validation_data"]} == {
            (selection_path, filename) for filename in (TRAIN_FILENAME, VALIDATION_FILENAME)
        }
        authored = yaml.safe_load(Path(launch_paths[name]).read_text())["skyrl"]
        hashed = recipe._effective_scan_settings(authored)
        assert {key for key in hashed if recipe.get_path(launch["skyrl"], key) is recipe.MISSING} == {"context_budget"}
        assert recipe._normalize(
            {key: recipe.get_path(launch["skyrl"], key) for key in hashed if key != "context_budget"}
        ) == {key: value for key, value in hashed.items() if key != "context_budget"}
        assert launch["artifacts"]["terminal_manifest_uri"] == f'{store}/{launch["run"]["attempt_id"]}/terminal.json'
    for name in ("speed-short", "eval-short", "data-scan", "mochi-data-scan"):
        assert configs[name]["runtime"]["entrypoint"] == "skyrl_train.entrypoints.main_generate"

    for name, key in (("speed-short", "evaluation_data"), ("learning-medium", "validation_data")):
        held_out = recipe.selection_artifact(table.by_name[name].held_out_tasks)
        sources = configs[name]["inputs"][key]
        (source,) = sources["eval_lite"] if key == "evaluation_data" else sources
        assert (source["uri"], source["relative_path"]) == (held_out.path(), FULL_VALIDATION_FILENAME)
    for config in (configs["learning-medium"], configs[mochi.name]):
        callbacks = {row["type"] for row in config["skyrl"]["trainer"]["callbacks"]}
        assert "evaluation" in callbacks and callbacks.isdisjoint({"checkpoint", "best_checkpoint", "hf_model_save"})
        assert not config["run"]["export_hf"]

    # Archived train-long controls retain legacy task data keys.
    planned = configs["train-long"]
    recorded = deepcopy(planned)
    recorded["skyrl"]["data"].update(task_cache_dir="~/.cache/marinskyrl/tasks", terminal_bench_data=[])
    policy_path = recorded["inputs"]["model"]["local_path"]
    generator = recorded["skyrl"]["generator"]
    generator["model_name"] = policy_path
    generator["remote_inference_engine_urls"] = ["127.0.0.1:8001"]
    generator["override_existing_update_group"] = "auto"
    generator["engine_init_kwargs"]["served_model_name"] = policy_path.rsplit("/", 1)[-1]
    del recorded["skyrl"]["environment"]["task_sessions"]["agent_harnesses"]
    del recorded["skyrl"]["trajectory_runner"]["max_concurrent_training_machine_tasks"]
    assert gate.config_version(recorded) == gate.config_version(planned)

    (source,) = configs[mochi.name]["inputs"]["validation_data"]
    held_out = recipe.selection_artifact(mochi.held_out_tasks)
    assert (source["uri"], source["relative_path"]) == (held_out.path(), VALIDATION_FILENAME)


@pytest.mark.parametrize(("mode", "exit_code"), [("--plan", 0), ("--run", 4)])
def test_insufficient_controls_restates_the_exact_base_version(recorded_runs, mode, exit_code, monkeypatch):
    table = snowball_model.SNOWBALL
    expected_version = "missing-base-version"
    monkeypatch.setattr(snowball, "_base_preset", lambda *_: ("commit-one", expected_version))

    preset = table.by_name["learning-medium"]
    result = cli(table, preset.name, mode, entry_module=snowball_model.__name__)
    assert result.exit_code == exit_code, (result.output, result.exception)
    if mode == "--plan":
        status = printed_status(result.stdout.partition("\nStepSpec(")[0])
        assert len(status["runs"]) == 1
        assert status["preset_version"]
    else:
        assert f"at base version {expected_version}: 0/5 completed main controls" in result.output


@pytest.mark.parametrize(
    ("mode", "workers", "reason"),
    [
        ("--plan", None, "lcm_dp_size=8"),
        ("--run", None, "lcm_dp_size=8"),
        ("--plan", 5, "rollout"),
        ("--plan", 4, None),
    ],
    ids=["plan-batch-size", "run-batch-size", "overbooked", "fits"],
)
def test_launcher_validates_driver_settings(selection, preset_table, monkeypatch, mode, workers, reason):
    iris = FakeIris(monkeypatch)
    preset = snowball_model.SNOWBALL.by_name["train-long"]
    layout = preset.recipe.layout
    if workers is None:
        settings = (
            "trainer.policy_mini_batch_size=2",
            "generator.n_samples_per_prompt=8",
            "trainer.train_batch_size=2",
        )
    else:
        layout = replace(layout, host_cpu=32)
        settings = (
            f"trajectory_runner.rollout_workers.num_workers={workers}",
            "trajectory_runner.rollout_workers.cpus_per_worker=8",
        )
    recipe_config = preset.recipe.config.with_settings(settings)
    table = preset_table(replace(preset, recipe=replace(preset.recipe, layout=layout, config=recipe_config)))
    result = cli(table, preset.name, mode, entry_module=snowball_model.__name__)
    assert result.exit_code == (0 if reason is None else 4), (result.output, result.exception)
    if workers is None:
        status = json.loads(result.stdout)
        assert status["verdict"] == "invalid"
        assert reason in status["reason"]
    elif reason is not None:
        assert reason in result.output
    assert not iris.requests


def test_training_initializer_resolves_after_artifact_build(selection, tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))

    def export_model(output):
        write_hf_export(Path(output) / "hf")
        return Artifact(path=output)

    producer = apply("tests/computed-init", export_model, version="2026.11.17", output=OUT)
    train = snowball_model.SNOWBALL.by_name["train-long"]
    initializer = ArtifactHfModel(producer)
    [planned] = snowball.build_experiment(train, init=initializer, table=snowball_model.SNOWBALL).runs
    assert producer in planned.deps
    planned.lower()
    assert not Path(producer.path()).exists()
    run(producer)
    document = yaml.safe_load(materialized_config(planned, str(tmp_path)).launch_config_yaml)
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


@pytest.mark.parametrize("retry_budget", [None, 0, 3], ids=["default-retry", "disabled-retry", "custom-retry"])
def test_checkpoint_cohort_coverage_controls_best_checkpoint(selection, tmp_path, retry_budget):
    table = snowball_model.SNOWBALL
    preset = table.by_name["train-long-checkpoint-eval"]
    spec = recipe.run_spec(
        preset,
        name="checkpoint-evaluation-coverage",
        model_family=table.model,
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
    write_hf_export(root / "hf")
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
    (draft_run,) = snowball.build_experiment(preset, table=table).runs
    plain_experiment = snowball.build_experiment(preset, table=table, draft="none")
    (plain_run,) = plain_experiment.runs
    named = snowball.build_experiment(preset, table=table, draft=preset.default_draft.name)
    assert (plain_experiment.inputs.draft, named.inputs.draft) == ("none", None)
    assert named.runs[0].name == draft_run.name
    (sweep_run,) = snowball.build_experiment(
        preset, table=table, settings=("generator.speculative_decoding.num_speculative_tokens=2",)
    ).runs
    draft = yaml.safe_load(materialized_config(draft_run, str(tmp_path)).launch_config_yaml)
    plain = yaml.safe_load(materialized_config(plain_run, str(tmp_path)).launch_config_yaml)
    sweep = yaml.safe_load(materialized_config(sweep_run, str(tmp_path)).launch_config_yaml)
    assert sweep["skyrl"]["generator"]["speculative_decoding"]["num_speculative_tokens"] == 2

    config = draft["skyrl"]["generator"]
    del config["speculative_decoding"]
    assert draft_run.name != plain_run.name
    assert plain["skyrl"]["generator"].pop("speculative_decoding", None) is None
    assert config == plain["skyrl"]["generator"]
    assert draft["inputs"] == plain["inputs"]

    if table is snowball_model.SNOWBALL:
        preset = table.by_name["eval-short"]
        initializer = ArtifactHfModel(
            ArtifactStep.adopt("tests/alternate-initializer", "2026.10.26", selection.path(), kind=LevanterCheckpoint),
            relative_path="",
        )
        [alternate] = snowball.build_experiment(preset, table=table, init=initializer).runs
        config = yaml.safe_load(materialized_config(alternate, str(tmp_path)).launch_config_yaml)

        assert config["skyrl"]["generator"].get("speculative_decoding") is None
        assert (
            snowball.build_experiment(preset, table=table, init=initializer, draft="none").runs[0].name == alternate.name
        )
        with pytest.raises(click.BadParameter, match="trained for"):
            snowball.build_experiment(preset, table=table, init=initializer, draft="dspark-dr-doom")


def test_mochi_three_rack_serves_its_draft_only_on_request(selection, tmp_path):
    preset = MOCHI.by_name["train-long-3rack"]
    path = tmp_path / "mochi.yaml"
    decoding = []
    for draft in (None, "dspark-two-layer"):
        (step,) = snowball.build_experiment(preset, table=MOCHI, draft=draft).runs
        path.write_text(materialized_config(step, str(tmp_path)).launch_config_yaml)
        (config,) = gate.compose_configs([str(path)], validate_driver=True)
        decoding.append(config["skyrl"]["generator"].get("speculative_decoding"))
    assert decoding[0] is None and decoding[1]["method"] == "dspark"


def test_colocated_layouts_serve_no_draft():
    preset = snowball_model.SNOWBALL.by_name["learning-medium"]
    layout = preset.recipe.layout
    plan = replace(layout.workload.plan, colocate_all=True)
    colocated = replace(
        preset, recipe=replace(preset.recipe, layout=replace(layout, workload=replace(layout.workload, plan=plan)))
    )

    # With no draft served by default, --draft none changes nothing and is not recorded.
    assert recipe.recorded_draft(colocated, colocated.model, "none") is None
    with pytest.raises(click.BadParameter, match="colocated"):
        recipe.recorded_draft(colocated, colocated.model, preset.default_draft.name)


def test_run_identity_tracks_code_inputs_and_replicates(selection, monkeypatch, tmp_path, recorded_runs):
    learning = snowball_model.SNOWBALL.by_name["learning-medium"]
    data = snowball_model.SNOWBALL.by_name["data-short"]
    with pytest.raises(click.BadParameter, match="accepts no --draft"):
        snowball.build_experiment(replace(learning, accepts_settings=False), draft="none", table=snowball_model.SNOWBALL)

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
    table = snowball_model.SNOWBALL
    steps = (*repeated.runs[:2], run(learning, "trainer.policy.optimizer_config.lr=2e-6"))
    provenance = replace(Provenance.capture(), branch=None)
    prefix = recipe.artifact_prefix(learning.recipe.layout.cluster)
    paths = []
    for index, step in enumerate(steps):
        path = tmp_path / f"launch-{index}.yaml"
        path.write_text(materialized_config(step, prefix).launch_config_yaml)
        paths.append(str(path))
    configs = gate.compose_configs(paths)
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
    original = deepcopy(summary["recipe"])
    wrong_panel = [{"version": "other"}]
    for fault, message in (("heldout", "different development panel"), ("exclusions", "full held-out selection")):
        summary["recipe"] = original | {fault: wrong_panel if fault == "heldout" else []}
        _json(summary_path, summary)
        with pytest.raises(click.BadParameter, match=message):
            name(data, tasks=selection)
    default, _ = recipe.task_selections(data, selection)
    default_panel = {"uri": str(Path(default.path()) / FULL_VALIDATION_FILENAME), "version": default.version}
    summary["recipe"] = deepcopy(original)
    original_exclusions, heldout = original["exclusions"], original["heldout"]
    summary["recipe"]["heldout"] = wrong_panel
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
        panel = {"uri": str(new_task_set / FULL_VALIDATION_FILENAME), "version": "2026.11.05", "format": "task_spec"}
        summary["recipe"]["exclusions"] = [{**panel, "format": "task_digest"}]
        summary_path.write_text(json.dumps(summary))
        with pytest.raises(click.BadParameter, match="with a key-based format such as task_spec"):
            snowball.build_experiment(selected, tasks=selection, table=snowball_model.SNOWBALL)
        summary["recipe"]["exclusions"] = [panel]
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


@pytest.mark.parametrize("interrupted", [False, True], ids=["completed", "interrupted"])
def test_detached_ungated_launch_indexes_prepared_then_terminal_attempt(
    recorded_runs, preset_table, monkeypatch, interrupted
):
    nominal = snowball_model.SNOWBALL.by_name["train-long"]
    preset = replace(nominal.with_updates(2), checkpoints="none", export="none", checkpoint_every=None, evaluations=())
    table = preset_table(preset)
    module = "experiments.post_training.rl_tests.archive_preset_fixture"
    monkeypatch.setenv("MARIN_RL_TEST_SELECTION_ROOT", recipe.SELECTION_ROOT)
    monkeypatch.setenv("MARIN_RL_TEST_TASK_SETS", str(task_sets.TASK_SETS_DIRECTORY))
    git_output = snowball.git_output
    source_ref, tree = [git_output(["rev-parse", arg], cwd=recipe.REPO_ROOT) for arg in ("HEAD", "HEAD^{tree}")]
    monkeypatch.setattr(
        Provenance, "capture", lambda *a, **kw: Provenance("tree-one", source_ref, False, "branch", "test")
    )
    monkeypatch.setattr(
        snowball, "git_output", lambda args, **kw: tree if args[0] == "merge-base" else git_output(args, **kw)
    )
    experiment = snowball.build_experiment(preset, table=table)
    source = recorded_runs(
        preset.name,
        experiment.runs[0].name,
        inputs=experiment.inputs,
        attempt_id="native-old",
        retry_attempt="foreign-attempt",
    )
    receipt = json.loads((source / "terminal.json").read_text())
    launch = receipt["config"]
    if interrupted:
        base_version = "fixture-base"
        monkeypatch.setattr(snowball, "_base_preset", lambda *_: (tree, base_version))
    else:
        base_version = gate.config_version(gate.compose_preset(nominal))
    iris = FakeIris(monkeypatch, name="index-coordinator")
    job = JobName.root(iris.owner, iris.name)
    monkeypatch.setattr(snowball, "_PUBLICATION_POLL_SECONDS", 0)
    publications, followers = FakeMarina(monkeypatch).history, []

    def run_local(argv, **kwargs):
        if argv[0] == "gh":
            return subprocess.CompletedProcess(argv, 0, "124")
        if argv[:2] == ["git", "archive"]:
            assert argv[2] == tree
        if argv[1:4] == ["-m", module, "_preset-config"]:
            assert argv[4:] == [preset.name]
            assert (kwargs["cwd"] / "vendor/skyrl/cloud/iris/config_cli.py").is_file()
            assert str(kwargs["cwd"]) in kwargs["env"]["PYTHONPATH"]
        return subprocess.run(argv, **kwargs)

    monkeypatch.setattr(
        snowball,
        "subprocess",
        SimpleNamespace(
            run=run_local,
            SubprocessError=subprocess.SubprocessError,
            DEVNULL=subprocess.DEVNULL,
            STDOUT=subprocess.STDOUT,
            Popen=lambda argv, **kw: followers.append(argv[3:]),
        ),
    )
    attempt = "native-indexed"
    export = launch["artifacts"]["export_root"]

    def prepare(job, kwargs):
        identity = json.loads(kwargs["environment"].env_vars[RUN_INDEX_ENV])
        index = RunIndexIdentity.model_validate(identity[launch["run"]["id"]])
        config = deepcopy(launch)
        config["run"].update(attempt_id=attempt, coordinator_iris_job_id=str(job))
        write_attempt(
            export,
            AttemptRecord(
                run_id=config["run"]["id"],
                attempt_id=attempt,
                config=config,
                index=index,
                metrics_started_at=receipt["result"]["started_at"],
            ),
        )

    def finish():
        if not publications:
            return JobState.RUNNING
        if interrupted:
            return JobState.FAILED
        launch["run"].update(attempt_id=attempt, coordinator_iris_job_id=str(job))
        write_receipt(source, receipt)
        metrics = read_skyrl_metrics(str(source), attempt_id="native-old")
        for row in metrics.values():
            row["attempt_id"] = attempt
        append_metrics(source, metrics)
        write_attempt(
            export, AttemptRecord(run_id=launch["run"]["id"], attempt_id=attempt, elapsed_excluding_eval_seconds=123.0)
        )
        return JobState.SUCCEEDED

    iris.on_submit, iris.state_for_wait = prepare, finish
    result = cli(table, preset.name, "--run", entry_module=module)
    assert result.exit_code == 0, (result.output, result.exception)
    assert not publications
    [follower] = followers
    with monkeypatch.context() as timeout:
        clock = iter((0.0, 1_000_000.0))
        timeout.setattr(snowball, "time", SimpleNamespace(monotonic=lambda: next(clock)))
        timeout.setattr(iris, "state_for_wait", lambda: JobState.RUNNING)
        assert snowball.main(table, argv=follower) == 3
    assert read_attempt(export, attempt).interruption is None
    assert [row.status for row in publications] == ["running"]
    publications.clear()
    assert snowball.main(table, argv=follower) == int(interrupted)
    if interrupted:
        stored = read_attempt(export, attempt)
        assert stored.result is None and stored.interruption == "coordinator_terminated"
        assert [row.status for row in publications] == ["running", "failed"]
        assert publications[-1].failed_facts == ["coordinator_interrupted"]
        return
    assert [row.status for row in publications] == ["running", "succeeded"]
    finished = publications[-1]
    for row in publications:
        assert (row.attempt_id, row.run_id, row.pr_number) == (attempt, finished.run_id, 124)
        assert (row.base_preset_version, row.base_commit) == (base_version, tree)
        assert row.source_revision == f"base={source_ref} tree=tree-one"
    assert finished.preset_version == gate.config_version(launch) != base_version
    assert finished.artifact_uri == str(source) and finished.elapsed_excluding_eval_seconds == 123
    assert parse_qs(urlsplit(finished.grafana_url).query)["var-job"] == [receipt["result"]["iris_job_id"]]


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
