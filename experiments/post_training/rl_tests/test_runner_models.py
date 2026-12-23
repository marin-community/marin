# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import click
import pytest
import yaml
from click.testing import CliRunner
from finestore.rl.rl_progress import TRACKED_PRESETS
from fray.types import ANY_REGION, JobTags
from fsspec.implementations.memory import MemoryFileSystem
from iris.client.client import IrisContext, iris_ctx_scope
from iris.cluster.client.job_info import set_job_info
from iris.cluster.types import JobName
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, artifact_identity, materialized_config
from marin.execution.step_status import StatusFile
from marin.rl.skyrl import SkyRLPolicyModel, skyrl_execution
from marin.rl.skyrl_records import RESOLVED_LAUNCH_FILENAME
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath
from skyrlrecipe import RecipePatch
from skyrlrecipe.documents import set_path

from experiments.evaluation.pipeline import EvaluationResult
from experiments.post_training import rl, rl_compose, rl_gate, rl_hublot, rl_mini, task_sets
from experiments.post_training.mochi_rl import MOCHI
from experiments.post_training.rl_compose import artifact_prefix
from experiments.post_training.rl_measurements import read_run_inputs
from experiments.post_training.rl_presets import BatchMix
from experiments.post_training.rl_tests.fixtures import (
    SELECTION_IDENTITY,
    FakeIris,
    cli,
    fake_s3,
    printed_status,
    write_artifact_record,
    write_fixture_selection_manifest,
    write_json,
    write_published_artifact,
    write_skyrl_run_record,
)
from experiments.post_training.skyrl_test_support import selection_summary, write_training_families
from experiments.post_training.snowball_rl import SNOWBALL
from experiments.post_training.snowball_sft import MIXTURE_262K_32NODE
from vendor.skyrl.marinskyrl.model_files import MODEL_MANIFEST_FILENAME


@pytest.fixture
def table(request):
    return {"snowball": SNOWBALL, "mochi": MOCHI}[request.param]


def test_gated_presets_require_checkpoint_free_runs_and_descriptions():
    with pytest.raises(ValueError, match="gated presets require"):
        replace(SNOWBALL.by_name["learning-medium"], checkpoints="latest")
    gated = {
        (table.model, preset.name) for table in (SNOWBALL, MOCHI) for preset in table.by_name.values() if preset.gated
    }
    assert TRACKED_PRESETS.keys() == gated | {(MOCHI.model, MOCHI.by_name["big-mochi"].name)}
    for description in TRACKED_PRESETS.values():
        assert (
            description.purpose.strip()
            and 0 < len(description.summary.strip()) <= 60
            and "\n" not in description.summary
        )


def test_coordinator_scopes_hublot_to_its_native_attempt(monkeypatch, caplog):
    monkeypatch.setattr(rl_hublot, "get_job_info", object)
    start = Mock(return_value=Mock(poll=Mock(return_value=3)))
    monkeypatch.setattr(rl_hublot.subprocess, "Popen", start)
    with rl_hublot.running_hublot("s3://fixture/rl/exports", "native-run", "a456", multiple=True):
        start.assert_called_once_with(
            [
                sys.executable,
                "-m",
                "infra.marina.apps.hublot.backend.sidecar",
                "--archive",
                "s3://fixture/rl/exports/run-records",
                "--run-id",
                "native-run",
                "--attempt-id",
                "a456",
                "--endpoint",
                "hublot-a456",
            ],
            start_new_session=True,
        )
    assert any(record.levelname == "WARNING" for record in caplog.records)


def plan(table, name, *options, **kwargs):
    if table.by_name[name].tasks_input == "required":
        options = ("--tasks", SELECTION_IDENTITY, *options)
    return cli(table, name, "--plan", *options, **kwargs)


def test_agentic_plan_binds_native_tasks(selection, tmp_path, monkeypatch):
    preset = SNOWBALL.by_name["train-medium-agentic"]
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    settings = ("context_budget.max_new_tokens_per_turn=24576", "trainer.train_batch_size=128")
    run = rl.build_experiment(preset, table=SNOWBALL, tasks=selection, settings=settings)
    assert run.inputs is not None
    config = rl_gate.compose_preset(preset, run.inputs)["skyrl"]
    buffer = config["trainer"]["rollout_buffer"]
    assert buffer["groups_per_family"] == {"agentic": 64, "nonagentic": 64}
    (step,) = run.runs
    assert set(skyrl_execution(step).required_env_vars) == {
        "DAYTONA_RL_API_KEY",
        "DAYTONA_EVAL_API_KEY",
        "WANDB_API_KEY",
    }


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        ("environment.task_sessions.daytona.ttl_minutes", 60, "ttl_minutes"),
        ("trainer.algorithm.group_admission.stall_timeout", 9000, "stall_timeout"),
        ("trainer.placement.policy_num_nodes", 10, "recipe settings are derived by the runner"),
        ("trainer.hf_export_checkpoint", "best", "recipe settings are derived by the runner"),
        ("trainer.rollout_buffer.groups_per_family", {"agentic": 32}, "recipe settings are derived by the runner"),
    ],
)
def test_recipe_refuses_invalid_authored_settings(selection, path, value, error):
    preset = SNOWBALL.by_name["train-medium-agentic"]
    patch = {}
    set_path(patch, path, value)
    with pytest.raises(ValueError, match=error):
        config = preset.recipe.config.merge(RecipePatch.from_document(patch))
        preset = replace(preset, recipe=replace(preset.recipe, config=config))
        rl_compose.run_spec(preset, name="recipe-test", tasks=selection)


@pytest.mark.parametrize(
    ("shares", "error"),
    [
        ({"agentic": Fraction(1, 4), "nonagentic": Fraction(1, 4)}, "sum to 1"),
        ({"agentic": Fraction(1, 3), "nonagentic": Fraction(2, 3)}, "whole number of groups"),
        ({"agentic": Fraction(1, 2), "math": Fraction(1, 2)}, "training selection has"),
    ],
)
def test_batch_mix_refuses_invalid_counts(selection, shares, error):
    preset = SNOWBALL.by_name["train-medium-agentic"]
    with pytest.raises((ValueError, click.BadParameter), match=error):
        rl_compose.run_spec(replace(preset, batch_mix=BatchMix(shares)), name="mix-test", tasks=selection)


def test_batch_mix_refuses_published_family_with_no_training_rows(selection):
    path = Path(selection.path()) / "summary.json"
    summary = json.loads(path.read_text())
    summary["training_family_counts"]["agentic"] = 0
    path.write_text(json.dumps(summary))
    preset = SNOWBALL.by_name["train-medium-agentic"]
    with pytest.raises(click.BadParameter, match="training selection has"):
        rl_compose.run_spec(preset, name="mix-test", tasks=selection)


@pytest.mark.parametrize(
    ("table", "name", "settings", "version", "error"),
    [
        (
            "snowball",
            "train-medium-agentic",
            ("environment.task_sessions.agent_harnesses.pi.unused=true",),
            None,
            None,
        ),
        (
            "snowball",
            "train-medium-agentic",
            ("generator.engine_init_kwargs.enable_return_routed_experts=false",),
            "dev",
            "moe_router_replay requires generator.engine_init_kwargs.enable_return_routed_experts=true",
        ),
    ],
    indirect=["table"],
    ids=("native-agent-option", "disabled-route-capture"),
)
def test_plan_print_rejects_invalid_native_config(table, name, settings, version, error, selection):
    options = tuple(arg for setting in settings for arg in ("--set", setting))
    result = plan(table, name, *options, version=version)
    assert result.exit_code == 4, (result.output, result.exception)
    issue = json.loads(result.stdout)
    assert issue["verdict"] == "invalid"
    if error is not None:
        assert error in issue["reason"]


@pytest.mark.parametrize(
    ("dataset", "settings", "error"),
    [
        ("fixture-unmapped", (), "Unsupported training datasets with harness graders: fixture-unmapped"),
        (
            "long-loop-smartie-swesmith",
            ("environment.task_sessions.task_spec.harness_by_dataset.long-loop-smartie-swesmith=shellbox",),
            "Pi harness",
        ),
    ],
)
def test_plan_refuses_a_wrapper_selection_without_native_conversion(selection, dataset, settings, error):
    summary_path = Path(selection.path()) / rl_compose.SUMMARY_FILENAME
    summary = json.loads(summary_path.read_text())
    summary["harness_graded_datasets"] = [dataset]
    summary_path.write_text(json.dumps(summary))
    preset = SNOWBALL.by_name["train-medium-agentic"]
    with pytest.raises(click.BadParameter, match=error):
        rl_compose.run_spec(preset, name="rejected-wrapper-selection", tasks=selection, settings=settings)


def test_plan_binds_the_converted_swesmith_selection(selection, tmp_path):
    preset = SNOWBALL.by_name["train-medium-agentic"]
    summary_path = Path(selection.path()) / rl_compose.SUMMARY_FILENAME
    summary = json.loads(summary_path.read_text())
    summary["harness_graded_datasets"] = ["long-loop-smartie-swesmith"]
    summary_path.write_text(json.dumps(summary))
    [converted] = rl.build_experiment(preset, table=SNOWBALL, tasks=selection).runs
    document = yaml.safe_load(materialized_config(converted, str(tmp_path)).launch_config_yaml)
    (training,) = document["inputs"]["train_data"]
    assert training["identity"].startswith(f"{selection.name}-pi-native@")
    assert training["relative_path"] == "train.parquet"


@pytest.fixture
def stored_checkpoint(tmp_path):
    root = tmp_path / "checkpoints" / "previous" / "2026.11.19.1"
    return write_native_checkpoint(root, {})


def write_native_checkpoint(root, launch_document):
    checkpoint = root / "scratch" / "global_step_4"
    checkpoint.mkdir(parents=True)
    launch_document.setdefault("artifacts", {})["checkpoint_root"] = str(checkpoint.parent)
    (root / RESOLVED_LAUNCH_FILENAME).write_text(yaml.safe_dump({"config": launch_document}))
    (checkpoint.parent / "latest_ckpt_global_step.txt").write_text("4")
    return checkpoint


@pytest.fixture
def mochi_with_incomplete_default(tmp_path):
    preset = MOCHI.by_name["train-long"]
    model = preset.model
    root = tmp_path / "model"
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    model = replace(model, step=ArtifactStep.adopt(model.step.name, model.step.version, str(root)))
    return replace(MOCHI, presets=(replace(preset, model=model),))


@pytest.mark.parametrize(
    ("table", "explicit_init"),
    [("snowball", False), ("mochi", True)],
    indirect=["table"],
    ids=["recorded-default", "mochi-init"],
)
def test_resume_inherits_the_source_runs_initializer(
    selection, table, explicit_init, tmp_path, monkeypatch, mochi_with_incomplete_default
):
    if table is MOCHI:
        monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
        preset = replace(mochi_with_incomplete_default.by_name["train-long"], checkpoints="latest")
        table = replace(mochi_with_incomplete_default, presets=(preset,))
    preset = table.by_name["train-long"]
    model_name = "models/alternative"
    model_uri = "gs://fixture-models/alternative"
    tokenizer = {"tokenizer_uri": "gs://fixture-models/tokenizer", "tokenizer_revision": "tokenizer-pin"}
    init = None
    if explicit_init:
        version = rl_compose.RUN_ARTIFACT_VERSION
        write_published_artifact(tmp_path, model_name, version, Artifact, source=model_uri, config=tokenizer)
        monkeypatch.setattr("marin.rl.skyrl.discover_hf_checkpoints", lambda path: [f"{path}/hf"])
        init = rl_compose.published_model(f"{model_name}@{version}", preset=preset)
    [source] = rl.build_experiment(preset, table=table, init=init).runs
    source_config = materialized_config(source, str(tmp_path))
    source_launch = yaml.safe_load(source_config.launch_config_yaml)
    source_model = source_launch["inputs"]["model"]
    if not explicit_init:
        changed = ArtifactStep.adopt("models/changed-default", "2026.11.20.1", "gs://fixture-models/changed-default")
        preset = replace(preset, model=replace(preset.model, step=changed))
    runs = []

    def collect(step):
        runs.append(step)
        return step

    table = replace(table, presets=(replace(preset, then=collect),))
    root = Path(source_config.output.resolved_config_uri).parent
    checkpoint = write_native_checkpoint(root, source_launch)
    (checkpoint / "trainer_state.pt").write_bytes(b"trainer checkpoint")
    monkeypatch.setattr("marin.rl.skyrl.discover_hf_checkpoints", lambda path: [f"{path}/newer-hf"])
    resume_prefix = tmp_path
    if table.model == "mochi":
        resume_prefix = tmp_path / "temporary"
        # A partial scratch artifact must not hide the launch receipt in durable storage.
        (resume_prefix / source.name / source.version).mkdir(parents=True)
        monkeypatch.delenv("MARIN_PREFIX")
        monkeypatch.setattr(rl_compose, "marin_temp_bucket", lambda *_args, **_kwargs: str(resume_prefix))

    resume_args = ("--resume", f"{source.name}@{source.version}")
    composed = []
    if not explicit_init:
        validated_preset_config = rl_gate.validated_preset_config

        def record_composition(*args):
            config = validated_preset_config(*args)
            composed.append(config)
            return config

        monkeypatch.setattr(rl_gate, "validated_preset_config", record_composition)
    planned = plan(table, preset.name, *resume_args)
    assert planned.exit_code == 0, (planned.output, planned.exception)
    assert f"  model: {source_model['identity']}\n" in planned.output
    assert f"  starting_checkpoint: {source.name}/resume/step-4@{source.version}:" in planned.output
    [resumed] = runs
    resumed_config = materialized_config(resumed, str(resume_prefix))
    inputs = yaml.safe_load(resumed_config.launch_config_yaml)["inputs"]
    assert inputs["model"] == source_model
    assert inputs["starting_checkpoint"]["uri"] == str(checkpoint)
    if not explicit_init:
        (planned_config,) = composed
        worker = deepcopy(planned_config)
        runtime = worker["skyrl"].setdefault("runtime", {})
        runtime.update(
            model_source_identity=inputs["model"]["identity"],
            starting_checkpoint_identity=inputs["starting_checkpoint"]["identity"],
        )
        assert rl_gate.config_version(worker) == rl_gate.config_version(planned_config)
        runtime["starting_checkpoint_identity"] = "different-checkpoint"
        with pytest.raises(rl_gate.InvalidComparison, match="starting_checkpoint_identity"):
            rl_gate.config_version(worker)
        return
    assert all(dep.name != model_name for dep in resumed.lower().deps)
    monkeypatch.setattr(rl, "run_skyrl", lambda _config, **_kwargs: None)
    resumed.run(resumed_config)
    inputs = read_run_inputs(str(Path(resumed_config.output.resolved_config_uri).parent))
    assert {key: getattr(inputs.resume.model, key) for key in tokenizer} == tokenizer
    assert (inputs.resume.artifact_name, inputs.resume.artifact_version, inputs.resume.step) == (
        source.name,
        source.version,
        4,
    )


@pytest.mark.parametrize(("step", "has_data"), [(3, False), (5, True)], ids=["incomplete", "uncommitted"])
def test_resume_rejects_steps_that_are_incomplete_or_past_the_commit_marker(
    stored_checkpoint, tmp_path, monkeypatch, step, has_data
):
    preset = SNOWBALL.by_name["train-long"]
    monkeypatch.setattr(rl_compose, "run_prefix", lambda _preset: str(tmp_path))
    source = "checkpoints/previous@2026.11.19.1"
    directory = stored_checkpoint.with_name(f"global_step_{step}")
    directory.mkdir()
    (directory / "trainer_state.pt").touch()
    if has_data:
        (directory / "data.pt").touch()
    with pytest.raises(click.BadParameter, match=f"no committed native checkpoint for .*:{step}"):
        rl_compose.recovery_checkpoint(f"{source}:{step}", preset=preset)


def write_big_mochi_selections(preset, *bindings):
    held_out = rl_compose.selection_artifact(preset.held_out_tasks)
    for binding in bindings:
        name = binding.partition("@")[0]
        definition = json.loads((task_sets.TASK_SETS_DIRECTORY / f"{name}.json").read_text())
        counts = definition["family_limits"]
        target = StoragePath(rl_compose.selection_artifact(binding).path())
        target.mkdirs()
        summary = selection_summary(0)
        summary.update(training_rows=sum(counts.values()), validation_rows=0, training_family_counts=counts)
        summary["recipe"]["exclusions"] = [
            {
                "uri": str(StoragePath(held_out.path()) / "full_validation.parquet"),
                "version": held_out.version,
                "format": "task_spec",
            }
        ]
        (target / "summary.json").write_text(json.dumps(summary))
        write_training_families(target, counts)
        write_fixture_selection_manifest(name, target)


@pytest.mark.usefixtures("source_provenance")
def test_big_mochi_plans_pilot_full_and_resumes_with_more_inference(selection, tmp_path, monkeypatch):
    preset = MOCHI.by_name["big-mochi"]
    monkeypatch.setattr(rl_compose, "artifact_prefix", artifact_prefix)
    monkeypatch.setenv("MARIN_TEMP_PREFIX", "s3://marin-us-east-02a")
    monkeypatch.setattr(rl, "read_skyrl_attempt", lambda _path: None)
    monkeypatch.setattr("rigging.filesystem.buckets._s3_filesystem", lambda *_: MemoryFileSystem())
    marker = StoragePath(preset.model.step.path()) / MODEL_MANIFEST_FILENAME
    fake_s3(monkeypatch, str(marker).removeprefix("s3://"))
    write_big_mochi_selections(preset, preset.tasks, task_sets.task_set_ref("big-mochi-pilot"))

    prefix = "s3://marin-us-east-02a/marin"
    steps = []
    table = replace(MOCHI, presets=(replace(preset, then=lambda step: steps.append(step) or step),))
    pilot_args = ("--tasks", "big-mochi-pilot", "--set", "trainer.max_steps=10")
    for args in (pilot_args, (*pilot_args, "--racks", "3"), ()):
        planned = plan(table, preset.name, *args)
        assert planned.exit_code == 0, (planned.output, planned.exception)
        assert printed_status(planned.stdout)["output"]["root"] == prefix
    pilot, explicit_default, full = steps
    assert pilot.name == explicit_default.name
    assert pilot.name != full.name

    run_output = f"{prefix}/{pilot.name}/{pilot.version}"
    source_launch = yaml.safe_load(materialized_config(pilot, prefix).launch_config_yaml)
    assert source_launch["artifacts"]["checkpoint_root"] == f"{run_output}/checkpoints"
    assert source_launch["artifacts"]["export_root"] == f"{run_output}/exports"
    source_trainer = source_launch["skyrl"]["trainer"]
    assert source_trainer["policy"]["megatron_config"]["output_projection_chunk_size"] == 1024
    assert source_trainer["rollout_buffer"]["groups_per_family"] == {
        "calibforge": 4,
        "if_calendar": 4,
        "ifeval": 4,
        "polaris": 8,
        "reasoning_gym": 3,
        "stem_mcqa_rima": 3,
        "swe_rebench": 4,
        "taskforge": 2,
    }
    # TaskSpec rows default to one turn. The agentic families must get more.
    task_spec = source_launch["skyrl"]["environment"]["task_sessions"]["task_spec"]
    multi_turn = {family for family, settings in task_spec["by_family"].items() if settings["session"]["max_turns"] > 1}
    assert multi_turn == {"swe_rebench", "taskforge"}

    checkpoint = write_native_checkpoint(tmp_path / "source-run", source_launch)
    earlier = checkpoint.parent / "global_step_2"
    earlier.mkdir()
    for path in (earlier, checkpoint):
        (path / "trainer_state.pt").touch()
        (path / "data.pt").touch()

    def stored_launch(path):
        assert str(path) == run_output
        return source_launch

    monkeypatch.setattr(rl_compose, "read_skyrl_launch_config", stored_launch)
    source = f"{pilot.name}@{pilot.version}"
    planned = plan(table, preset.name, "--racks", "10", "--resume", f"{source}:2", *pilot_args)
    assert planned.exit_code == 0, (planned.output, planned.exception)
    lock_path = task_sets.TASK_SETS_DIRECTORY / "big-mochi-pilot.lock.json"
    write_json(lock_path, {**json.loads(lock_path.read_text()), "version": "2026.12.12.1"})
    write_big_mochi_selections(preset, task_sets.task_set_ref("big-mochi-pilot"))
    planned = plan(table, preset.name, "--resume", source, *pilot_args)
    assert planned.exit_code == 0, (planned.output, planned.exception)
    scaled, relocked = steps[-2:]
    scaled_launch = yaml.safe_load(materialized_config(scaled, prefix).launch_config_yaml)
    relocked_launch = yaml.safe_load(materialized_config(relocked, prefix).launch_config_yaml)
    assert scaled_launch["inputs"]["starting_checkpoint"]["uri"] == str(earlier)
    assert relocked_launch["inputs"]["starting_checkpoint"]["uri"] == str(checkpoint)
    assert scaled_launch["inputs"]["train_data"] == source_launch["inputs"]["train_data"]
    assert relocked_launch["inputs"]["train_data"] != source_launch["inputs"]["train_data"]
    scaled_trainer = scaled_launch["skyrl"]["trainer"]
    assert scaled_trainer["placement"] == source_trainer["placement"]
    assert scaled_trainer["policy"]["megatron_config"] == source_trainer["policy"]["megatron_config"]


@pytest.mark.parametrize("source", (None, "same-root", "temporary"), ids=("fresh", "resume", "resume-temp-source"))
def test_mochi_plan_refuses_an_incomplete_default_export(
    selection, stored_checkpoint, source, mochi_with_incomplete_default, tmp_path, monkeypatch
):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    table = mochi_with_incomplete_default
    preset = table.by_name["train-long"]
    model = preset.model
    args = ()
    if source is not None:
        (stored_checkpoint / "trainer_state.pt").write_bytes(b"trainer checkpoint")
        args += ("--resume", "checkpoints/previous@2026.11.19.1", "--checkpoints", "latest")
    if source == "temporary":
        monkeypatch.setenv("MARIN_PREFIX", str(tmp_path / "destination"))
        monkeypatch.setattr(rl_compose, "artifact_prefix", lambda _cluster: str(tmp_path / "durable"))
        monkeypatch.setattr(rl_compose, "marin_temp_bucket", lambda *_args, **_kwargs: str(tmp_path))
    result = plan(table, preset.name, *args, sft_presets=lambda: pytest.fail("loaded unused SFT presets"))
    assert result.exit_code == 4, (result.output, result.exception)
    assert f"{model.step.name}@{model.step.version}" in result.output
    assert "--sft PRESET" in result.output and "--init NAME@VERSION" in result.output


@pytest.mark.usefixtures("source_provenance", "cache_native_compositions")
@pytest.mark.parametrize(
    ("model", "override"),
    [("snowball", True), ("mochi", False), ("mochi", True)],
    ids=("snowball", "mochi-ttl", "mochi-durable"),
)
def test_sft_composition_reenters_its_own_module(selection, monkeypatch, model, override, request):
    module = f"experiments.post_training.{model}_rl"
    if model == "snowball":
        sft = MIXTURE_262K_32NODE
    else:
        sft = request.getfixturevalue("mochi_sft_presets")["bounded" if override else "periodic"]
    argv = (
        "--preset",
        "train-long",
        "--sft",
        sft.name,
        "--version",
        "2026.11.19.1",
        "--run",
        "--checkpoints",
        "latest",
        "--checkpoint-every",
        "5",
        "--export",
        "latest",
        "--priority",
        "production",
    )
    durable = "s3://marin-us-east-08a/marin"
    temporary = "s3://marin-us-east-08a/tmp/ttl=3d"
    prefix = durable if override else temporary
    monkeypatch.delenv("MARIN_TEMP_PREFIX", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    if model == "mochi" and override:
        git_output = rl.git_output

        def checkout_output(args, *other, **kwargs):
            return "f" * 40 if args == ["rev-parse", "HEAD"] else git_output(args, *other, **kwargs)

        monkeypatch.setattr(rl, "git_output", checkout_output)
    if override:
        monkeypatch.setenv("MARIN_PREFIX", durable)
    else:
        monkeypatch.delenv("MARIN_PREFIX", raising=False)
    monkeypatch.setattr(rl_compose, "artifact_prefix", lambda _cluster: durable)
    fake_s3(monkeypatch)
    monkeypatch.setattr(rl, "_status", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(rl, "_launch_issue", lambda *_args: None)
    monkeypatch.setattr(sys, "argv", [module, *argv])
    monkeypatch.delitem(sys.modules, module)
    submitted = []
    watch_deadlines = []

    def follow_detached(entry_module, watch):
        assert entry_module == module
        assert watch.job == "/fixture/sft-then-rl"
        watch_deadlines.append(watch.timeout_seconds)
        return str(Path("/tmp") / "fixture-publication.log")

    monkeypatch.setattr(rl, "_follow_detached", follow_detached)

    def submit(
        entry_module, handles, _max_concurrent, env, *, argv, tags, description, required_secrets, secret_refs=()
    ):
        del secret_refs
        assert entry_module == module
        assert tags == JobTags() and description is None
        assert required_secrets == ()
        assert env["MARIN_PREFIX"] == prefix
        (run,) = handles
        preset = (MOCHI if model == "mochi" else SNOWBALL).by_name["train-long"]
        execution = skyrl_execution(run)
        assert execution is not None
        layout = preset.recipe.layout
        sft_hours = 20 if model == "snowball" else 0
        assert execution.coordinator_timeout_hours == layout.coordinator_timeout_hours + sft_hours
        assert execution.job_timeout_seconds == layout.job_timeout_seconds
        initializer = sft.model(
            coordinator_cluster=preset.recipe.layout.cluster,
            coordinator_prefix=prefix if model == "mochi" else None,
        )
        producer = next(step for step in run.deps if step.name == initializer.step.name)
        assert producer.fingerprint() == initializer.step.fingerprint()
        training = (
            producer
            if model == "snowball"
            else next(dependency for dependency in producer.deps if "train_resources" in dependency.runtime_args)
        )
        resources = training.runtime_args["train_resources"]
        assert resources.target_cluster is None
        assert tuple(resources.regions or ()) == ((ANY_REGION,) if model == "mochi" else ())
        config = materialized_config(run, env["MARIN_PREFIX"])
        document = yaml.safe_load(config.launch_config_yaml)
        assert document["inputs"]["model"]["identity"] == artifact_identity(initializer.step)
        assert document["inputs"]["model"]["uri"] == f"{producer.path(prefix)}/{initializer.relative_path}"
        assert document["inputs"]["model"]["tokenizer_uri"] is None
        assert document["iris"]["priority"] == "production"
        assert document["run"]["export_hf"]
        trainer = document["skyrl"]["trainer"]
        assert trainer["checkpoint_retention"] == "latest"
        assert trainer["callbacks"][0] == {"type": "checkpoint", "save_steps": 5}
        assert "best_checkpoint" not in [callback["type"] for callback in trainer["callbacks"]]
        if model == "mochi":
            assert document["artifacts"]["checkpoint_root"] == f"{run.path(prefix)}/checkpoints"
            assert document["artifacts"]["export_root"] == f"{run.path(prefix)}/exports"
            if override:
                assert training.output_path_prefix == producer.output_path_prefix == prefix
                standalone = sft.recipe.trained(sft.resources, prefix=prefix)
                standalone_revision = materialized_config(standalone.step, prefix)["source_revision"]
                assert env.get("GIT_COMMIT") == standalone_revision
                assert producer.fingerprint() == standalone.step.fingerprint()
                from experiments.grug.moe_hero_ep import sft_recipe  # noqa: PLC0415 - only the Mochi case loads SFT

                with monkeypatch.context() as coordinator:
                    coordinator.setenv("GIT_COMMIT", env["GIT_COMMIT"])
                    coordinator.setattr(sft_recipe, "get_git_commit", lambda: pytest.fail("coordinator has no checkout"))
                    replay = sft.model(coordinator_cluster=preset.recipe.layout.cluster, coordinator_prefix=prefix)
                assert replay.step.fingerprint() == producer.fingerprint()
        submitted.append((run.name, argv))
        return JobName.from_wire("/fixture/sft-then-rl")

    monkeypatch.setattr(rl, "submit_or_run", submit)
    for _ in range(2):
        with pytest.raises(SystemExit) as exit_:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        assert exit_.value.code == 0
    assert submitted == [(submitted[0][0], argv)] * 2
    declared = (MOCHI if model == "mochi" else SNOWBALL).by_name["train-long"].recipe.layout
    assert watch_deadlines == [(declared.coordinator_timeout_hours + (20 if model == "snowball" else 0)) * 3600] * 2


_CUSTOM_DRAFT_BLOCK = {
    "method": "dspark",
    "model": SNOWBALL.by_name["speed-medium"].default_draft.model.model_dump(mode="json"),
    "num_speculative_tokens": 4,
}


@pytest.mark.parametrize(
    "model, name, options, error, mode",
    [
        ("mochi", "train-long", ("--checkpoints", "best"), 'checkpoints="best" requires checkpoint_every', None),
        ("mochi", "train-long", (), "must use s3 storage", "cross-backend"),
        (
            "mochi",
            "train-long",
            ("--resume", "checkpoints/previous@2026.11.19.1"),
            "--resume requires checkpointing",
            None,
        ),
        (
            "snowball",
            "train-long",
            ("--resume", "checkpoints/previous@2026.11.19.1"),
            "source run's retention period",
            "expired",
        ),
        ("snowball", "train-long", ("--resume", "run@1", "--init", "model@1"), "cannot be combined with --init", None),
        (
            "snowball",
            "learning-medium",
            ("--control", "test-batch", "--checkpoints", "latest"),
            "controls use only the preset's default run options",
            None,
        ),
        ("snowball", "train-long", ("--checkpoint-every", "3"), "fall on checkpoint steps", None),
        ("mochi", "big-mochi", ("--racks", "4"), "--racks for big-mochi must be one of 3, 10", None),
        ("snowball", "train-long", ("--racks", "3"), "train-long does not accept --racks", None),
        ("snowball", "train-long", ("--sft", "unknown", "--init", "model@1"), "--sft requires a fresh candidate", None),
        ("snowball", "train-long", ("--sft", "unknown", "--resume", "run@1"), "--sft requires a fresh candidate", None),
        ("snowball", "learning-medium", ("--checkpoints", "latest"), "owns its checkpoint policy", None),
        ("snowball", "learning-medium", ("--checkpoint-every", "1"), "owns its checkpoint policy", None),
        ("snowball", "learning-medium", ("--export", "none"), "owns its checkpoint policy", None),
        ("mochi", "train-long-agentic-curriculum", ("--checkpoint-every", "6"), "owns its checkpoint policy", None),
        ("snowball", "learning-medium", ("--sft", "unknown"), "uses default-model controls", None),
        ("snowball", "train-long", ("--mini", "lite", "--export", "none"), "selects no export", None),
        (
            "snowball",
            "train-long",
            ("--mini-during-run", "--export", "none"),
            "requires periodic checkpoints and --export latest",
            None,
        ),
        (
            "snowball",
            "train-long",
            ("--mini-during-run", "--mini", "lite", "--checkpoints", "latest", "--export", "latest"),
            "uses the full mini at the end",
            None,
        ),
        ("snowball", "speed-short", ("--sft", "unknown"), "does not accept --sft", None),
        (
            "snowball",
            "train-medium-agentic",
            ("--set", "trainer.hf_export_checkpoint=best"),
            "owned by the preset",
            None,
        ),
        (
            "snowball",
            "train-medium-agentic",
            ("--set", "trainer.placement.policy_num_nodes=10"),
            "owned by the preset",
            None,
        ),
        (
            "snowball",
            "train-medium-agentic",
            ("--set", 'trainer.rollout_buffer.groups_per_family={"agentic":32}'),
            "owned by the preset",
            None,
        ),
        (
            "snowball",
            "speed-medium",
            ("--control", "test-batch", "--control-handoff", "batch.json"),
            "requires --control --run",
            None,
        ),
        ("snowball", "speed-medium", ("--control", "test-batch", "--control-handoff="), "provide a nonempty path", None),
        ("snowball", "speed-medium", ("--wait",), "--wait", None),
        ("snowball", "data-short", ("--init", "fixture-model@2026.11.17"), "does not accept --init", "published-init"),
        ("snowball", "learning-medium", (), "AI-judge", "remote-judge"),
        ("snowball", "train-long", ("--init", "model@1"), "Python init and --init", "python-init"),
        ("snowball", "train-long", ("compare",), "Python init", "compare"),
        (
            "snowball",
            "speed-medium",
            ("--set", "trainer.hf_hub_repo_id=org/model"),
            "use the preset's declared owned keys",
            None,
        ),
        ("snowball", "speed-medium", ("--set", "generator.speculative_decoding=null"), "--draft none", None),
        ("snowball", "speed-medium", ("--draft", "typo"), "choose from", None),
        (
            "snowball",
            "speed-medium",
            ("--draft", "none", "--set", f"generator.speculative_decoding={json.dumps(_CUSTOM_DRAFT_BLOCK)}"),
            "select a registered draft",
            None,
        ),
    ],
)
def test_command_refusals(selection, model, name, options, error, mode, request, monkeypatch, capsys, tmp_path):
    table = MOCHI if model == "mochi" else SNOWBALL
    if mode == "expired":
        request.getfixturevalue("stored_checkpoint")
    if mode == "cross-backend":
        monkeypatch.setattr(rl_compose, "artifact_prefix", lambda _cluster: "s3://marin-us-east-02a/marin")
        monkeypatch.setenv("MARIN_PREFIX", "gs://marin-us-central2/fixture")
        monkeypatch.setattr(rl, "read_skyrl_attempt", lambda _path: None)
        storage_exists = StoragePath.exists

        def check_storage(path):
            assert path.scheme != "gs", "planning read from an incompatible storage backend"
            return storage_exists(path)

        monkeypatch.setattr(StoragePath, "exists", check_storage)
    if mode == "published-init":
        write_published_artifact(tmp_path, "fixture-model", "2026.11.17", Artifact, source=str(tmp_path / "model"))
    if mode == "remote-judge":
        summary = Path(rl_compose.selection_artifact(table.by_name[name].tasks).path()) / rl_compose.SUMMARY_FILENAME
        content = json.loads(summary.read_text())
        content["grader_kind_counts"]["train"]["remote_judge"] = 1
        summary.write_text(json.dumps(content))
    if mode == "compare":
        assert rl.main(table, argv=list(options), init=table.by_name[name].model) == 4
        assert error in capsys.readouterr().err
        return
    init = table.by_name[name].model if mode == "python-init" else None
    result = plan(table, name, *options, init=init, sft_presets=lambda: pytest.fail("loaded refused SFT presets"))
    assert result.exit_code == 4 and error in result.output, (result.output, result.exception)


def test_mochi_agentic_plan_collects_attempts(selection, tmp_path, monkeypatch):
    model = MOCHI.by_name["train-medium-agentic"].model
    marker = StoragePath(model.step.path()) / MODEL_MANIFEST_FILENAME
    fake_s3(monkeypatch, str(marker).removeprefix("s3://"))
    monkeypatch.delenv("MARIN_PREFIX", raising=False)
    monkeypatch.delenv("MARIN_TEMP_PREFIX", raising=False)
    scratch = tmp_path / "temporary"
    monkeypatch.setattr(rl_compose, "marin_temp_bucket", lambda *_args, **_kwargs: str(scratch))
    result = plan(MOCHI, "train-medium-agentic")
    assert result.exit_code == 0, (result.output, result.exception)
    status = printed_status(result.stdout)
    resolved = result.stdout.partition("\nResolved versions:\n")[2].split()
    (run,) = status["runs"]
    assert status["output"]["root"] == str(scratch)
    assert f"rl-data/task-health/attempts/by-run/{run['name']}@{run['version']}" in resolved


@pytest.mark.usefixtures("source_provenance")
@pytest.mark.parametrize("scoring", [("--mini", "lite"), ("--mini-during-run", "--checkpoint-every", "1")])
def test_mini_options_mount_evaluation_secrets_in_the_coordinator(selection, tmp_path, monkeypatch, scoring):
    preset = "train-medium-agentic"
    fake_s3(monkeypatch, f"{MOCHI.by_name[preset].model.step.path()}/{MODEL_MANIFEST_FILENAME}".removeprefix("s3://"))
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    mini_secrets = {"OPENROUTER_API_KEY", "DAYTONA_EVAL_API_KEY"}
    for name in mini_secrets | {"DAYTONA_RL_API_KEY", "WANDB_API_KEY"}:
        (tmp_path / name).write_text(name.lower())
    iris = FakeIris(monkeypatch, name="mini-coordinator")
    job = JobName.root(iris.owner, iris.name)
    argv = ("--preset", preset, "--version", rl_compose.RUN_ARTIFACT_VERSION, "--tasks", SELECTION_IDENTITY)
    argv += ("--checkpoints", "latest", "--export", "latest", "--run", *scoring)
    during_run = scoring[0] == "--mini-during-run"
    if during_run:
        selected = replace(MOCHI.by_name[preset], checkpoints="latest", checkpoint_every=1, export="latest")
        (train,) = rl.build_experiment(
            selected, table=MOCHI, tasks=rl_compose.selection_artifact(SELECTION_IDENTITY)
        ).runs
        run_path = Path(train.path(rl_compose.run_prefix(selected)))
        policy = run_path / "policy"
        policy.mkdir(parents=True)
        (policy / "generation_config.json").write_text('{"temperature": 0.6, "top_p": 0.95}')
        write_skyrl_run_record(
            run_path,
            train.name,
            train.version,
            fingerprint=train.fingerprint(),
            attempt_id="cached-mini",
            global_step=3,
            hf_model_uri=str(policy),
        )
        StatusFile(str(run_path), "fixture").write_status(STATUS_SUCCESS)
        assert selected.then is not None
        health = selected.then(train)
        health_path = health.path()
        write_artifact_record(Path(health_path), health.name, health.version, Artifact, fingerprint=health.fingerprint())
        StatusFile(health_path, "fixture").write_status(STATUS_SUCCESS)
        for evaluation in rl_mini.mini_steps(
            SkyRLPolicyModel(train),
            rl_mini.MINI_SERVING["mochi"],
            "full",
            federated_cluster=selected.recipe.layout.cluster,
        ):
            path = evaluation.path()
            result = EvaluationResult(
                path=path, group_id="fixture", records_prefix=str(tmp_path), run_ids=(), results_paths=()
            )
            write_artifact_record(
                Path(path),
                evaluation.name,
                evaluation.version,
                EvaluationResult,
                fingerprint=evaluation.fingerprint(),
                result=result.result_payload(),
            )
            StatusFile(path, "fixture").write_status(STATUS_SUCCESS)
    module = "experiments.post_training.mochi_rl"
    command = rl.command(MOCHI, argv=argv, entry_module=module)
    runner = CliRunner()
    launched = runner.invoke(command, argv)
    assert launched.exit_code == 0, launched.output
    (submission,) = iris.requests
    assert submission["entrypoint"].command == ["python", "-m", module, *argv]
    training_hours = MOCHI.by_name[preset].recipe.layout.coordinator_timeout_hours
    assert submission["timeout"].to_seconds() == (training_hours + (7 if during_run else 6)) * 3600
    environment = submission["environment"]
    assert {name: environment.secrets[name] for name in mini_secrets} == {name: name.lower() for name in mini_secrets}
    assert not mini_secrets & environment.env_vars.keys()
    if during_run:
        with monkeypatch.context() as coordinator, iris_ctx_scope(IrisContext(job, client=iris)):
            for name, value in environment.env_vars.items():
                coordinator.setenv(name, value)
            coordinator.setenv("IRIS_TASK_ID", f"{job}/0")
            try:
                completed = runner.invoke(command, argv)
            finally:
                set_job_info(None)
        assert completed.exit_code == 0, (completed.output, completed.exception)
        saved = run_path / "checkpoint-scores" / "final" / "cached-mini" / "3.json"
        assert json.loads(saved.read_text())["sampling_defaults"] == {"temperature": 0.6, "top_p": 0.95}


@pytest.mark.parametrize(
    "name,learner_hosts,engines,batch_size,calibforge_groups,polaris_groups",
    [
        ("train-long-levanter", 12, 1, 32, 4, 8),
        ("train-long-levanter-3rack", 16, 8, 32, 4, 8),
        ("train-long-levanter-10rack", 16, 36, 128, 16, 31),
    ],
)
@pytest.mark.timeout(180)
def test_levanter_mixed_training_plan(
    selection, source_provenance, name, learner_hosts, engines, batch_size, calibforge_groups, polaris_groups
):
    preset = MOCHI.by_name[name]
    write_big_mochi_selections(preset, preset.tasks)
    panel = StoragePath(rl_compose.selection_artifact(preset.tasks).path())
    experiment = rl.build_experiment(preset, table=MOCHI, validate_plan=True)
    config = experiment.nominal_config
    assert config is not None
    assert config["inputs"]["train_data"][0]["uri"] == str(panel)
    recipe = config["skyrl"]
    trainer = recipe["trainer"]
    generator = recipe["generator"]
    assert trainer["strategy"] == "levanter"
    assert trainer["max_steps"] == 200
    assert trainer["resume_mode"] == "latest"
    callbacks = {callback["type"]: callback for callback in trainer["callbacks"]}
    assert callbacks["checkpoint"]["save_steps"] == 5
    assert callbacks["evaluation"]["eval_steps"] == 10
    # A retry after the last checkpoint may still owe the final evaluation.
    assert callbacks["evaluation"]["eval_on_train_end"]
    assert "hf_model_save" not in callbacks
    assert trainer["placement"]["policy_num_nodes"] == learner_hosts
    assert generator["num_inference_engines"] == engines
    assert generator["inference_engine_expert_parallel_size"] == 16
    assert generator["engine_init_kwargs"]["max_model_len"] == 262_144
    task_spec = recipe["environment"]["task_sessions"]["task_spec"]
    calibforge = task_spec["by_dataset"]["smartie-calibforge-rebuilt"]
    assert calibforge["max_turns"] == generator["max_turns"]
    assert calibforge["total_turn_timeout"] < calibforge["attempt_timeout"]
    groups = trainer["rollout_buffer"]["groups_per_family"]
    available = json.loads((panel / "summary.json").read_text())["training_family_counts"]
    assert set(groups) == set(available)
    assert all(0 < count <= available[family] for family, count in groups.items())
    assert task_spec["task_machine"]["network"] == "deny"
    if engines == 36:
        assert groups["structural"] == 1
        workers = recipe["trajectory_runner"]["rollout_workers"]
        assert workers["num_workers"] == 32 and workers["placement"] == "spread"
        assert recipe["trajectory_runner"]["max_concurrent_training_machine_tasks"] == 512
    assert (groups["calibforge"], groups["polaris"]) == (calibforge_groups, polaris_groups)
    assert sum(groups.values()) == trainer["train_batch_size"] == batch_size
    assert generator["n_samples_per_prompt"] == 8
    (step,) = experiment.runs
    assert preset.output_ttl_days is None
    prefix = artifact_prefix(preset.recipe.layout.cluster)
    first, retry = [yaml.safe_load(materialized_config(step, prefix).launch_config_yaml) for _ in range(2)]
    assert first["run"]["attempt_id"] != retry["run"]["attempt_id"]
    for launch in (first, retry):
        allocation = launch["iris"]["allocation"]
        policy_gpus = learner_hosts * trainer["placement"]["policy_num_gpus_per_node"]
        rollout_gpus = engines * generator["inference_engine_data_parallel_size"]
        assert allocation["num_nodes"] * allocation["gpus_per_node"] == policy_gpus + rollout_gpus
        buffer = launch["skyrl"]["trainer"]["rollout_buffer"]
        assert buffer["groups_per_family"] == groups
        if engines == 36:
            for key in ("max_in_flight", "dispatch_batches", "max_staleness_steps", "refill"):
                assert buffer[key] == trainer["rollout_buffer"][key]
        assert launch["artifacts"]["checkpoint_root"] == str(StoragePath(step.path(prefix)) / "checkpoints")
        assert launch["artifacts"]["resume_checkpoint_count"] == 2
    execution = skyrl_execution(step)
    assert execution is not None and "DAYTONA_RL_API_KEY" in execution.required_env_vars
