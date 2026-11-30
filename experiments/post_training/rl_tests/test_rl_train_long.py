# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner
from finestore.rl.run_records import (
    AttemptRecord,
    read_attempt,
    read_evaluations,
    write_attempt,
)
from iris.client.client import IrisContext, iris_ctx_scope
from iris.cluster.client.job_info import JobInfo, set_job_info
from iris.cluster.types import JobName
from iris.resources.state import JobState
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep
from marin.rl import skyrl as skyrl_api
from marin.rl.skyrl import ArtifactHfModel, SkyRLRun

from experiments.post_training import rl as snowball
from experiments.post_training import rl_compose as recipe
from experiments.post_training import rl_gate as gate
from experiments.post_training import snowball_rl as snowball_model
from experiments.post_training.rl_tests import model_entry_fixture
from experiments.post_training.rl_tests.fixtures import (
    RL_TEST_MARKS,
    append_metrics,
    copy_evaluations,
    edit_receipt,
    fake_iris,
    fake_publication,
    fake_s3,
    printed_status,
    replace_evaluations,
    write_receipt,
    write_skyrl_run_record,
)
from experiments.post_training.rl_tests.fixtures import write_json as _json
from experiments.post_training.skyrl_test_support import read_skyrl_metrics, run_native_test

pytestmark = RL_TEST_MARKS


@pytest.mark.parametrize("recorded_runs", [2], indirect=True, ids=["one-task-per-family"])
def test_train_long_reenters_the_model_module_and_reports_checkpoint_evaluations(
    recorded_runs, preset_table, tmp_path, monkeypatch
):
    preset_version = "5e999999"
    monkeypatch.setattr(gate, "config_version", lambda *_: preset_version)
    preset = snowball_model.SNOWBALL.by_name["train-long"]
    preset = replace(
        preset,
        checkpoints="best",
        export="best",
        checkpoint_every=2,
        evaluations=(replace(preset.evaluations[0], every=2),),
        recipe=replace(preset.recipe, layout=replace(preset.recipe.layout, host_disk="3TB")),
    )
    monkeypatch.setattr(snowball, "_branch_pr_number", lambda provenance: None)
    table = preset_table(preset)
    initializer = ArtifactHfModel(
        ArtifactStep.adopt("tests/python-init", "2026.11.17", "s3://marin-test/models/python-init", kind=Artifact),
        "tests/python-tokenizer",
        "python-tokenizer-revision",
        relative_path="",
    )
    monkeypatch.setenv("WANDB_API_KEY", "test-only-mocked-submission")
    monkeypatch.setenv("HF_TEST_KEY", "test-initializer-credential")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-forward")
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    fake_s3(monkeypatch, "marin-test/models/python-init")
    published_selections = Path(recipe.SELECTION_ROOT)

    def selection_files():
        return {
            path: (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for path in (published_selections, *published_selections.rglob("*"))
        }

    before_launch = selection_files()
    settings = ("trainer.max_steps=3", "trainer.project_name=fixture-project")
    set_args = [arg for setting in settings for arg in ("--set", setting)]
    built = snowball.build_experiment(
        preset, table=table, init=initializer, forward_env=("HF_TEST_KEY",), settings=settings
    )
    source = recorded_runs(preset.name, built.runs[0].name, fingerprint=built.runs[0].fingerprint(), inputs=built.inputs)
    _json(source / "exports/best_checkpoint.json", {"step": 2})
    earlier = read_attempt(str(source / "exports"), "recorded-attempt")
    assert earlier is not None
    linked = earlier.model_copy(update={"issue": 73})
    write_attempt(str(source / "exports"), linked)
    staged = source.with_name("before-native-execution")
    source.rename(staged)
    write_attempt(str(source / "exports"), AttemptRecord(run_id=linked.run_id, attempt_id="earlier", issue=73))
    native_calls = []

    def native(command, *, env_vars=None):
        shutil.copytree(staged, source, dirs_exist_ok=True)
        stored = json.loads((source / "terminal.json").read_text())
        response = stored["result"]
        response["model"] = dict(
            policy_export_uri=str(source / "policy"),
            global_step=3,
            tokenizer_uri="tests/python-tokenizer",
            tokenizer_revision="python-tokenizer-revision",
            checkpoint_root=str(source / "checkpoints"),
            terminal_manifest_uri=str(source / "terminal.json"),
        )
        response_path = tmp_path / "native-response.json"
        _json(response_path, response)
        recorded = run_native_test(
            "cloud.iris.tests.native_record_attempt",
            [str(response_path), *command[command.index("marinskyrl") + 1 :]],
        )
        assert recorded["forward_env"] == ["HF_TEST_KEY"]
        receipt = recorded["receipt"]
        export_root = receipt["config"]["artifacts"]["export_root"]
        completed = read_attempt(export_root, receipt["result"]["attempt_id"])
        assert completed is not None and completed.index is not None
        assert completed.result is not None and completed.result.state == "succeeded"
        assert completed.index.model == table.model and completed.index.preset == preset.name
        assert completed.index.preset_version == preset_version
        assert completed.index.wandb_project == "fixture-project"
        assert completed.native.config["iris"]["allocation"]["disk"] == "3TB"
        assert completed.native.config["inputs"]["model"]["tokenizer_uri"] == "tests/python-tokenizer"
        assert completed.issue is None
        assert snowball.rl_publication.lineage_issue(export_root) == 73
        native_calls.append(command)
        # The fixture supplies metrics and startup writes that normally come from the trainer.
        write_receipt(source, receipt)
        write_attempt(
            export_root,
            AttemptRecord(
                run_id=completed.run_id,
                attempt_id=completed.attempt_id,
                started_at=receipt["result"]["started_at"],
                metrics_started_at=receipt["result"]["started_at"],
                evaluation_storage_version=1,
            ),
        )
        metrics = read_skyrl_metrics(str(source), earlier.attempt_id)
        for row in metrics.values():
            row["attempt_id"] = completed.attempt_id
        append_metrics(source, metrics)
        copy_evaluations(source, earlier.attempt_id, completed.attempt_id)
        return subprocess.CompletedProcess(command, 0, json.dumps(receipt["result"]), "")

    monkeypatch.setattr(skyrl_api, "_run_launcher", native)
    published = []

    fake_publication(monkeypatch, published.append, "http://progress.test")
    arguments = [
        "--preset",
        preset.name,
        "--version",
        recipe.RUN_ARTIFACT_VERSION,
        "--run",
        "--wait",
        "--marina-url",
        "http://127.0.0.1:55777",
        "--max-concurrent",
        "3",
        *set_args,
    ]
    client, job = fake_iris(monkeypatch, "train-coordinator")
    default_module = snowball_model.__name__
    second_entry = "experiments.post_training.mochi_rl"
    mode, coordinator_module = "valid", default_module
    entries = {}

    def invoke_entry(name, patch):
        module_spec = find_spec(name)
        assert module_spec is not None and module_spec.loader is not None
        patch.setattr(sys.modules["__main__"], "__spec__", module_spec)
        return model_entry_fixture.main(entries[name], arguments)

    def submit(**kwargs):
        command = kwargs["entrypoint"].command
        assert command == ["python", "-m", coordinator_module, *arguments]
        if coordinator_module == default_module and mode == "valid" and not native_calls:
            opened = subprocess.run(
                [sys.executable, "-m", snowball_model.__name__, "--help"],
                cwd=recipe.REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            assert "--preset" in opened.stdout and "--wait" in opened.stdout
        environment = kwargs["environment"].env_vars
        if mode != "overlapping-environment-mismatch":
            assert environment["HF_TEST_KEY"] == "test-initializer-credential"
        assert "UNRELATED_SECRET" not in environment
        if mode == "failed-native":
            return SimpleNamespace(job_id=job)
        with monkeypatch.context() as child:
            for key, value in environment.items():
                child.setenv(key, value)
            child.setenv("IRIS_TASK_ID", "/test-user/train-coordinator/0")
            child.setattr(
                "experiments.post_training.rl_publication.publish_result",
                lambda *args: pytest.fail("Coordinator contacted Marina"),
            )
            info = JobInfo(task_id=JobName.from_wire("/test-user/train-coordinator/0"))
            with iris_ctx_scope(IrisContext.from_job_info(info)):
                code = invoke_entry(coordinator_module, child)
            assert code == {"valid": 0, "failed-following": 3}.get(mode, 4)
        set_job_info(None)
        return SimpleNamespace(job_id=job)

    client.submit.side_effect = submit
    client.job.return_value.state_only.side_effect = lambda: JobState.SUCCEEDED if mode == "valid" else JobState.FAILED

    policy_uri = "s3://marin-test/models/python-policy"
    policy_path = tmp_path / "python-policy"
    raw_load = SkyRLRun.raw_load
    monkeypatch.setattr(SkyRLRun, "raw_load", lambda path: raw_load(str(policy_path) if path == policy_uri else path))

    def module(
        name, *, entry_module=None, use_init=True, forward_env=("HF_TEST_KEY",), policy_forward=None, following=False
    ):
        entries[name] = {
            "entry_module": entry_module,
            "use_init": use_init,
            "policy_forward": policy_forward,
            "forward_env": forward_env,
            "source": str(source),
            "policy_path": str(policy_path),
            "policy_uri": policy_uri,
            "following": following,
        }

    @click.command()
    def entry():
        with monkeypatch.context() as driver:
            raise click.exceptions.Exit(invoke_entry(default_module, driver))

    def invoke_with_preflight_stub(command, args=()):
        # Native preflight has its own tests. Use the real composer to create
        # recorded fixtures and inspect the native launch in this test.
        config = earlier.native.config
        with monkeypatch.context() as preflight:
            preflight.setattr(gate, "compose_configs", lambda paths, **_: [config for _ in paths])
            return CliRunner().invoke(command, args)

    for override in (None, second_entry):
        coordinator_module = override or default_module
        module(default_module, entry_module=override)
        if override is not None:
            module(override)
        result = invoke_with_preflight_stub(entry)
        assert result.exit_code == 0, (result.output, result.exception)
        assert "best_checkpoint_step: 2" in result.output and f"{preset.evaluations[0].name}@3/scored" in result.output
        assert "http://127.0.0.1:55777/" in result.output and "test-initializer-credential" not in result.output
    assert len(native_calls) == 1
    assert selection_files() == before_launch
    assert published[-1].optimizer_steps == published[-1].planned_updates == 3
    assert (published[-1].model, published[-1].issue) == ("snowball", 73)

    for mode in (
        "initializer-mismatch",
        "environment-mismatch",
        "overlapping-environment-mismatch",
        "dependency-environment-mismatch",
    ):
        coordinator_module = second_entry
        module(
            default_module,
            entry_module=coordinator_module,
            forward_env=("WANDB_API_KEY",) if mode == "overlapping-environment-mismatch" else ("HF_TEST_KEY",),
            policy_forward=("WANDB_API_KEY",) if mode == "dependency-environment-mismatch" else None,
        )
        module(
            coordinator_module,
            use_init=mode != "initializer-mismatch",
            forward_env=() if mode in {"environment-mismatch", "overlapping-environment-mismatch"} else ("HF_TEST_KEY",),
            policy_forward=() if mode == "dependency-environment-mismatch" else None,
        )
        result = invoke_with_preflight_stub(entry)
        assert result.exit_code == 3, (result.output, result.exception)
        assert "test-initializer-credential" not in result.output and len(native_calls) == 1

    mode, coordinator_module = "failed-following", default_module
    module(coordinator_module, following=True)
    result = invoke_with_preflight_stub(entry)
    assert result.exit_code == 3 and "post_run_error:" in result.output, (result.output, result.exception)

    completed_id = published[-1].attempt_id
    assert completed_id != earlier.attempt_id
    evaluations = read_evaluations(str(source / "exports"), attempt_id=completed_id, evaluation="eval/")
    replace_evaluations(
        source,
        [
            row.model_copy(
                update={
                    "answers": [answer.model_copy(update={"error_treatment": "passthrough"}) for answer in row.answers]
                }
            )
            for row in evaluations
            if row.step != 2
        ],
    )
    (source / "exports/best_checkpoint.json").unlink()
    with edit_receipt(source) as receipt:
        receipt["result"]["model"] = None
    step = built.runs[0]
    write_skyrl_run_record(
        source, step.name, step.version, fingerprint=step.fingerprint(), global_step=None, attempt_id=completed_id
    )
    planning_args = ["--preset", preset.name, "--version", recipe.RUN_ARTIFACT_VERSION, *set_args]
    result = invoke_with_preflight_stub(
        snowball.command(table, argv=tuple(planning_args), init=initializer, forward_env=("HF_TEST_KEY",)),
        planning_args,
    )
    assert result.exit_code == 1, (result.output, result.exception)
    [status] = printed_status(result.stdout)["runs"]
    assert status["best_checkpoint_step"] == "none eligible"
    facts = {fact["name"]: fact for fact in status["evaluation_invariants"]}
    assert not facts[f"{preset.evaluations[0].name}/step-2/answers_complete"]["holds"]
    assert not facts[f"{preset.evaluations[0].name}/task_coverage"]["holds"]

    mode, coordinator_module = "valid", default_module
    module(coordinator_module)
    resumed = invoke_with_preflight_stub(entry)
    assert resumed.exit_code == 1 and len(native_calls) == 1, (resumed.output, resumed.exception)
    assert "best_checkpoint_step: none eligible" in resumed.output

    replace_evaluations(source, evaluations)

    live_preset = replace(preset, checkpoints="none", checkpoint_every=None, export="none")
    live = snowball.build_experiment(
        live_preset, table=table, init=initializer, forward_env=("HF_TEST_KEY",), settings=settings
    )
    assert live.runs[0].name != built.runs[0].name
    with monkeypatch.context() as live_record:
        live_record.setattr(snowball_model, "SNOWBALL", replace(table, presets=(live_preset,)))
        recorded_runs(preset.name, live.runs[0].name, fingerprint=live.runs[0].fingerprint(), inputs=live.inputs)
    live_args = [*planning_args, "--checkpoints", "none", "--checkpoint-every", "0", "--export", "none"]
    result = invoke_with_preflight_stub(
        snowball.command(table, argv=tuple(live_args), init=initializer, forward_env=("HF_TEST_KEY",)), live_args
    )
    assert result.exit_code == 1, (result.output, result.exception)
    facts = {
        fact["name"]: fact for row in printed_status(result.stdout)["runs"] for fact in row["evaluation_invariants"]
    }
    assert not facts[f"{preset.evaluations[0].name}/step-2/answers_complete"]["holds"]

    mode, coordinator_module = "failed-native", default_module
    module(default_module)
    with edit_receipt(source) as receipt:
        receipt["result"]["state"] = "failed"
    result = invoke_with_preflight_stub(entry)
    assert result.exit_code == 3 and published[-1].status == "failed", (result.output, result.exception)
