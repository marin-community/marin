"""Behavior tests for config-native checkpoint export derivation."""

import json
import shlex
import subprocess
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np
from safetensors.numpy import save
from omegaconf import OmegaConf, open_dict

from iris.rpc import job_pb2

from cloud.iris import export_hf_checkpoint, launch
from cloud.iris.artifacts import CHECKPOINT_MARKER_FILENAME
from cloud.iris.export_hf_checkpoint import (
    ExportJobSpec,
    _run_export,
    checkpoint_export_launch_config,
)
from cloud.iris.iris_backend import IrisBackend
from marinskyrl.model_manifest import write_local_model_manifest
from cloud.iris.launch_config import derive_launch_topology, load_launch_config, validate_launch_config
from cloud.iris.tests.launch_config_fixtures import raw_launch_config
from cloud.iris.role_plan import derive_num_nodes, derive_policy_export_role_plan, derive_role_plan
from cloud.iris.runtime_environment import CHECKPOINT_EXPORT_ENTRYPOINT, RuntimeProfile
from skyrl_train.callbacks.base import CallbackHandler, TrainerControl, TrainerState
from skyrl_train.callbacks.builtin import HFModelSaveCallback
from skyrl_train.config.utils import get_default_config
from skyrl_train.hf_export import (
    protected_hf_export_steps,
    read_hf_export_request,
    score_export_lease_path,
    write_hf_export_request,
)
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.hf_export_schema import HFExportRequest, HFExportStatus
from marinskyrl.checkpoint_paths import policy_export_path, selected_export_checkpoint
from skyrlrecipe import RecipePatch
from skyrlrecipe.sections import Trainer


def _training_config():
    return OmegaConf.create(
        {
            "run": {"id": "run", "attempt_id": "attempt", "mode": "train", "export_hf": True},
            "runtime": {"entrypoint": "skyrl_train.entrypoints.main_base", "profile": "megatron"},
            "iris": {
                "job_name": "run",
                "allocation": {"num_nodes": 2, "gpus_per_node": 8, "gpu_variant": "H100"},
            },
            "ray": {"rendezvous_dir": "s3://run/training/rendezvous"},
            "artifacts": {
                "checkpoint_root": "s3://run/checkpoints",
                "export_root": "s3://run/exports",
                "attempts_root": "s3://run/attempts",
                "resolved_config_uri": "s3://run/resolved.yaml",
                "terminal_manifest_uri": "s3://run/terminal.json",
                "trace_jobs_root": "s3://run/trace_jobs",
            },
            "skyrl": {
                "trainer": {
                    "strategy": "megatron",
                    "placement": {"policy_num_nodes": 2, "policy_num_gpus_per_node": 8},
                    "policy": {"model": {"path": "Qwen/Qwen3-8B"}},
                },
                "generator": {"inference_engine_tensor_parallel_size": 1},
                "model_num_attention_heads": 8,
            },
        }
    )


def _request() -> HFExportRequest:
    return HFExportRequest(
        step=7,
        checkpoint_base_path="s3://run/checkpoints",
        checkpoint_path="s3://run/checkpoints/global_step_7",
        export_path="s3://run/exports",
        model_path="Qwen/Qwen3-8B",
        num_nodes=1,
        gpus_per_node=4,
    )


def _spec(request: HFExportRequest) -> ExportJobSpec:
    return ExportJobSpec(
        request=request,
        cluster="cw-rno2a",
        priority="batch",
        gpu_variant="H100",
        job_name="run-export",
        timeout=7200,
        no_wait=False,
        launch_config_path="/tmp/export.yaml",
    )


@pytest.mark.parametrize(("transport", "private"), [("broadcast", True), ("expert_block", False)])
def test_checkpoint_export_config_carries_request_fields_as_data(tmp_path: Path, transport: str, private: bool) -> None:
    raw = raw_launch_config()
    raw["iris"]["allocation"]["gpus_per_node"] = 4
    raw["skyrl"]["trainer"]["placement"]["policy_num_gpus_per_node"] = 4
    raw["skyrl"]["trainer"]["policy"] = {
        "megatron_config": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "expert_model_parallel_size": 4,
        }
    }
    raw["skyrl"]["generator"].update(
        weight_sync_transport=transport,
        expert_block_sync={"verify": True},
        num_inference_engines=1,
        inference_engine_data_parallel_size=4,
        inference_engine_expert_parallel_size=4,
        engine_init_kwargs={"kernel_config": {"moe_backend": "triton"}},
    )
    raw["skyrl"]["trainer"].update(RecipePatch(trainer=Trainer(hf_hub_repo_id="org/model")).to_skyrl()["trainer"])
    path = tmp_path / "training.yaml"
    OmegaConf.save(OmegaConf.create(raw), path)
    parser = export_hf_checkpoint.argument_parser()
    args = [
        "--launch-config", str(path), "--ckpt_path", "s3://run/checkpoints", "--step", "7",
        "--model_path", "Qwen/Qwen3-8B", "--num-nodes", "1", "--gpus-per-node", "4",
        "--gpu-variant", "H100", "--hf-hub-repo-id", "org/model", "--hf-hub-revision", "release",
    ]
    if private:
        args.append("--hf-hub-private")
    spec = export_hf_checkpoint.manual_spec(parser.parse_args(args), parser)
    request = spec.request
    config = load_launch_config(spec.launch_config_path)
    topology = validate_launch_config(config)
    assert (topology.num_nodes, topology.gpus_per_node) == (request.num_nodes, request.gpus_per_node)

    assert config.run.mode == "checkpoint_export"
    assert config.runtime.entrypoint == "skyrl_train.entrypoints.checkpoint_export"
    assert config.runtime.profile == "megatron-export"
    assert config.iris.timeout == 7200
    assert config.iris.allocation.gpu_variant == "H100"
    assert config.ray.rendezvous_dir == "s3://runs/smoke/attempts/export-7/rendezvous"
    assert config.skyrl.trainer.placement.policy_num_nodes == 1
    assert config.skyrl.trainer.placement.policy_num_gpus_per_node == 4
    assert (request.hf_hub_repo_id, request.hf_hub_private, request.hf_hub_revision) == ("org/model", private, "release")
    assert OmegaConf.to_container(config.skyrl.checkpoint_export) == {
        "step": request.step,
        "checkpoint_path": request.checkpoint_path,
        "export_root": request.export_path,
    }
    alternate = export_hf_checkpoint.manual_spec(
        parser.parse_args([*args, "--export_path", "s3://run/alternate-exports"]), parser
    )
    assert alternate.launch_config_path != spec.launch_config_path
    assert load_launch_config(spec.launch_config_path).artifacts.export_root == request.export_path
    assert load_launch_config(alternate.launch_config_path).artifacts.export_root == "s3://run/alternate-exports"


def test_checkpoint_export_config_preserves_saved_policy_geometry_on_whole_nodes() -> None:
    request = _request()
    spec = replace(_spec(request), allocation_gpus_per_node=8)

    config = checkpoint_export_launch_config(_training_config(), request, spec)

    assert config.iris.allocation.gpus_per_node == 8
    assert config.skyrl.trainer.placement.policy_num_gpus_per_node == 4
    assert config.runtime.entrypoint == CHECKPOINT_EXPORT_ENTRYPOINT
    assert config.runtime.profile == RuntimeProfile.MEGATRON_EXPORT.value


def test_checkpoint_export_allocation_excludes_unequal_reference_pool() -> None:
    training = OmegaConf.merge(
        _training_config(),
        {
            "iris": {"allocation": {"cpu": 16, "memory": "128GB", "disk": "256GB"}},
            "skyrl": {
                "trainer": {
                    "placement": {
                        "colocate_all": False,
                        "colocate_policy_ref": False,
                        "policy_num_nodes": 15,
                        "ref_num_nodes": 8,
                        "ref_num_gpus_per_node": 8,
                    },
                    "algorithm": {"policy_loss_type": "ftpo"},
                    "train_batch_size": 16,
                    "policy_mini_batch_size": 16,
                    "micro_train_batch_size_per_gpu": 2,
                },
                "generator": {
                    "backend": "vllm",
                    "run_engines_locally": True,
                    "num_inference_engines": 8,
                    "n_samples_per_prompt": 1,
                },
            },
        },
    )
    request = replace(_request(), num_nodes=15, gpus_per_node=8)
    export = checkpoint_export_launch_config(training, request, _spec(request))

    allocation = derive_launch_topology(OmegaConf.to_container(export, resolve=True))

    assert allocation.num_nodes * allocation.gpus_per_node == 120
    export_plan = derive_policy_export_role_plan(OmegaConf.to_container(export.skyrl, resolve=True))
    assert [claim.role_id for claim in export_plan.claims] == ["policy"]
    assert derive_num_nodes(export_plan) == 15
    training_plan = derive_role_plan(OmegaConf.to_container(training.skyrl, resolve=True))
    assert training_plan.claim("reference").num_nodes == 8
    assert derive_num_nodes(training_plan) == 24


def test_nested_export_keeps_parent_response_stream_clean(capfd) -> None:
    request = _request()
    spec = replace(_spec(request), no_wait=True)

    _run_export(spec, ["echo", "nested export response"])

    captured = capfd.readouterr()
    assert "nested export response" not in captured.out
    assert "nested export response" in captured.err


def test_nested_export_reads_cluster_config_relative_to_parent_launch(tmp_path: Path, monkeypatch) -> None:
    cluster_config = tmp_path / "lib/iris/config/cw-rno2a.yaml"
    cluster_config.parent.mkdir(parents=True)
    cluster_config.write_text("platform:\n  coreweave:\n    kube_context: export-cluster\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TEST_KEY", "test-export-credential")
    document = raw_launch_config()
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "global_step_7"
    checkpoint.mkdir(parents=True)
    (checkpoints / CHECKPOINT_MARKER_FILENAME).write_text("7\n")
    document["iris"]["cluster_config"] = "lib/iris/config/cw-rno2a.yaml"
    document["skyrl"]["trainer"]["hf_export_checkpoint"] = "latest"
    for name, value in (("checkpoint_root", checkpoints), ("export_root", tmp_path / "exports")):
        document["artifacts"][name] = str(value)
    path = tmp_path / "training.yaml"
    OmegaConf.save(OmegaConf.create(document), path)
    request = replace(
        _request(),
        checkpoint_base_path=str(checkpoints),
        checkpoint_path=str(checkpoint),
        export_path=str(tmp_path / "exports"),
    )
    write_hf_export_request(request)
    output = tmp_path / "resolved-cluster.json"

    def child_export(command, *, stdout):
        args = launch.create_parser().parse_args(command[3:])
        assert tuple(args.forward_env) == ("HF_TEST_KEY",)
        config = load_launch_config(args.config)
        cluster = OmegaConf.to_container(OmegaConf.load(config.iris.cluster_config), resolve=True)
        output.write_text(json.dumps(cluster))
        assert "test-export-credential" not in args.config.read_text()
        assert "test-export-credential" not in " ".join(command)
        export = Path(policy_export_path(config.artifacts.export_root, request.step))
        export.mkdir(parents=True)
        (export / "model.safetensors").write_bytes(save({"weight": np.ones(1, dtype=np.float32)}))
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            (export / name).write_text("{}")
        write_local_model_manifest(export)
        return 0

    monkeypatch.setattr(export_hf_checkpoint.subprocess, "call", child_export)
    IrisBackend(forward_env=("HF_TEST_KEY",)).export_terminal_policy(path)
    assert read_hf_export_request(str(checkpoint)).status is HFExportStatus.COMPLETE
    assert json.loads(output.read_text())["platform"]["coreweave"]["kube_context"] == "export-cluster"


def test_export_selection_distinguishes_best_saved_step_from_latest(tmp_path: Path) -> None:
    (tmp_path / "best_checkpoint.json").write_text(json.dumps({"step": 15, "model_format": "native"}))
    assert selected_export_checkpoint(str(tmp_path), "best", 20).step == 15
    assert selected_export_checkpoint(str(tmp_path), "latest", 20).step == 20


def test_export_selection_requires_the_best_initializer_uri(tmp_path: Path) -> None:
    (tmp_path / "best_checkpoint.json").write_text(json.dumps({"step": 0, "model_format": "hf"}))
    with pytest.raises(ValueError, match="initializer HF model URI"):
        selected_export_checkpoint(str(tmp_path), "best", 20)


@pytest.mark.parametrize("mode", ["export", "dry-run", "missing", "initializer", "complete", "failed"])
def test_recovery_exports_the_best_checkpoint_without_a_terminal_request(tmp_path, monkeypatch, capsys, mode):
    checkpoints, exports = tmp_path / "checkpoints", tmp_path / "exports"
    for step in (15, 20):
        checkpoint = checkpoints / f"global_step_{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.pt").write_bytes(b"complete")
    (checkpoints / CHECKPOINT_MARKER_FILENAME).write_text("20")
    initial_model = "s3://models/sft/policy"
    if mode != "missing":
        selection = {"step": 15, "model_format": "native"}
        if mode == "initializer":
            selection = {"step": 0, "model_format": "hf", "model_uri": initial_model}
        (checkpoints / "best_checkpoint.json").write_text(json.dumps(selection))
    document = raw_launch_config()
    document["artifacts"].update(checkpoint_root=str(checkpoints), export_root=str(exports))
    path = tmp_path / "training.yaml"
    OmegaConf.save(OmegaConf.create(document), path)
    if mode in ("complete", "failed"):
        foreign = str(tmp_path / "checkpoint-scores" / "old-attempt" / "exports")
        request = HFExportRequest.from_trainer(
            load_launch_config(path).skyrl.trainer, step=15, checkpoint_root=str(checkpoints), export_root=foreign
        ).with_status(HFExportStatus(mode))
        write_hf_export_request(request)
        if mode == "complete":
            _write_verified_policy(Path(policy_export_path(foreign, 15)))

    def child_export(command, *, stdout):
        args = launch.create_parser().parse_args(command[3:])
        config = load_launch_config(args.config)
        policy = Path(policy_export_path(config.artifacts.export_root, config.skyrl.checkpoint_export.step))
        _write_verified_policy(policy)
        return 0

    monkeypatch.setattr(export_hf_checkpoint.subprocess, "call", child_export)
    argv = ["export_hf_checkpoint", "--launch-config", str(path), "--recover-best"]
    if mode == "dry-run":
        argv.append("--dry-run")
    monkeypatch.setattr("sys.argv", argv)
    if mode == "missing":
        with pytest.raises(ValueError, match="No best checkpoint record"):
            export_hf_checkpoint.main()
    else:
        export_hf_checkpoint.main()
    request = read_hf_export_request(str(checkpoints / "global_step_15"))
    if mode in ("export", "complete", "failed"):
        assert request.status is HFExportStatus.COMPLETE
        assert request.export_path == str(exports)
        assert not (exports / "global_step_20").exists()
        policy = Path(policy_export_path(str(exports), 15))
        (policy / "model.safetensors").unlink()
        with pytest.raises(ValueError, match="completed request has no verified policy export"):
            export_hf_checkpoint.main()
        assert read_hf_export_request(str(checkpoints / "global_step_15")) == request
    else:
        assert not exports.exists()
        assert request is None
        if mode == "dry-run":
            assert "cloud.iris.launch" in capsys.readouterr().out
        elif mode == "initializer":
            assert initial_model in capsys.readouterr().out


def _write_verified_policy(export: Path) -> None:
    export.mkdir(parents=True)
    (export / "model.safetensors").write_bytes(save({"weight": np.ones(1, dtype=np.float32)}))
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (export / name).write_text("{}")
    write_local_model_manifest(export)


@pytest.mark.parametrize("outcome", ["success", "failure", "terminal-request", "terminal-export", "uncommitted"])
def test_checkpoint_step_protects_retained_checkpoint(tmp_path, monkeypatch, capsys, outcome):
    checkpoints, stock = tmp_path / "checkpoints", tmp_path / "stock" / "exports"
    for step in (17, 20):
        checkpoint = checkpoints / f"global_step_{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.pt").write_bytes(b"complete")
        (checkpoint / "data.pt").touch()
    (checkpoints / CHECKPOINT_MARKER_FILENAME).write_text("16" if outcome == "uncommitted" else "20")
    checkpoint = str(checkpoints / "global_step_17")
    document = raw_launch_config()
    run_output = tmp_path / "training-run"
    document["artifacts"].update(
        checkpoint_root=str(checkpoints), export_root=str(stock), resolved_config_uri=str(run_output / "resolved.yaml")
    )
    training = tmp_path / "training.json"
    training.write_text(json.dumps(document))
    root = run_output / "checkpoint-scores" / document["run"]["attempt_id"]
    output = str(root / "exports")
    policy = Path(policy_export_path(output, 17))
    if outcome == "terminal-export":
        _write_verified_policy(Path(policy_export_path(str(stock), 17)))
    stock_request = export_hf_checkpoint._training_export_request(load_launch_config(training), 17)
    if outcome == "success":
        lease = Path(score_export_lease_path(checkpoint))
        lease.parent.mkdir()
        lease.write_text('{"worker_id":"abandoned","timestamp":0}')

    def child_export(command, *, stdout):
        assert outcome not in ("terminal-export", "uncommitted")
        config = load_launch_config(launch.create_parser().parse_args(command[3:]).config)
        assert config.skyrl.checkpoint_export.step == 17
        assert config.artifacts.export_root == output
        assert Path(config.ray.rendezvous_dir) == root / "export-attempts/export-17/rendezvous"
        assert protected_hf_export_steps(str(checkpoints)) == {17}
        assert read_hf_export_request(checkpoint) is None
        if outcome == "success":
            with pytest.raises(export_hf_checkpoint.ExportFailed, match="already in progress"):
                export_hf_checkpoint.export_checkpoint_step(training, 17, output)
        if outcome == "failure":
            return 2
        if outcome == "terminal-request":
            terminal_job = export_hf_checkpoint._export_job_spec(load_launch_config(training), stock_request)
            assert config.iris.job_name != terminal_job.job_name
            write_hf_export_request(stock_request)
        _write_verified_policy(policy)
        return 0

    monkeypatch.setattr(export_hf_checkpoint.subprocess, "call", child_export)
    monkeypatch.setattr(
        "sys.argv",
        ["export_hf_checkpoint", "--launch-config", str(training), "--checkpoint-step", "17", "--export_path", output],
    )
    if outcome == "failure":
        with pytest.raises(subprocess.CalledProcessError):
            export_hf_checkpoint.main()
    elif outcome == "uncommitted":
        with pytest.raises(ValueError, match="No committed checkpoint"):
            export_hf_checkpoint.main()
    else:
        export_hf_checkpoint.main()
        expected = policy_export_path(str(stock), 17) if outcome == "terminal-export" else str(policy)
        assert capsys.readouterr().out.strip() == expected
    request = read_hf_export_request(checkpoint)
    if outcome == "terminal-export":
        assert request is None and not policy.exists()
    elif outcome == "terminal-request":
        assert request.export_path == str(stock) and request.status is HFExportStatus.PENDING
    else:
        assert request is None
        assert policy.exists() is (outcome == "success")
        assert not protected_hf_export_steps(str(checkpoints))
    if outcome == "success":
        (Path(checkpoint) / "trainer_state.pt").unlink()
        assert export_hf_checkpoint.export_checkpoint_step(training, 17, output) == str(policy)


def _native_checkpoint(tmp_path, latest_step, *, revision="a" * 40, writer_step=17):
    checkpoints, stock = tmp_path / "checkpoints", tmp_path / "stock" / "exports"
    for step in (17, 20):
        checkpoint = checkpoints / f"global_step_{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.pt").write_bytes(b"complete")
        (checkpoint / "data.pt").touch()
    (checkpoints / CHECKPOINT_MARKER_FILENAME).write_text(str(latest_step))
    checkpoint = str(checkpoints / "global_step_17")
    document = raw_launch_config()
    run_output = tmp_path / "training-run"
    document["artifacts"].update(
        checkpoint_root=str(checkpoints), export_root=str(stock), resolved_config_uri=str(run_output / "resolved.yaml")
    )
    document["runtime"].update(profile="levanter", entrypoint="experiments.post_training.mochi_levanter.training_driver")
    document["skyrl"]["entrypoint"] = "levanter_train"
    document["skyrl"]["trainer"]["strategy"] = "levanter"
    document["iris"]["priority"] = "production"
    document["iris"]["allocation"].update(num_nodes=2, gpus_per_node=4)
    document["skyrl"]["trainer"]["placement"].update(colocate_all=False, policy_num_gpus_per_node=4)
    document["skyrl"]["generator"].update(
        weight_sync_transport="expert_block",
        expert_block_sync={"verify": True},
        num_inference_engines=1,
        inference_engine_data_parallel_size=4,
        inference_engine_expert_parallel_size=4,
        engine_init_kwargs={"moe_backend": "triton"},
    )
    document["run"]["index"] = {"source_revision": revision}
    document["inputs"]["model"]["tokenizer_revision"] = "b" * 40
    training = tmp_path / "training.json"
    training.write_text(json.dumps(document))
    writer = Path(checkpoint) / "policy" / "learner_writer.json"
    writer.parent.mkdir()
    writer.write_text(json.dumps({"step": writer_step, "attempt_id": "saved-writer"}))
    return training, checkpoint


@pytest.mark.parametrize(("revision", "writer_step", "message"), [
    ("ab1234", 17, "source_revision must be a 40-character"),
    ("a" * 40, 16, "Invalid learner writer"),
])
def test_native_export_rejects_inconsistent_provenance(tmp_path, revision, writer_step, message):
    training, checkpoint = _native_checkpoint(tmp_path, 20, revision=revision, writer_step=writer_step)
    with pytest.raises(ValueError, match=message):
        export_hf_checkpoint.export_checkpoint_step(training, 17, str(tmp_path / "export"))
    assert not Path(score_export_lease_path(checkpoint)).exists()


@pytest.mark.parametrize("outcome", ["retained", "terminal", "terminal-failure"])
def test_native_export_uses_committed_writer_and_holds_lease(tmp_path, monkeypatch, capsys, outcome):
    terminal = outcome != "retained"
    training, checkpoint = _native_checkpoint(tmp_path / "training run", 17 if terminal else 20)
    checkpoints = Path(checkpoint).parent
    request = export_hf_checkpoint._training_export_request(load_launch_config(training), 17)
    output = str(tmp_path / "scores")
    policy = Path(policy_export_path(request.export_path if terminal else output, 17))
    if terminal:
        write_hf_export_request(request)
        export_hf_checkpoint.export_terminal_policy(training, dry_run=True)
        preview = shlex.split(capsys.readouterr().out.splitlines()[-1])[1:]

    def submit(*, entrypoint, priority_band, **_):
        assert priority_band == job_pb2.PRIORITY_BAND_PRODUCTION
        argv = entrypoint.command
        if terminal:
            assert preview == list(argv)
        options = dict(zip(argv[3::2], argv[4::2], strict=True))
        assert options["--checkpoint"] == f"{checkpoint}/policy/attempt-saved-writer/step-17"
        assert (options["--destination"], options["--step"], options["--source-revision"]) == (
            str(policy), "17", "a" * 40,
        )

        def wait(**_):
            assert protected_hf_export_steps(str(checkpoints)) == {17}
            if terminal:
                assert read_hf_export_request(checkpoint).status is HFExportStatus.IN_PROGRESS
            if outcome == "terminal-failure":
                return SimpleNamespace(state=export_hf_checkpoint.JobState.FAILED)
            _write_verified_policy(policy)
            return SimpleNamespace(state=export_hf_checkpoint.JobState.SUCCEEDED)

        return SimpleNamespace(job_id="cpu-export", wait=wait)

    @contextmanager
    def submission_client(*_):
        yield SimpleNamespace(submit=submit), None

    monkeypatch.setattr(export_hf_checkpoint, "submission_client", submission_client)

    if outcome == "terminal-failure":
        with pytest.raises(export_hf_checkpoint.ExportFailed, match="ended in FAILED"):
            export_hf_checkpoint.export_terminal_policy(training)
        assert read_hf_export_request(checkpoint).status is HFExportStatus.PENDING
    elif terminal:
        export_hf_checkpoint.export_terminal_policy(training)
        assert read_hf_export_request(checkpoint).status is HFExportStatus.COMPLETE
        assert policy.exists()
    else:
        assert export_hf_checkpoint.export_checkpoint_step(training, 17, output) == str(policy)
        assert read_hf_export_request(checkpoint) is None
        assert policy.exists()
    expected_protection = {17} if outcome == "terminal-failure" else set()
    assert protected_hf_export_steps(str(checkpoints)) == expected_protection


@pytest.mark.parametrize(("selection", "expected_step", "private"), [("best", 15, False), ("latest", 20, True)])
def test_trainer_records_export_request_for_selected_checkpoint(tmp_path: Path, selection, expected_step, private) -> None:
    config = get_default_config()
    config.trainer.ckpt_path = str(tmp_path / "checkpoints")
    config.trainer.export_path = str(tmp_path / "exports")
    config.trainer.hf_export_checkpoint = selection
    config.trainer.export_hf_artifact = True
    trainer_recipe = Trainer(hf_hub_repo_id="org/model")
    if private:
        trainer_recipe = trainer_recipe.replace(hf_hub_private=True)
    with open_dict(config.trainer):
        config.trainer.merge_with(RecipePatch(trainer=trainer_recipe).to_skyrl()["trainer"])
    config.trainer.policy.model.path = "org/policy"
    root = Path(config.trainer.ckpt_path)
    for step in (15, 20):
        checkpoint = root / f"global_step_{step}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.pt").write_bytes(b"complete")
    (root / "best_checkpoint.json").write_text(json.dumps({"step": 15, "model_format": "native"}))
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = config
    trainer.global_step = 20
    trainer.all_timings = {}
    selected = root / f"global_step_{expected_step}"
    if selection == "latest":
        write_hf_export_request(HFExportRequest.from_trainer(
            config.trainer, step=expected_step, checkpoint_root=str(root), export_root=str(tmp_path / "scoring-exports")
        ).with_status(HFExportStatus.COMPLETE))
    trainer.handle_hf_export()
    request = read_hf_export_request(str(selected))
    assert request is not None
    assert request.step == expected_step
    assert request.checkpoint_path == str(selected)
    assert request.export_path == config.trainer.export_path
    assert request.status is HFExportStatus.PENDING
    assert request.model_path == "org/policy"
    assert request.hf_hub_repo_id == "org/model"
    assert request.hf_hub_private is private
    other_step = 20 if expected_step == 15 else 15
    assert read_hf_export_request(str(root / f"global_step_{other_step}")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("best_metadata", "expected_error"),
    [
        (None, None),
        ({"step": 0, "model_format": "hf"}, ValueError),
        ({"step": 15, "model_format": "native"}, None),
    ],
)
async def test_best_export_waits_until_train_end(tmp_path: Path, best_metadata, expected_error) -> None:
    config = get_default_config()
    config.trainer.ckpt_path = str(tmp_path)
    config.trainer.export_path = str(tmp_path / "exports")
    config.trainer.hf_export_checkpoint = "best"
    config.trainer.policy.model.path = "org/policy"
    if best_metadata is not None:
        (tmp_path / "best_checkpoint.json").write_text(json.dumps(best_metadata))
        if best_metadata["model_format"] == "native":
            checkpoint = tmp_path / "global_step_15"
            checkpoint.mkdir()
            (checkpoint / "trainer_state.pt").write_bytes(b"complete")
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = config
    trainer.global_step = 10
    trainer.all_timings = {}
    trainer.all_metrics = {}
    trainer.num_steps_per_epoch = 20
    trainer.total_training_steps = 20
    trainer.eval_dataset = None
    trainer.colocate_all = False
    trainer._control = TrainerControl()
    trainer.callback_handler = CallbackHandler([HFModelSaveCallback(save_steps=10)])
    state = TrainerState(global_step=10, epoch=0, total_steps=20, num_steps_per_epoch=20)

    await trainer._run_step_end_callbacks(state)

    assert not list(tmp_path.glob("global_step_*/hf_export_request.json"))
    if expected_error is not None:
        with pytest.raises(expected_error):
            await trainer._finalize_training(completed_step=20, epoch=0)
        assert not list(tmp_path.glob("global_step_*/hf_export_request.json"))
        return

    await trainer._finalize_training(completed_step=20, epoch=0)
    if best_metadata is None:
        assert not list(tmp_path.glob("global_step_*/hf_export_request.json"))
        return
    request = read_hf_export_request(str(tmp_path / "global_step_15"))
    assert request is not None
    assert request.step == 15
    assert request.checkpoint_path == str(tmp_path / "global_step_15")
