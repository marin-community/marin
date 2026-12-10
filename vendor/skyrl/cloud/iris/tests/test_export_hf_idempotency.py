"""Exercise conversion, CPU publication, and retry at the Iris/Hub boundaries."""

import asyncio
from contextlib import contextmanager
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import cloudpickle
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
from huggingface_hub import RepoFile
import numpy as np
import pytest
from safetensors.numpy import save_file

from cloud.iris import export_hf_checkpoint, submission
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp, region_constraint
from iris.resources.state import JobState
from marinskyrl.checkpoint_paths import policy_export_path
from marinskyrl.model_manifest import write_local_model_manifest
from marinskyrl.resource_locator import join_resource_path
from skyrl_train.hf_export import read_hf_export_request
from skyrl_train.hf_export_schema import HFExportRequest, HFExportStatus, HFUploadMode
from skyrl_train.io import io


class ObjectStore(MemoryFileSystem):
    @classmethod
    def _strip_protocol(cls, path):
        return super()._strip_protocol(str(path).removeprefix("s3://").removeprefix("gs://"))


@pytest.fixture
def export_run(tmp_path, monkeypatch):
    store = ObjectStore()
    store.store.clear()
    monkeypatch.setattr(
        io, "filesystem_and_path",
        lambda path: (store, path) if path.startswith(("s3://", "gs://")) else (LocalFileSystem(), path),
    )
    monkeypatch.delenv("IRIS_CONTROLLER_URL", raising=False)
    staging = tmp_path / "disk-cache"
    staging.mkdir()
    monkeypatch.setattr(export_hf_checkpoint, "SCRATCH_CACHE_PATH", str(staging))
    events, submissions, uploads, failures, connections = [], [], [], [], []
    request = HFExportRequest(
        step=10,
        checkpoint_base_path=str(tmp_path / "checkpoints"),
        checkpoint_path=str(tmp_path / "checkpoints/global_step_10"),
        export_path="s3://fixture/exports",
        model_path="org/model",
        num_nodes=4,
        gpus_per_node=8,
        hf_hub_repo_id="org/published",
        hf_hub_private=True,
        hf_hub_revision="release",
    )
    spec = export_hf_checkpoint.ExportJobSpec(
        request=request, cluster="cw-rno2a", target_cluster="cw-rno2a",
        parent_cluster_config="lib/iris/config/marin.yaml", gpu_variant="H100",
        priority="batch", job_name="export-test", timeout=60, no_wait=False,
    )

    def save_export():
        local = tmp_path / "model"
        local.mkdir(exist_ok=True)
        (local / "config.json").write_text("{}")
        (local / "tokenizer.json").write_text("{}")
        save_file({"weight": np.arange(4, dtype=np.float32)}, local / "model.safetensors")
        write_local_model_manifest(local)
        target = policy_export_path(request.export_path, request.step)
        for file in local.iterdir():
            with store.open(join_resource_path(target, file.name), "wb") as destination:
                destination.write(file.read_bytes())

    def convert(_command, **_kwargs):
        events.append("gpu")
        save_export()
        events.append("gpu-finished")
        return 0

    monkeypatch.setattr(subprocess, "call", convert)

    class Hub:
        def __init__(self):
            self.commits = {}

        def create_repo(self, **kwargs):
            assert kwargs["private"] is True

        def model_info(self, _repo_id):
            return SimpleNamespace(private=True)

        def upload_folder(self, *, folder_path, path_in_repo, revision, allow_patterns, **_kwargs):
            if failures:
                failures.pop()
                raise RuntimeError("Hub unavailable")
            assert revision == "release"
            folder = Path(folder_path)
            assert (folder / "model.safetensors").is_file()
            assert folder.is_relative_to(staging)
            files = {}
            for file in folder.iterdir():
                if file.is_file() and any(fnmatchcase(file.name, pattern) for pattern in allow_patterns):
                    files[(Path(path_in_repo) / file.name).as_posix()] = file.read_bytes()
            commit = f"commit-{len(self.commits)}"
            self.commits[commit] = files
            uploads.append(path_in_repo)
            return SimpleNamespace(oid=commit)

        def get_paths_info(self, _repo_id, paths, *, revision, **_kwargs):
            files = self.commits[revision]
            return [RepoFile(path=path, size=len(files[path]), oid="blob", lfs=None) for path in paths if path in files]

        def hf_hub_download(self, _repo_id, filename, *, revision, **_kwargs):
            target = tmp_path / "hub" / revision / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.commits[revision][filename])
            return str(target)

    monkeypatch.setattr("skyrl_train.hf_publisher.HfApi", Hub)

    class Job:
        job_id = "/test/cpu-hub"

        def wait(self, **_kwargs):
            events.append("cpu")
            function, args, kwargs = cloudpickle.loads(submissions[-1]["entrypoint"].workdir_files["_callable.pkl"])
            try:
                function(*args, **kwargs)
            except RuntimeError:
                return SimpleNamespace(state=JobState.FAILED)
            return SimpleNamespace(state=JobState.SUCCEEDED)

        def cancel(self):
            events.append("cancel")

    @contextmanager
    def connect(*_args, **_kwargs):
        connections.append(_kwargs)
        def submit(**kwargs):
            assert kwargs["resources"].device is None
            assert read_hf_export_request(request.checkpoint_path).status is HFExportStatus.IN_PROGRESS
            submissions.append(kwargs)
            return Job()
        yield SimpleNamespace(submit=submit)

    monkeypatch.setattr(submission, "open_iris_client", connect)
    monkeypatch.setattr(submission.IrisClient, "in_cluster", connect)
    return SimpleNamespace(
        spec=spec, events=events, uploads=uploads, failures=failures,
        store=store, submissions=submissions, save=save_export, connections=connections,
    )


@pytest.mark.parametrize("mode", [HFUploadMode.LATEST, HFUploadMode.ALL])
def test_gpu_conversion_finishes_before_cpu_publication(export_run, mode):
    run = export_run
    spec = replace(run.spec, request=replace(run.spec.request, hf_upload_mode=mode))
    export_hf_checkpoint.submit_requested_export(spec, ["convert"])
    assert run.events == ["gpu", "gpu-finished", "cpu"]
    assert run.uploads == ([""] if mode is HFUploadMode.LATEST else ["", "checkpoints/step_10"])
    assert read_hf_export_request(spec.request.checkpoint_path).status is HFExportStatus.COMPLETE
    assert len(run.submissions) == 1


def test_failed_hub_upload_retries_on_cpu_without_reconversion(export_run):
    run = export_run
    run.failures.append(True)
    with pytest.raises(export_hf_checkpoint.ExportFailed):
        export_hf_checkpoint.submit_requested_export(run.spec, ["convert"])
    pending = read_hf_export_request(run.spec.request.checkpoint_path)
    assert pending.status is HFExportStatus.PENDING
    export_hf_checkpoint.submit_requested_export(replace(run.spec, request=pending), ["convert"])
    assert run.events == ["gpu", "gpu-finished", "cpu", "cpu"]
    assert run.uploads == [""]
    complete = read_hf_export_request(run.spec.request.checkpoint_path)
    assert complete.status is HFExportStatus.COMPLETE
    assert complete.attempts == 2


@pytest.mark.parametrize("inside_job", [False, True])
def test_cpu_upload_targets_coreweave_without_a_region_selector(export_run, monkeypatch, inside_job):
    run = export_run
    if inside_job:
        monkeypatch.setenv("IRIS_CONTROLLER_URL", "http://controller")
    export_hf_checkpoint.submit_requested_export(run.spec, ["convert"])
    constraints = run.submissions[0]["constraints"]
    cluster_pin = Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-rno2a")
    assert constraints == ([] if inside_job else [cluster_pin])
    assert run.uploads == [""]


def test_federated_cpu_upload_without_explicit_parent_uses_marin(export_run):
    run = export_run
    spec = replace(run.spec, parent_cluster_config=None)
    export_hf_checkpoint.submit_requested_export(spec, ["convert"])
    assert run.connections[0]["config_file"].name == "marin.yaml"
    assert Constraint.create(
        key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-rno2a"
    ) in run.submissions[0]["constraints"]
    assert run.uploads == [""]


def test_remote_upload_uses_disk_cache_when_default_temp_is_memory_backed(export_run, tmp_path, monkeypatch):
    run = export_run
    memory_tmp = tmp_path / "tmpfs"
    memory_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(memory_tmp))
    # The Hub boundary also checks that its uploaded files came from disk-cache staging.
    export_hf_checkpoint.submit_requested_export(run.spec, ["convert"])
    assert run.uploads == [""]


def test_cpu_submission_transport_failure_leaves_a_retryable_request(export_run, monkeypatch):
    run = export_run
    run.save()

    def unavailable(**_kwargs):
        raise ConnectError(Code.UNAVAILABLE, "controller unavailable")

    monkeypatch.setattr(submission, "open_iris_client", unavailable)
    with pytest.raises(export_hf_checkpoint.ExportFailed):
        export_hf_checkpoint.submit_requested_export(run.spec, ["convert"])
    assert read_hf_export_request(run.spec.request.checkpoint_path).status is HFExportStatus.PENDING
    assert run.events == []
    assert run.submissions == []


def test_cpu_upload_pins_the_gcs_bucket_region(export_run, monkeypatch):
    run = export_run
    spec = replace(
        run.spec, cluster="marin-dev", target_cluster=None,
        request=replace(run.spec.request, export_path="gs://fixture/exports"),
    )
    monkeypatch.setattr(export_hf_checkpoint, "get_bucket_location", lambda _path: "us-central2")
    export_hf_checkpoint.submit_requested_export(spec, ["convert"])
    assert run.submissions[0]["constraints"] == [region_constraint(["us-central2"])]
    assert run.uploads == [""]


def test_gpu_job_without_a_complete_export_never_submits_upload(export_run, monkeypatch):
    run = export_run
    monkeypatch.setattr(subprocess, "call", lambda *_args, **_kwargs: 0)
    with pytest.raises(RuntimeError, match="without a completed HF model"):
        export_hf_checkpoint.submit_requested_export(run.spec, ["convert"])
    assert run.submissions == []
    assert read_hf_export_request(run.spec.request.checkpoint_path).status is HFExportStatus.PENDING


@pytest.mark.parametrize(
    ("completed", "expected_events"),
    [(False, ["gpu", "gpu-finished"]), (True, [])],
    ids=["fresh", "completed"],
)
def test_object_store_export_without_hub_repo_never_submits_publication(export_run, completed, expected_events):
    run = export_run
    if completed:
        run.save()
    spec = replace(run.spec, request=replace(run.spec.request, hf_hub_repo_id=None))
    export_hf_checkpoint.submit_requested_export(spec, ["convert"])
    assert run.events == expected_events
    assert run.submissions == []
    assert read_hf_export_request(spec.request.checkpoint_path).status is HFExportStatus.COMPLETE


def test_corrupt_export_is_reconverted_before_cpu_upload(export_run):
    run = export_run
    run.save()
    shard = join_resource_path(policy_export_path(run.spec.request.export_path, run.spec.request.step), "model.safetensors")
    with run.store.open(shard, "ab") as destination:
        destination.write(b"truncated-or-replaced")
    export_hf_checkpoint.submit_requested_export(run.spec, ["convert"])
    assert run.events == ["gpu", "gpu-finished", "cpu"]
    assert run.uploads == [""]



def test_hub_staging_bounds_concurrent_downloads(tmp_path, monkeypatch):
    shards = {f"bucket/export/model-{i}.safetensors": f"shard-{i}".encode() for i in range(12)}

    class RemoteExport(AsyncFileSystem):
        protocol = "s3"
        active = 0
        peak = 0

        async def _expand_path(self, path, recursive=False, maxdepth=None):
            return sorted(name for name in shards if name.startswith(f"{path}/"))

        async def _get_file(self, source, target, **_kwargs):
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0)
            Path(target).write_bytes(shards[source])
            self.active -= 1

    remote = RemoteExport(skip_instance_cache=True)
    monkeypatch.setattr(io, "filesystem_and_path", lambda path: (remote, path))
    with io.local_read_dir("s3://bucket/export", staging_dir=str(tmp_path)) as local_dir:
        staged = {file.name: file.read_bytes() for file in Path(local_dir).iterdir()}
        assert staged == {Path(name).name: data for name, data in shards.items()}
    assert 1 < remote.peak <= 4
