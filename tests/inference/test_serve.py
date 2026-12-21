# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for inference serving and the dashboard reverse proxy."""

import argparse
import dataclasses
import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit, urlunsplit

import click
import pytest
import requests
from click.testing import CliRunner
from fray.types import ANY_REGION, ResourceConfig, create_environment
from iris.client.client import IrisClient, IrisContext, iris_ctx_scope
from iris.cluster.client.job_info import JobInfo, set_job_info
from iris.cluster.constraints import WellKnownAttribute
from iris.cluster.controller.auth import MAX_ENDPOINT_TOKEN_TTL_SECONDS
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobName, ResourceSpec
from iris.rpc import controller_pb2, job_pb2
from iris.time_proto import timestamp_to_proto
from jinja2 import Template
from marin.external_dependencies import CUDA_TOOLCHAIN_VERSION_BY_BACKEND, VLLM_GPU_RELEASE
from marin.inference import iris as iris_module
from marin.inference import iris_vllm, vllm_server
from marin.inference.backend import ModelSpec
from marin.inference.broker import InferenceBroker
from marin.inference.config import (
    DEFAULT_CUDA_VLLM_VERSION,
    IrisConfig,
    LevanterEngineConfig,
    ObjectStoreLoadMode,
    RemoteInferenceConfig,
    ResolvedModelLocator,
    ServedModelConfig,
    ServingGeometry,
    SpeculativeMethod,
    SpeculativeServingConfig,
    VllmCompilationCacheMode,
    VllmEngineConfig,
    VllmLauncherType,
    VllmRouterConfig,
    VllmSource,
    normalize_vllm_option,
)
from marin.inference.dashboard_server import (
    DASHBOARD_HTML,
    ServingInfo,
    bind_serving_socket,
    build_dashboard_app,
    serve_app_background,
)
from marin.inference.iris import (
    IrisServiceConfig,
    _child_worker_environment,
    _resolved_engine,
    _resolved_model,
    _staged_model,
    run_iris_service,
)
from marin.inference.iris_cli import (
    _checkout_free_setup_script,
    _mint_and_print_capability_url,
    _resolve_serving_plan,
    main,
)
from marin.inference.levanter_backend import (
    DEFAULT_LEVANTER_MAX_SEQ_LEN,
    inference_mesh,
    levanter_max_seq_len,
    validate_levanter_dtype,
)
from marin.inference.model_preparation import resolve_model_path, select_tensor_parallel_size
from marin.inference.proxy import serve_inference_proxy
from marin.inference.serve import local_inference
from marin.inference.serve_cli import main as serve_main
from marin.inference.types import InferenceWorkerMetadata, OpenAIEndpoint, RunningModel
from marin.inference.vllm_backend import VllmBackend, vllm_launcher
from marin.inference.vllm_release import (
    vllm_gpu_wheel_for_architecture,
    vllm_gpu_wheel_provenance,
)
from marin.inference.vllm_server import (
    _VLLM_LOADER_EXTRA_CONFIG_OPTION,
    IsolatedCudaVllm,
    IsolatedTpuVllm,
    PreinstalledVllm,
    VllmType,
)
from marin.inference.worker import InferenceWorker, run_inference_worker
from marin.testing.inference.fake_vllm_server import FakeVllmLauncher
from rigging.filesystem.storage_path import StoragePath
from rigging.openbao_secrets import materialize_secrets_to_dir
from rigging.secrets import SecretBehavior
from rigging.timing import Timestamp
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from transformers import PreTrainedTokenizerFast


@pytest.mark.parametrize(
    ("heads", "chips", "kv_heads", "expected"),
    [
        # Non-power-of-two head counts on an 8-chip slice still pick a valid TP.
        (30, 8, None, 2),  # only 1 and 2 are power-of-two divisors of 30
        (11, 8, None, 1),  # odd/prime head count cannot shard
        # Power-of-two head counts use the whole slice.
        (32, 8, 8, 8),
        (16, 4, 8, 4),
        (16, 8, 8, 8),
        # KV heads must stay compatible: tp must divide or be divisible by them.
        (32, 8, 2, 8),  # 8 % 2 == 0
        (12, 8, 4, 4),  # 8 does not divide 12; 4 does and 4 % 4 == 0
        # Degenerate slices fall back to single-chip serving.
        (16, 1, 8, 1),
        (7, 8, None, 1),
    ],
)
def test_select_tensor_parallel_size(heads, chips, kv_heads, expected):
    assert select_tensor_parallel_size(heads, chips, kv_heads) == expected


@pytest.mark.parametrize(
    ("model", "ttl_days"),
    [
        ("gs://bucket/ckpt", 14),  # object-store paths are served directly, never mirrored
        ("s3://bucket/ckpt", 14),
        ("Qwen/Qwen3-0.6B", 0),  # caching disabled
    ],
)
def test_resolve_model_path_passthrough(model, ttl_days):
    # These paths must not touch the network or GCS; they return the input unchanged.
    assert resolve_model_path(model, ttl_days) == model


def test_resolve_model_path_includes_revision_in_cache_key(monkeypatch):
    observed: list[tuple[str, int, str]] = []

    def resolve(model: str, *, cache_ttl_days: int, cache_prefix: str, cache_mode) -> str:
        observed.append((model, cache_ttl_days, cache_prefix))
        return "gs://cache/pinned-model"

    monkeypatch.setattr("marin.inference.model_preparation.resolve_cached_model_path", resolve)

    assert resolve_model_path("Qwen/Qwen3-0.6B", 14, "abc123") == "gs://cache/pinned-model"
    assert observed == [("Qwen/Qwen3-0.6B@abc123", 14, "quick-serve-models")]


@pytest.mark.parametrize("revision", [None, "abc123"])
def test_resolve_model_path_returns_filesystem_path_for_local_cache(monkeypatch, revision):
    monkeypatch.setattr(
        "marin.inference.model_preparation.resolve_cached_model_path",
        lambda *_args, **_kwargs: "file:///models/cached%20model",
    )

    assert resolve_model_path("Qwen/Qwen3-0.6B", 14, revision) == "/models/cached model"


@pytest.mark.parametrize(
    ("tokenizer", "tokenizer_revision", "expected_tokenizer", "expected_tokenizer_revision"),
    [
        ("org/tokenizer", "tokenizer-sha", "org/tokenizer", "tokenizer-sha"),
        ("org/tokenizer", None, "org/tokenizer", None),
        (None, None, "org/model", "model-sha"),
    ],
    ids=("separate-pinned-tokenizer", "separate-unpinned-tokenizer", "default-tokenizer"),
)
def test_mirrored_model_keeps_tokenizer_revision_independent(
    monkeypatch,
    tokenizer,
    tokenizer_revision,
    expected_tokenizer,
    expected_tokenizer_revision,
):
    observed: dict[str, object] = {}
    template_source: list[tuple[str, str | None]] = []

    @contextmanager
    def environment(**kwargs):
        observed.update(kwargs)
        yield SimpleNamespace(
            model_id="public-model",
            server_url="http://127.0.0.1:8000/v1",
            metrics_url="http://127.0.0.1:8000/metrics",
            wait_until_ready=lambda: None,
        )

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", environment)
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _config: object())

    def read_template(model: str, revision: str | None) -> str:
        template_source.append((model, revision))
        return "{{ messages }}"

    monkeypatch.setattr("marin.inference.vllm_backend.read_tool_chat_template", read_template)
    monkeypatch.setattr(
        "marin.inference.model_preparation.resolve_model_path",
        lambda _model, _cache_ttl_days, _revision=None: "gs://cache/pinned-model",
    )
    iris = IrisConfig(
        worker_resources=ResourceConfig.with_tpu("v6e-4"),
        worker_environment=create_environment(extras=["tpu"]),
    )
    model, num_chips = _resolved_model(
        ServedModelConfig(
            weights="org/model",
            revision="model-sha",
            tokenizer=tokenizer,
            tokenizer_revision=tokenizer_revision,
            tensor_parallel_size=1,
        ),
        iris,
    )

    assert model.weights == "gs://cache/pinned-model"
    assert model.revision is None
    assert model.tokenizer == expected_tokenizer
    assert model.tokenizer_revision == expected_tokenizer_revision

    with local_inference(model, VllmEngineConfig(), num_chips=num_chips):
        pass

    extra_args = observed["extra_args"]
    assert isinstance(extra_args, list)
    assert "--revision" not in extra_args
    assert extra_args[extra_args.index("--tokenizer") + 1] == expected_tokenizer
    if expected_tokenizer_revision is None:
        assert "--tokenizer-revision" not in extra_args
    else:
        assert extra_args[extra_args.index("--tokenizer-revision") + 1] == expected_tokenizer_revision
    assert template_source == [(expected_tokenizer, expected_tokenizer_revision)]


def test_vllm_backend_serves_model_and_tokenizer_revisions_independently(monkeypatch):
    observed: dict[str, object] = {}
    observed_chat_templates: list[str] = []

    @contextmanager
    def environment(**kwargs):
        observed.update(kwargs)
        extra_args = kwargs["extra_args"]
        template_path = extra_args[extra_args.index("--chat-template") + 1]
        observed_chat_templates.append(Path(template_path).read_text())
        yield SimpleNamespace(
            model_id="public-model",
            server_url="http://127.0.0.1:8000/v1",
            metrics_url="http://127.0.0.1:8000/metrics",
            wait_until_ready=lambda: None,
        )

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", environment)
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _config: object())

    monkeypatch.setattr("marin.inference.vllm_backend.read_tool_chat_template", lambda *_args: "{{ messages }}")
    model = ServedModelConfig(
        weights="org/model",
        tokenizer="org/tokenizer",
        revision="model-sha",
        tokenizer_revision="tokenizer-sha",
        api_model="public-model",
        tensor_parallel_size=1,
        max_model_len=1024,
    )

    with local_inference(model, VllmEngineConfig(), num_chips=1):
        pass

    extra_args = observed["extra_args"]
    assert isinstance(extra_args, list)
    assert extra_args[extra_args.index("--revision") + 1] == "model-sha"
    assert extra_args[extra_args.index("--tokenizer") + 1] == "org/tokenizer"
    assert extra_args[extra_args.index("--tokenizer-revision") + 1] == "tokenizer-sha"
    assert observed_chat_templates == ["{{ messages }}"]


def test_vllm_backend_direct_start_uses_tokenizer_chat_template(monkeypatch):
    observed_templates = []

    @contextmanager
    def environment(**kwargs):
        extra_args = kwargs["extra_args"]
        observed_templates.append(Path(extra_args[extra_args.index("--chat-template") + 1]).read_text())
        yield SimpleNamespace()

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", environment)
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _config: object())
    monkeypatch.setattr("marin.inference.vllm_backend.read_tool_chat_template", lambda *_args: "{{ messages }}")
    spec = ModelSpec(
        weights="org/model",
        api_model="public-model",
        num_chips=None,
        tensor_parallel_size=None,
        dtype="auto",
        max_model_len=1024,
        chat_template_content=None,
        tokenizer="org/tokenizer",
        tokenizer_revision="tokenizer-sha",
    )

    with VllmBackend(VllmEngineConfig(), port=8000).start(spec):
        pass

    assert observed_templates == ["{{ messages }}"]


def _write_tool_tokenizer(path: Path) -> Path:
    """Write a tokenizer directory whose tool-use template is distinguishable from its default."""
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordPiece(vocab={"[UNK]": 0, "a": 1})))
    tokenizer.chat_template = {
        "default": "DEFAULT TEMPLATE",
        "tool_use": "TOOLS: {% for message in messages %}{{ message.content }}{% endfor %}",
    }
    tokenizer.save_pretrained(path)
    return path


def test_tokenizer_free_export_serves_with_the_tokenizer_named_on_the_command_line(monkeypatch, tmp_path):
    weights = tmp_path / "export"
    weights.mkdir()
    (weights / "config.json").write_text('{"model_type": "marin-fixture"}')
    tokenizer_dir = _write_tool_tokenizer(tmp_path / "tokenizer")

    result, _client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--no-wait",
        "--tokenizer",
        f"{tokenizer_dir}@tokenizer-pin",
        model=str(weights),
    )

    assert result.exit_code == 0, result.output
    model = services[0].model
    assert model.tokenizer == str(tokenizer_dir)
    assert model.tokenizer_revision == "tokenizer-pin"

    launched: dict[str, object] = {}

    @contextmanager
    def environment(**kwargs):
        extra_args = kwargs["extra_args"]
        template_path = extra_args[extra_args.index("--chat-template") + 1]
        launched["chat_template"] = Path(template_path).read_text()
        launched["extra_args"] = extra_args
        yield SimpleNamespace(
            model_id=str(weights),
            server_url="http://127.0.0.1:8000/v1",
            metrics_url="http://127.0.0.1:8000/metrics",
            wait_until_ready=lambda: None,
        )

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", environment)
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _config: object())

    with local_inference(model, VllmEngineConfig(), num_chips=1) as session:
        assert session.chat_template_content == launched["chat_template"]

    extra_args = launched["extra_args"]
    assert isinstance(extra_args, list)
    assert extra_args[extra_args.index("--tokenizer") + 1] == str(tokenizer_dir)
    assert extra_args[extra_args.index("--tokenizer-revision") + 1] == "tokenizer-pin"
    chat_template = launched["chat_template"]
    assert isinstance(chat_template, str)
    assert Template(chat_template).render(messages=[{"role": "user", "content": "hello"}]) == "TOOLS: hello"


_NON_DISTRIBUTED_LOADER_CONFIG = '{"distributed":false}'


@pytest.mark.parametrize(
    ("loader_args", "expected_loader_configs"),
    [
        ((), [{"distributed": True}]),
        (("--load-format", "runai_streamer"), []),
        (("--load_format", "runai_streamer"), []),
        (("--model-loader-extra-config", _NON_DISTRIBUTED_LOADER_CONFIG), [{"distributed": False}]),
        (("--model_loader_extra_config", _NON_DISTRIBUTED_LOADER_CONFIG), [{"distributed": False}]),
    ],
    ids=(
        "default",
        "hyphen-load-format",
        "underscore-load-format",
        "hyphen-loader-config",
        "underscore-loader-config",
    ),
)
def test_injected_distributed_loader_config_yields_to_caller_loader_args(loader_args, expected_loader_configs):
    spec = ModelSpec(
        weights="s3://bucket/export",
        api_model="export",
        num_chips=None,
        tensor_parallel_size=None,
        dtype="bfloat16",
        max_model_len=None,
        chat_template_content=None,
    )

    args = VllmBackend(VllmEngineConfig())._serve_args(spec, (), loader_args)

    loader_configs = [
        json.loads(args[index + 1])
        for index in range(len(args) - 1)
        if normalize_vllm_option(args[index].partition("=")[0]) == _VLLM_LOADER_EXTRA_CONFIG_OPTION
    ]
    assert loader_configs == expected_loader_configs


def test_vllm_backend_propagates_startup_timeout_to_engine_processes(tmp_path, monkeypatch):
    observed = tmp_path / "engine-timeout.json"
    monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", "17")
    monkeypatch.setattr(
        "marin.inference.vllm_backend.vllm_launcher",
        lambda _config: FakeVllmLauncher("record-engine-timeout", str(observed)),
    )
    monkeypatch.setattr("marin.inference.vllm_backend.read_tool_chat_template", lambda *_args: None)
    spec = ModelSpec(
        weights="org/model",
        api_model="public-model",
        num_chips=None,
        tensor_parallel_size=None,
        dtype="auto",
        max_model_len=1024,
        chat_template_content=None,
        tokenizer="org/tokenizer",
        tokenizer_revision="tokenizer-sha",
    )

    config = VllmEngineConfig(
        startup_timeout_seconds=1800,
        compilation_cache=VllmCompilationCacheMode.CALLER_MANAGED,
    )
    with VllmBackend(config).start(spec) as environment:
        environment.wait_until_ready(poll_interval_seconds=0.05)
        assert json.loads(observed.read_text())["engine_ready_timeout"] == "1800"


def test_resolved_model_keeps_requested_id_as_served_name(monkeypatch):
    """Resolving weights to a cache path must not change the served id.

    vLLM advertises `--served-model-name` from `model_id`; if resolution leaks the
    cache path into it, clients addressing the model by the requested id get a 404.
    """
    monkeypatch.setattr(
        "marin.inference.model_preparation.resolve_model_path",
        lambda model, cache_ttl_days, revision=None: "gs://cache/quick-serve/qwen3-0.6b",
    )
    iris = IrisConfig(
        worker_resources=ResourceConfig.with_tpu("v6e-4"),
        worker_environment=create_environment(extras=["tpu"]),
    )

    resolved, _num_chips = _resolved_model(ServedModelConfig(weights="Qwen/Qwen3-0.6B", tensor_parallel_size=1), iris)

    assert resolved.weights == "gs://cache/quick-serve/qwen3-0.6b"
    assert resolved.model_id == "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize("dp_args,rank_count", [((), 4), (("--data-parallel-size", "1"), 1)])
def test_local_cli_explicit_dp_overrides_native_args(monkeypatch, tmp_path, unused_tcp_port, dp_args, rank_count):
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _: FakeVllmLauncher("serve"))

    def probe_then_stop(_seconds):
        for rank, status in ((rank_count - 1, 200), (rank_count, 400)):
            response = requests.post(
                f"http://127.0.0.1:{unused_tcp_port}/v1/chat/completions",
                json={"model": "fake-model", "messages": [{"role": "user", "content": "hello"}]},
                headers={"X-data-parallel-rank": str(rank)},
                timeout=10,
            )
            assert response.status_code == status
        raise KeyboardInterrupt

    monkeypatch.setattr("marin.inference.serve_cli.time", SimpleNamespace(sleep=probe_then_stop))
    template = tmp_path / "chat.jinja"
    template.write_text("{{ messages }}")
    result = CliRunner().invoke(
        serve_main,
        [
            "local",
            str(tmp_path),
            "--tensor-parallel-size",
            "1",
            "--port",
            str(unused_tcp_port),
            "--chat-template",
            str(template),
            "--vllm-arg=-dp",
            "--vllm-arg=4",
            *dp_args,
        ],
    )
    assert result.exit_code == 0, result.output


def test_staged_model_downloads_remote_weights_to_temporary_directory(monkeypatch):
    observed: dict[str, object] = {}

    def download_to(self, local_path, *, recursive=False, callback=None, batch_size=None):
        observed.update(source=str(self), local_path=local_path, recursive=recursive, batch_size=batch_size)
        destination = Path(local_path)
        destination.mkdir()
        (destination / "config.json").write_text("{}")

    monkeypatch.setattr(StoragePath, "download_to", download_to)
    model = ServedModelConfig(
        weights="s3://models/large",
        object_store_load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
    )

    with _staged_model(model) as staged:
        assert staged.weights != model.weights
        assert Path(staged.weights, "config.json").is_file()
        staged_path = Path(staged.weights)

    assert observed["source"] == "s3://models/large"
    assert observed["recursive"] is True
    assert observed["batch_size"] == 16
    assert not staged_path.exists()


def test_staged_model_leaves_local_weights_unchanged(tmp_path):
    model = ServedModelConfig(
        weights=str(tmp_path),
        object_store_load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
    )

    with _staged_model(model) as staged:
        assert staged.weights == str(tmp_path)
        assert Path(staged.weights).samefile(tmp_path)


def test_speculative_model_uses_resolved_uri_in_vllm_launch(monkeypatch):
    observed: dict[str, object] = {}

    @contextmanager
    def environment(**kwargs):
        observed.update(kwargs)
        yield SimpleNamespace(
            model_id="target",
            server_url="http://127.0.0.1:8000/v1",
            metrics_url="http://127.0.0.1:8000/metrics",
            wait_until_ready=lambda: None,
        )

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", environment)
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _config: object())
    monkeypatch.setattr("marin.inference.vllm_backend.read_tool_chat_template", lambda *_args: None)
    monkeypatch.setattr(
        "marin.inference.model_preparation.resolve_model_path",
        lambda model, _cache_ttl_days, _revision=None: f"/cache/{model.rsplit('/', 1)[-1]}",
    )
    iris = IrisConfig(
        worker_resources=ResourceConfig.with_gpu("H100", count=1),
        worker_environment=create_environment(extras=["gpu"]),
    )
    engine = VllmEngineConfig(
        speculative=SpeculativeServingConfig(
            method=SpeculativeMethod.EAGLE3,
            model=ResolvedModelLocator(
                uri="s3://models/eagle-draft",
                identity="models/eagle@2026.09.23:abc123",
            ),
            num_speculative_tokens=3,
        )
    )

    resolved = _resolved_engine(engine, iris)

    with local_inference(ServedModelConfig(weights="org/target", api_model="target"), resolved, num_chips=1):
        pass

    extra_args = observed["extra_args"]
    assert json.loads(extra_args[extra_args.index("--speculative-config") + 1]) == {
        "method": "eagle3",
        "model": "/cache/eagle-draft",
        "num_speculative_tokens": 3,
    }


def test_checkout_free_setup_script_pins_marin_core_with_extras():
    # The worker install folds the requested extras and the launching CLI's exact version
    # (for cloudpickle compat) into the pip spec; vLLM stays out — it comes from uvx.
    script = _checkout_free_setup_script("0.2.44", ("tpu",))
    assert "marin-core[tpu]==0.2.44" in script
    assert "vllm" not in script


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_isolated_cuda_vllm_marin_fork_uses_verified_wheel(monkeypatch, machine):
    # uvx is the external install boundary. The direct wheel, digest-bearing URL, CUDA ABI,
    # entrypoint, and provenance payload are its immutable contract; entrypoint behavior is
    # exercised separately in test_vllm_wheel_entrypoint.py.
    monkeypatch.setattr("platform.machine", lambda: machine)
    launcher = IsolatedCudaVllm(source=VllmType.MARIN_FORK)
    cmd = launcher.command()
    requirement = cmd[cmd.index("--from") + 1]
    wheel = vllm_gpu_wheel_for_architecture(VLLM_GPU_RELEASE, machine)
    distribution, separator, direct_url = requirement.partition(" @ ")
    parsed_url = urlsplit(direct_url)
    assert distribution == "vllm"
    assert separator
    assert urlunsplit(parsed_url._replace(fragment="")) == wheel.url
    assert parse_qs(parsed_url.fragment) == {"sha256": [wheel.sha256]}
    indexes = [cmd[index + 1] for index, value in enumerate(cmd) if value == "--index"]
    assert indexes == [
        f"https://download.pytorch.org/whl/{VLLM_GPU_RELEASE.torch_backend}",
        "https://download.pytorch.org/whl/cpu",
    ]
    assert cmd[cmd.index("--index-strategy") + 1] == "unsafe-best-match"
    assert "--torch-backend" not in cmd
    requirements = [cmd[index + 1] for index, value in enumerate(cmd) if value == "--with"]
    assert f"torch=={VLLM_GPU_RELEASE.torch_version}" in requirements
    toolchain = {requirement.partition("==")[0]: requirement.partition("==")[2] for requirement in requirements}
    toolchain_packages = {"nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-nvvm"}
    assert set(toolchain) >= toolchain_packages
    assert "nvidia-cuda-nvrtc" not in toolchain
    assert {toolchain[package] for package in toolchain_packages} == {
        CUDA_TOOLCHAIN_VERSION_BY_BACKEND[VLLM_GPU_RELEASE.torch_backend]
    }
    bootstrap_index = cmd.index("-c")
    # The fork runs the same bootstrap as upstream, which the next test executes: CUDA toolchain
    # setup plus the FlashInfer kernel wheel that keeps DP workers off FlashInfer's download lock.
    upstream_cmd = IsolatedCudaVllm(source=VllmType.UPSTREAM, version=DEFAULT_CUDA_VLLM_VERSION).command()
    assert cmd[bootstrap_index + 1] == upstream_cmd[upstream_cmd.index("-c") + 1]
    wrapped_command = cmd[bootstrap_index + 2 :]
    assert wrapped_command[0] == "python"
    assert wrapped_command[1] == "-c"
    assert Path(wrapped_command[3]).name == "vllm_wheel_entrypoint.py"
    expected_provenance = json.loads(json.dumps(dataclasses.asdict(vllm_gpu_wheel_provenance(VLLM_GPU_RELEASE, wheel))))
    assert json.loads(wrapped_command[4]) == expected_provenance
    env = launcher.env()
    assert "VLLM_USE_PRECOMPILED" not in env
    assert "VLLM_USE_FLASHINFER_SAMPLER" not in env
    assert "addressing_style = virtual" in Path(env["AWS_CONFIG_FILE"]).read_text()
    assert requirement in launcher.cache_identity()
    assert VLLM_GPU_RELEASE.torch_version in launcher.cache_identity()


def test_isolated_cuda_vllm_marin_fork_rejects_unpublished_architecture(monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "ppc64le")

    with pytest.raises(ValueError):
        IsolatedCudaVllm(source=VllmType.MARIN_FORK).command()


def test_isolated_cuda_vllm_bootstrap_exposes_wheel_nvcc_and_flashinfer_kernels(tmp_path, monkeypatch):
    site_packages = tmp_path / "site-packages"
    nvcc = site_packages / "nvidia" / "cu13" / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\n")
    nvcc.chmod(0o755)
    cuda_lib = nvcc.parent.parent / "lib"
    cuda_lib.mkdir()
    cudart = cuda_lib / "libcudart.so.13"
    cudart.touch()
    nvrtc = cuda_lib / "libnvrtc.so.13"
    nvrtc.touch()
    dist_info = site_packages / "nvidia_cuda_nvcc-13.0.88.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Metadata-Version: 2.4\nName: nvidia-cuda-nvcc\nVersion: 13.0.88\n")
    (dist_info / "RECORD").write_text("nvidia/cu13/bin/nvcc,,\n")
    flashinfer_info = site_packages / "flashinfer_python-0.7.3.dist-info"
    flashinfer_info.mkdir()
    (flashinfer_info / "METADATA").write_text("Metadata-Version: 2.4\nName: flashinfer-python\nVersion: 0.7.3\n")
    # A node cache that already holds this FlashInfer version's kernel wheel.
    node_cache = tmp_path / "node-cache"
    flashinfer_kernels = node_cache / "flashinfer-cubin" / "0.7.3"
    flashinfer_kernels.mkdir(parents=True)
    monkeypatch.setattr(vllm_server, "SCRATCH_CACHE_PATH", str(node_cache))

    tool_bin = tmp_path / "tool-bin"
    tool_bin.mkdir()
    capture = tmp_path / "capture.json"
    vllm = tool_bin / "vllm"
    vllm.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps({"
        "'args': sys.argv[1:], 'cuda_home': os.environ['CUDA_HOME'], 'path': os.environ['PATH'], "
        "'pythonpath': os.environ['PYTHONPATH']}))\n"
    )
    vllm.chmod(0o755)

    launcher = IsolatedCudaVllm(source=VllmType.UPSTREAM, version=DEFAULT_CUDA_VLLM_VERSION)
    command = launcher.command()
    requirements = [command[index + 1] for index, value in enumerate(command) if value == "--with"]
    assert set(requirements) >= {
        "nvidia-cuda-nvcc==13.0.88",
        "nvidia-cuda-crt==13.0.88",
        "nvidia-nvvm==13.0.88",
    }
    assert not any(requirement.startswith("nvidia-cuda-nvrtc==") for requirement in requirements)
    # The vllm[runai] extra only sets a floor, so the streamer must be pinned exactly.
    assert any(requirement.startswith("runai-model-streamer[s3]==") for requirement in requirements)
    assert "addressing_style = virtual" in Path(launcher.env()["AWS_CONFIG_FILE"]).read_text()
    bootstrap_index = command.index("-c")
    bootstrap = command[bootstrap_index + 1]
    wrapped_command = command[bootstrap_index + 2 :]
    environment = {
        **os.environ,
        "CAPTURE": str(capture),
        "PATH": os.pathsep.join((str(tool_bin), os.environ["PATH"])),
        "PYTHONPATH": str(site_packages),
    }
    subprocess.run([sys.executable, "-c", bootstrap, *wrapped_command, "serve", "model"], env=environment, check=True)

    observed = json.loads(capture.read_text())
    assert observed["args"] == ["serve", "model"]
    assert observed["cuda_home"] == str(nvcc.parent.parent.resolve())
    assert observed["path"].split(os.pathsep)[0] == str(nvcc.parent.resolve())
    assert (nvcc.parent.parent / "lib64").resolve() == cuda_lib.resolve()
    assert (cuda_lib / "libcudart.so").resolve() == cudart.resolve()
    assert (cuda_lib / "libnvrtc.so").resolve() == nvrtc.resolve()
    assert observed["pythonpath"].split(os.pathsep)[0] == str(flashinfer_kernels)


def test_isolated_cuda_vllm_upstream_requires_version():
    with pytest.raises(ValueError, match="requires an explicit vLLM version"):
        IsolatedCudaVllm(source=VllmType.UPSTREAM)


def test_vllm_backend_falls_back_to_preinstalled_without_version():
    # No launcher (the TPU path, or a --task-image GPU path whose image ships its own vLLM) serves
    # from the vLLM already on PATH.
    assert vllm_launcher(VllmEngineConfig()) == PreinstalledVllm()


def test_vllm_backend_returns_its_composed_launcher():
    assert isinstance(vllm_launcher(VllmEngineConfig(launcher=VllmLauncherType.TPU)), IsolatedTpuVllm)


def test_levanter_max_seq_len_defaults_within_the_models_window():
    # A model advertising a huge window still serves a modest KV cache by default...
    assert levanter_max_seq_len(None, 131072) == DEFAULT_LEVANTER_MAX_SEQ_LEN
    # ...and a model with a smaller window than the default clamps down to it.
    assert levanter_max_seq_len(None, 2048) == 2048
    # An explicit request is honored up to the model's window, and rejected past it.
    assert levanter_max_seq_len(8192, 131072) == 8192
    with pytest.raises(ValueError, match="exceeds the model"):
        levanter_max_seq_len(8192, 4096)


def test_validate_levanter_dtype_rejects_vllm_aliases():
    assert validate_levanter_dtype("bfloat16") == "bfloat16"
    # vLLM accepts these; Levanter loads weights at a concrete dtype, so they are errors here.
    for alias in ("auto", "half", "float"):
        with pytest.raises(ValueError, match="not supported by the levanter backend"):
            validate_levanter_dtype(alias)


@pytest.mark.parametrize(
    ("num_chips", "tensor_parallel_size", "expected"),
    [
        (8, 8, {"replica": 1, "data": 1, "model": 8, "expert": 1, "context": 1}),
        (8, 2, {"replica": 1, "data": 4, "model": 2, "expert": 1, "context": 1}),
    ],
)
def test_inference_mesh_covers_every_chip(num_chips, tensor_parallel_size, expected):
    assert dict(inference_mesh(num_chips, tensor_parallel_size).axes) == expected


def test_inference_mesh_rejects_a_tp_that_does_not_divide_the_slice():
    with pytest.raises(ValueError, match="does not divide"):
        inference_mesh(8, 3)


def test_cli_rejects_vllm_flags_under_the_levanter_backend():
    result = CliRunner().invoke(main, ["Qwen/Qwen3-0.6B", "--backend", "levanter", "--vllm-arg", "--enforce-eager"])
    assert result.exit_code != 0
    assert "--vllm-arg cannot be used with --backend levanter" in result.output


def test_cli_defaulted_vllm_options_do_not_trip_the_levanter_backend(monkeypatch):
    """--vllm-version and --max-num-batched-tokens have non-None defaults.

    Rejecting a vLLM-only option by its *value* rather than by "the user typed it" would fail
    every levanter serve, so reaching the controller is the assertion.
    """
    reached_controller = RuntimeError("reached the controller")

    def _fail_at_controller(*_args, **_kwargs):
        raise reached_controller

    monkeypatch.setattr("marin.inference.iris_cli.connect_controller", _fail_at_controller)
    result = CliRunner().invoke(main, ["Qwen/Qwen3-0.6B", "--backend", "levanter", "--max-seqs", "4"])
    assert result.exception is reached_controller


def test_cli_rejects_levanter_flags_under_the_vllm_backend():
    result = CliRunner().invoke(main, ["Qwen/Qwen3-0.6B", "--page-size", "64"])
    assert result.exit_code != 0
    assert "--page-size cannot be used with --backend vllm" in result.output


def test_local_cli_rejects_backend_specific_flags() -> None:
    levanter = CliRunner().invoke(
        serve_main,
        ["local", "Qwen/Qwen3-0.6B", "--backend", "levanter", "--launcher", "cuda"],
    )
    vllm = CliRunner().invoke(
        serve_main,
        ["local", "Qwen/Qwen3-0.6B", "--backend", "vllm", "--max-seqs", "4"],
    )

    assert levanter.exit_code != 0
    assert "--launcher" in levanter.output
    assert vllm.exit_code != 0
    assert "--max-seqs" in vllm.output


def test_local_cli_serves_with_the_tokenizer_pin_named_on_the_command_line(monkeypatch, tmp_path):
    weights = tmp_path / "export"
    weights.mkdir()
    (weights / "config.json").write_text('{"model_type": "marin-fixture"}')
    tokenizer_dir = _write_tool_tokenizer(tmp_path / "tokenizer")

    launched: dict[str, object] = {}

    @contextmanager
    def environment(**kwargs):
        extra_args = kwargs["extra_args"]
        template_path = extra_args[extra_args.index("--chat-template") + 1]
        launched["chat_template"] = Path(template_path).read_text()
        launched["extra_args"] = extra_args
        yield SimpleNamespace(
            model_id=str(weights),
            server_url="http://127.0.0.1:8000/v1",
            metrics_url="http://127.0.0.1:8000/metrics",
            wait_until_ready=lambda: None,
            check_alive=lambda: None,
        )

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", environment)
    monkeypatch.setattr("marin.inference.vllm_backend.vllm_launcher", lambda _config: object())
    monkeypatch.setattr(
        "marin.inference.serve_cli.time", SimpleNamespace(sleep=MagicMock(side_effect=KeyboardInterrupt))
    )

    result = CliRunner().invoke(
        serve_main,
        ["local", str(weights), "--tokenizer", f"{tokenizer_dir}@tokenizer-pin"],
    )

    assert result.exit_code == 0, result.output
    extra_args = launched["extra_args"]
    assert isinstance(extra_args, list)
    assert extra_args[extra_args.index("--tokenizer") + 1] == str(tokenizer_dir)
    assert extra_args[extra_args.index("--tokenizer-revision") + 1] == "tokenizer-pin"
    chat_template = launched["chat_template"]
    assert isinstance(chat_template, str)
    assert Template(chat_template).render(messages=[{"role": "user", "content": "hello"}]) == "TOOLS: hello"


def _plan(**overrides):
    args = {
        "backend": "vllm",
        "tpu": "v6e-8",
        "gpu": None,
        "in_checkout": True,
        "task_image": None,
        "cuda_vllm_version": DEFAULT_CUDA_VLLM_VERSION,
        "vllm_source": VllmSource.UPSTREAM,
        "vllm": VllmEngineConfig(),
        "levanter": LevanterEngineConfig(),
        "extras": (),
    }
    return _resolve_serving_plan(**{**args, **overrides})


@pytest.mark.parametrize(
    ("overrides", "backend_type", "worker_extras"),
    [
        # The forked TPU vLLM always comes from an isolated uvx env, so the worker venv needs only
        # the `tpu` extra for the serving glue's JAX/libtpu, in a checkout or not.
        ({}, VllmEngineConfig, ("tpu",)),
        ({"in_checkout": False}, VllmEngineConfig, ("tpu",)),
        # CUDA vLLM is provisioned by uvx, so the GPU worker venv needs no accelerator extra.
        ({"gpu": "H100x8"}, VllmEngineConfig, ()),
        # Levanter computes in the worker venv, so that venv carries the accelerator's JAX itself.
        ({"backend": "levanter"}, LevanterEngineConfig, ("tpu",)),
        ({"backend": "levanter", "gpu": "H100x8"}, LevanterEngineConfig, ("gpu",)),
    ],
)
def test_resolve_serving_plan_picks_the_worker_extras_the_backend_needs(overrides, backend_type, worker_extras):
    plan = _plan(**overrides)
    assert isinstance(plan.engine, backend_type)
    assert plan.worker_extras == worker_extras


def test_gpu_plan_defaults_to_upstream_launcher():
    plan = _plan(gpu="H100x8")
    assert plan.engine == VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.UPSTREAM,
        version=DEFAULT_CUDA_VLLM_VERSION,
    )


def test_gpu_plan_marin_fork_selects_fork_launcher():
    plan = _plan(gpu="H100x8", vllm_source=VllmSource.MARIN_FORK)
    assert plan.engine.launcher is VllmLauncherType.CUDA
    assert plan.engine.source is VllmSource.MARIN_FORK


def test_gpu_plan_task_image_serves_preinstalled_vllm():
    # A prebuilt --task-image ships its own vLLM on PATH, so no launcher is provisioned.
    assert _plan(gpu="H100x8", task_image="img").engine.launcher is VllmLauncherType.PREINSTALLED


def test_tpu_plan_always_isolates_vllm():
    # The forked TPU vLLM always runs from a pinned uvx env (it is not in the workspace lock),
    # in a checkout or not.
    assert _plan(in_checkout=False).engine.launcher is VllmLauncherType.TPU
    assert _plan().engine.launcher is VllmLauncherType.TPU


def test_marin_fork_requires_gpu():
    with pytest.raises(click.ClickException, match="requires --gpu"):
        _plan(vllm_source=VllmSource.MARIN_FORK)  # default tpu path


def test_resolve_serving_plan_allows_multihost_vllm_but_not_levanter():
    assert _plan(tpu="v4-32").engine.launcher is VllmLauncherType.TPU
    with pytest.raises(click.ClickException, match="multi-host"):
        _plan(tpu="v6e-16", backend="levanter")


def test_resolve_serving_plan_accepts_compatible_tpu_alternatives():
    plan = _plan(tpu="v6e-4,v5litepod-4,v5p-8,v4-8")

    assert plan.tpu_types == ("v6e-4", "v5litepod-4", "v5p-8", "v4-8")


def test_run_iris_service_registers_without_worker_placement_metadata(monkeypatch):
    registered_metadata: dict[str, str] = {}
    model_id = "Qwen/Qwen3-0.6B"

    @contextmanager
    def prepared_local_inference(*_args, **_kwargs):
        yield SimpleNamespace(
            model=RunningModel(OpenAIEndpoint("http://127.0.0.1:1/v1", model_id)),
            metrics_url="http://127.0.0.1:1/metrics",
            backend_name="vllm",
            tensor_parallel_size=1,
            chat_template_content="{{ messages }}",
            check_alive=lambda: None,
        )

    @contextmanager
    def registered(_name, _address, metadata, **_kwargs):
        registered_metadata.update(metadata)
        yield

    @contextmanager
    def serve_dashboard(*_args, **_kwargs):
        yield

    monkeypatch.setattr("marin.inference.iris._prepared_local_inference", prepared_local_inference)
    monkeypatch.setattr("marin.inference.iris.serve_app_background", serve_dashboard)
    monkeypatch.setattr(
        "marin.inference.iris.iris_ctx",
        lambda: SimpleNamespace(registry=SimpleNamespace(registered=registered)),
    )
    set_job_info(JobInfo(task_id=JobName.from_wire("/alice/serve/0")))
    service = IrisServiceConfig(
        model=ServedModelConfig(
            weights=model_id,
            tensor_parallel_size=1,
            chat_template_content="{{ messages }}",
        ),
        engine=VllmEngineConfig(),
        iris=IrisConfig(
            worker_resources=ResourceConfig.with_tpu(("v6e-4", "v4-8")),
            worker_environment=create_environment(docker_image="test"),
        ),
        endpoint_name="/serve/test",
        timeout_hours=0,
        port_name=None,
    )

    try:
        run_iris_service(service)
    finally:
        set_job_info(None)

    assert "accelerator" not in registered_metadata
    assert float(registered_metadata["proxy_timeout_seconds"]) == 43_200


@pytest.mark.parametrize("task_index", [0, 1])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("tensor_parallel_size,data_parallel_size", [(8, 1), (1, 8)])
@pytest.mark.parametrize("load_mode", [ObjectStoreLoadMode.STREAM, ObjectStoreLoadMode.STAGE_LOCAL])
def test_pipeline_service_endpoint_and_shutdown_lifecycle(
    monkeypatch, tmp_path, task_index, fail, tensor_parallel_size, data_parallel_size, load_mode
):
    events = []
    endpoints = []
    argv = []
    served_paths = []
    weights = StoragePath(f"memory://pipeline-models/{tmp_path.name}")
    (weights / "config.json").write_text('{"model_type": "fake"}')
    coordinator = iris_vllm.VllmCoordinatorActor("127.0.0.1")
    if task_index == 0:
        coordinator.follower_stopped(1)
    elif not fail:
        coordinator.request_shutdown()

    def acknowledge(index):
        events.append("acknowledged")
        coordinator.follower_stopped(index)

    rpc = SimpleNamespace(
        vllm_primary_address=coordinator.vllm_primary_address,
        state=coordinator.state,
        request_shutdown=coordinator.request_shutdown,
        followers_stopped=coordinator.followers_stopped,
        follower_stopped=acknowledge,
    )
    monkeypatch.setattr(iris_vllm, "_coordinator_client", lambda _: rpc)

    @contextmanager
    def registered(name, address, metadata=None, **kwargs):
        if metadata is not None:
            endpoints.append(metadata)
            events.append("registered")
        yield

    context = SimpleNamespace(registry=SimpleNamespace(registered=registered))
    monkeypatch.setattr(iris_vllm, "iris_ctx", lambda: context)
    monkeypatch.setattr("marin.inference.iris.iris_ctx", lambda: context)

    def check_alive():
        if fail:
            raise RuntimeError("vLLM died")

    def ready():
        check_alive()
        events.append("ready")

    @contextmanager
    def process(**kwargs):
        argv.extend(kwargs["extra_args"])
        served_path = kwargs["model"].path
        served_paths.append(served_path)
        if load_mode is ObjectStoreLoadMode.STAGE_LOCAL:
            # Each task serves its own local copy, already complete when vLLM starts.
            assert Path(served_path, "config.json").read_text() == '{"model_type": "fake"}'
        events.append("started")
        try:
            yield SimpleNamespace(
                wait_until_ready=ready,
                check_alive=check_alive,
                publish_compilation_cache=lambda: events.append("published cache"),
                server_url="http://127.0.0.1:1/v1",
                metrics_url="http://127.0.0.1:1/metrics",
            )
        finally:
            events.append("stopped")

    monkeypatch.setattr("marin.inference.vllm_backend.VllmEnvironment", process)
    service = IrisServiceConfig(
        model=ServedModelConfig(
            weights=str(weights),
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=4096,
            chat_template_content="{{ messages }}",
            object_store_load_mode=load_mode,
        ),
        engine=VllmEngineConfig(extra_args=("--enable-prefix-caching",)),
        iris=IrisConfig(
            worker_resources=ResourceConfig.with_gpu("H100", count=8, replicas=2),
            worker_environment=create_environment(docker_image="test"),
            serving_geometry=ServingGeometry(
                tensor_parallel_size=tensor_parallel_size,
                data_parallel_size=data_parallel_size,
                pipeline_parallel_size=2,
                gpus_per_task=8,
            ),
            cache_ttl_days=0,
        ),
        endpoint_name="/serve/pipeline",
        timeout_hours=0,
        port_name=None,
    )
    set_job_info(JobInfo(task_id=JobName.from_wire(f"/alice/pipeline/{task_index}"), num_tasks=2))
    try:
        if fail:
            with pytest.raises(RuntimeError, match="vLLM died"):
                run_iris_service(service)
        else:
            run_iris_service(service)
    finally:
        set_job_info(None)

    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--data-parallel-size", type=int)
    parser.add_argument("--pipeline-parallel-size", type=int)
    parser.add_argument("--device-ids")
    parser.add_argument("--node-rank", type=int)
    parser.add_argument("--data-parallel-start-rank", type=int)
    parser.add_argument("--headless", action="store_true")
    options, _ = parser.parse_known_args(argv)
    assert options.tensor_parallel_size == tensor_parallel_size
    assert options.data_parallel_size == data_parallel_size
    assert options.pipeline_parallel_size == 2
    assert options.device_ids == "0,1,2,3,4,5,6,7"
    assert options.node_rank == task_index
    assert options.data_parallel_start_rank == (0 if data_parallel_size > 1 else None)
    assert options.headless == (task_index == 1)
    if load_mode is ObjectStoreLoadMode.STAGE_LOCAL:
        assert not Path(served_paths[0]).exists()
    else:
        assert served_paths == [str(weights)]
    if fail:
        assert events == ["started", "stopped"]
        assert endpoints == []
    elif task_index == 0:
        assert events == ["started", "ready", "registered", "stopped"]
        assert len(endpoints) == 1
        assert endpoints[0]["pipeline_parallel_size"] == "2"
        assert endpoints[0]["tensor_parallel_size"] == str(tensor_parallel_size)
    else:
        assert events == ["started", "published cache", "stopped", "acknowledged"]
        assert endpoints == []


def test_resolve_serving_plan_rejects_incompatible_tpu_alternatives():
    with pytest.raises(click.ClickException, match="chips_per_vm"):
        _plan(tpu="v6e-4,v6e-8")


def _mint_response(token: str, ttl_hours: float) -> controller_pb2.Controller.MintEndpointTokenResponse:
    expires = Timestamp.from_ms(int(time.time() * 1000) + int(ttl_hours * 3_600_000))
    return controller_pb2.Controller.MintEndpointTokenResponse(token=token, expires_at=timestamp_to_proto(expires))


def test_mint_and_print_capability_url_prints_off_cluster_url(capsys):
    """LINK serve prints the OpenAI base_url with the scoped token in the URL path."""
    client = MagicMock()
    client.mint_endpoint_token.return_value = _mint_response("ep-token-xyz", 24.0)

    _mint_and_print_capability_url(client, "/serve/foo", "https://iris.oa.dev", 24.0)

    out = capsys.readouterr().out
    # The scoped token rides in the URL path (gist-style); possession is the credential.
    assert "https://iris.oa.dev/proxy/t/ep-token-xyz/serve.foo/v1" in out


def _invoke_iris_serve(monkeypatch, *args: str, model: str = "Qwen/Qwen3-0.6B"):
    client = MagicMock()
    client.submit.return_value = "/power/serve-test"
    client.resolve_endpoint.return_value = "https://controller/proxy/serve.test"

    @contextmanager
    def connect(*_args, **_kwargs):
        yield SimpleNamespace(
            url="https://controller",
            config=SimpleNamespace(dashboard_url="https://iris.oa.dev"),
            credentials=None,
        )

    @contextmanager
    def remote(*_args, **_kwargs):
        yield client

    services = []
    monkeypatch.setattr("marin.inference.iris_cli.prepare_hf_models", lambda model, engine, *_a, **_k: (model, engine))
    monkeypatch.setattr("marin.inference.iris_cli.find_project_root", lambda: Path.cwd())
    monkeypatch.setattr("marin.inference.iris_cli.connect_controller", connect)
    monkeypatch.setattr("marin.inference.iris_cli.IrisClient.remote", remote)
    monkeypatch.setattr(
        "marin.inference.iris_cli.Entrypoint.from_callable",
        lambda _fn, service: services.append(service) or MagicMock(),
    )
    monkeypatch.setattr("marin.inference.iris_cli._wait_for_endpoint", MagicMock())
    mint = MagicMock()
    monkeypatch.setattr("marin.inference.iris_cli._mint_and_print_capability_url", mint)
    monkeypatch.setattr("marin.inference.iris_cli.time.sleep", MagicMock(side_effect=KeyboardInterrupt))

    result = CliRunner().invoke(main, [model, "--name", "serve-test", *args])
    return result, client, services, mint


def test_iris_serve_mints_capability(monkeypatch):
    result, client, _services, mint = _invoke_iris_serve(monkeypatch)

    assert result.exit_code == 0, result.output
    mint.assert_called_once_with(
        client,
        "/serve/serve-test",
        "https://iris.oa.dev",
        24.0,
    )


def test_iris_serve_tags_the_service_job_inference_by_default(monkeypatch):
    result, client, _services, _mint = _invoke_iris_serve(monkeypatch, "--no-wait")

    assert result.exit_code == 0, result.output
    assert client.submit.call_args.kwargs["tags"] == job_pb2.JobTags(category="inference")
    assert client.submit.call_args.kwargs["description"] is None


def test_iris_serve_passes_the_tracking_flags_and_description_to_the_service_job(monkeypatch):
    result, client, _services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--no-wait",
        "--tracking-category",
        "evaluation",
        "--tracking-gh-issue",
        "Marin-Community/marin#7",
        "--description",
        "Made-up serving note.",
    )

    assert result.exit_code == 0, result.output
    assert client.submit.call_args.kwargs["tags"] == job_pb2.JobTags(
        category="evaluation", gh_issue="https://github.com/marin-community/marin/issues/7"
    )
    assert client.submit.call_args.kwargs["description"] == "Made-up serving note."


def test_iris_serve_no_wait_is_an_explicit_opt_out_of_minting(monkeypatch):
    result, _client, _services, mint = _invoke_iris_serve(monkeypatch, "--no-wait")

    assert result.exit_code == 0, result.output
    mint.assert_not_called()
    assert "Submitted" in result.output


def test_iris_serve_proxy_timeout_covers_broker_worker_and_lease(monkeypatch):
    result, _client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--instances",
        "4",
        "--proxy-timeout",
        "3600",
        "--no-wait",
    )

    assert result.exit_code == 0, result.output
    broker = services[0].broker
    assert broker.proxy.request_timeout_seconds == 3600
    assert broker.worker.request_timeout_seconds == 3240
    assert broker.request_lease_timeout_seconds == 3420


def test_iris_serve_delivers_secret_without_putting_it_in_the_service_config(monkeypatch):
    monkeypatch.setenv("TEST_PARALLEL_KEY", "parallel-key")
    monkeypatch.delenv("IRIS_ENABLE_INSECURE_SECRET", raising=False)

    blocked, blocked_client, _, _ = _invoke_iris_serve(
        monkeypatch,
        "--secret",
        "PARALLEL_API_KEY",
        "env:TEST_PARALLEL_KEY",
        "--no-wait",
    )
    assert blocked.exit_code == 1
    assert "IRIS_ENABLE_INSECURE_SECRET" in blocked.output
    assert "parallel-key" not in blocked.output
    blocked_client.submit.assert_not_called()

    monkeypatch.setenv("IRIS_ENABLE_INSECURE_SECRET", "1")
    result, client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--secret",
        "PARALLEL_API_KEY",
        "env:TEST_PARALLEL_KEY",
        "--no-wait",
    )

    assert result.exit_code == 0, result.output
    assert client.submit.call_args.kwargs["environment"].secrets == {"PARALLEL_API_KEY": "parallel-key"}
    assert "parallel-key" not in repr(services[0])


def test_iris_serve_forwards_explicit_secret_refs_to_service_and_isolated_workers(monkeypatch, tmp_path):
    result, client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--secret-ref",
        "secret/tasks/users/me/hf",
        "--no-wait",
    )

    assert result.exit_code == 0, result.output
    submitted_env = client.submit.call_args.kwargs["environment"]
    assert submitted_env.secret_behavior is SecretBehavior.ISOLATE
    assert list(submitted_env.secret_refs) == ["secret/tasks/users/me/hf"]
    assert list(services[0].iris.worker_environment.secret_refs) == ["secret/tasks/users/me/hf"]

    secrets_dir = tmp_path / "secrets"
    materialize_secrets_to_dir(
        {"HF_TOKEN": "hf_from_openbao"},
        output_dir=secrets_dir,
        base_secrets={"CW_KEY_ID": "cw-id", "PARALLEL_API_KEY": "parallel-drop"},
        file_mode=0o440,
    )
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(secrets_dir))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    worker_env = _child_worker_environment(services[0].iris.worker_environment)
    assert worker_env.secret_behavior is SecretBehavior.ISOLATE
    assert list(worker_env.secret_refs) == ["secret/tasks/users/me/hf"]
    assert worker_env.secrets == {"CW_KEY_ID": "cw-id"}

    # Submitting that isolated worker environment from a parent OpenBao pod succeeds without
    # IRIS_ENABLE_INSECURE_SECRET even though brokered CW_KEY_ID is present in worker_env.secrets.
    monkeypatch.delenv("IRIS_ENABLE_INSECURE_SECRET", raising=False)
    submitted_envs: list[job_pb2.EnvironmentConfig] = []

    class _StubCluster:
        def submit_job(self, *, job_id: JobName, environment: job_pb2.EnvironmentConfig, **_kwargs):
            submitted_envs.append(environment)
            return job_id

        def shutdown(self, wait: bool = True) -> None:
            del wait

    iris_client = IrisClient(_StubCluster())  # type: ignore[arg-type]
    parent_job = JobName.root("alice@openathena.ai", "inference-broker")
    with iris_ctx_scope(IrisContext(job_id=parent_job, client=iris_client)):
        iris_client.submit(
            entrypoint=Entrypoint.from_command("true"),
            name="worker-0",
            resources=ResourceSpec(cpu=1, memory="1g"),
            environment=EnvironmentSpec(
                secrets=dict(worker_env.secrets),
                secret_behavior=worker_env.secret_behavior,
                secret_refs=tuple(worker_env.secret_refs),
            ),
        )
    assert len(submitted_envs) == 1
    assert dict(submitted_envs[0].secrets) == {"CW_KEY_ID": "cw-id"}
    assert list(submitted_envs[0].secret_refs) == ["secret/tasks/users/me/hf"]


def test_iris_serve_resolves_additive_metric_families_before_submission(monkeypatch, tmp_path):
    config = tmp_path / "metrics.toml"
    config.write_text('families = ["vllm:custom_scheduler_pressure"]\n')

    result, client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--vllm-metrics-config",
        str(config),
        "--no-wait",
    )

    assert result.exit_code == 0, result.output
    client.submit.assert_called_once()
    assert services[0].engine.extra_metric_families == frozenset({"vllm:custom_scheduler_pressure"})


def test_iris_serve_rejects_invalid_metric_config_before_submission(monkeypatch, tmp_path):
    config = tmp_path / "metrics.toml"
    config.write_text('families = "vllm:not-an-array"\n')

    result, client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--vllm-metrics-config",
        str(config),
        "--no-wait",
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "vLLM metrics config" in str(result.exception)
    client.submit.assert_not_called()
    assert services == []


@pytest.mark.parametrize(
    ("broker_args", "expects_coordinator_region", "expected_worker_regions"),
    [([], True, None), (["--broker"], False, [ANY_REGION])],
)
def test_iris_serve_configures_region_placement(
    monkeypatch,
    broker_args,
    expects_coordinator_region,
    expected_worker_regions,
):
    result, client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--region",
        "us-central2",
        *broker_args,
    )

    assert result.exit_code == 0, result.output
    constraints = client.submit.call_args.kwargs["constraints"]
    assert ("region" in {constraint.key for constraint in constraints}) is expects_coordinator_region
    assert services[0].iris.worker_resources.regions == expected_worker_regions


@pytest.mark.parametrize(("flags", "non_preemptible"), [([], False), (["--no-preemptible"], True)])
def test_iris_serve_no_preemptible_sets_the_preemptible_constraint(monkeypatch, flags, non_preemptible):
    result, client, services, _mint = _invoke_iris_serve(monkeypatch, "--tpu", "v4-32", *flags)

    assert result.exit_code == 0, result.output
    constraints = client.submit.call_args.kwargs["constraints"] or []
    preemptible = [c for c in constraints if c.key == WellKnownAttribute.PREEMPTIBLE]
    assert bool(preemptible) is non_preemptible
    if non_preemptible:
        assert [value.value for value in preemptible[0].values] == ["false"]
    # Brokered workers are submitted from these resources, so they get the same constraint.
    assert services[0].iris.worker_resources.preemptible is not non_preemptible


@pytest.mark.parametrize(
    ("flags", "band"), [([], "PRIORITY_BAND_INHERIT"), (["--priority", "production"], "PRIORITY_BAND_PRODUCTION")]
)
def test_iris_serve_priority_sets_job_band(monkeypatch, flags, band):
    result, client, services, _mint = _invoke_iris_serve(monkeypatch, *flags)

    assert result.exit_code == 0, result.output
    assert client.submit.call_args.kwargs["priority_band"] == job_pb2.PriorityBand.Value(band)
    # Serving's own submissions (model preparation, brokered workers) read the same band.
    assert services[0].iris.priority == job_pb2.PriorityBand.Value(band)


def test_iris_serve_no_timeout_runs_until_cancelled(monkeypatch):
    result, client, services, mint = _invoke_iris_serve(monkeypatch, "--no-timeout")

    assert result.exit_code == 0, result.output
    assert services[0].timeout_hours is None
    # The Iris job itself carries no wall-clock limit either.
    assert client.submit.call_args.kwargs.get("timeout") is None
    assert mint.call_args.args[3] == MAX_ENDPOINT_TOKEN_TTL_SECONDS / 3600


def test_iris_serve_served_model_name_names_the_api_model(monkeypatch):
    result, _client, services, _mint = _invoke_iris_serve(monkeypatch, "--served-model-name", "snowball-10-05")

    assert result.exit_code == 0, result.output
    assert services[0].model.model_id == "snowball-10-05"
    assert services[0].model.weights == "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize(
    ("vllm_arg", "message"),
    [
        ("--vllm-arg=--served-model-name=other", "Use --served-model-name, not --vllm-arg=--served-model-name."),
        ("--vllm-arg=--served_model_name=other", "Use --served-model-name, not --vllm-arg=--served-model-name."),
        ("--vllm-arg=--tokenizer=org/tokenizer", "Use --tokenizer, not --vllm-arg=--tokenizer."),
        ("--vllm-arg=--tokenizer-revision=main", "Use --tokenizer, not --vllm-arg=--tokenizer-revision."),
    ],
)
def test_iris_serve_rejects_vllm_args_owned_by_top_level_options(monkeypatch, vllm_arg, message):
    result, client, _services, _mint = _invoke_iris_serve(monkeypatch, vllm_arg)

    assert result.exit_code != 0
    assert message in result.output
    client.submit.assert_not_called()


def test_iris_serve_submits_compatible_tpu_alternatives(monkeypatch):
    result, client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--tpu",
        "v6e-4,v5litepod-4,v5p-8,v4-8",
    )

    assert result.exit_code == 0, result.output
    constraint = next(
        item for item in client.submit.call_args.kwargs["constraints"] if item.key == WellKnownAttribute.DEVICE_VARIANT
    )
    assert [value.value for value in constraint.values] == ["v6e-4", "v5litepod-4", "v5p-8", "v4-8"]
    assert services[0].iris.worker_resources.device_alternatives == ["v5litepod-4", "v5p-8", "v4-8"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _sse(chunks: list[dict]) -> StreamingResponse:
    async def body():
        for chunk in chunks:
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(body(), media_type="text/event-stream")


def _fake_vllm_app() -> Starlette:
    """A stand-in for the local vLLM OpenAI server the dashboard proxies to."""

    async def health(_request):
        return PlainTextResponse("", status_code=200)

    async def models(_request):
        return JSONResponse({"object": "list", "data": [{"id": "fake-model"}]})

    async def chat(_request):
        return _sse([{"choices": [{"delta": {"content": tok}}]} for tok in ("Hello", ", ", "world", "!")])

    async def completions(_request):
        return _sse([{"choices": [{"text": tok}]} for tok in ("123", "456")])

    async def metrics(_request):
        return PlainTextResponse("# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total 42\n")

    async def tokenize(request):
        payload = await request.json()
        if payload["model"] != "fake-model":
            return JSONResponse({"error": {"type": "NotFoundError"}}, status_code=404)
        return JSONResponse({"tokens": [4, 9, 12], "count": 3, "received_request": payload})

    return Starlette(
        routes=[
            Route("/health", health),
            Route("/v1/models", models),
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/completions", completions, methods=["POST"]),
            Route("/metrics", metrics),
            Route("/tokenize", tokenize, methods=["POST"]),
        ]
    )


def _collect_sse_text(response: requests.Response, field: str) -> str:
    text = ""
    for line in response.iter_lines():
        if not line or not line.startswith(b"data: "):
            continue
        payload = line[len(b"data: ") :].strip()
        if payload == b"[DONE]":
            break
        delta = json.loads(payload)["choices"][0]
        text += delta["delta"]["content"] if field == "delta" else delta["text"]
    return text


def test_dashboard_html_is_self_contained():
    """The dashboard artifact must inline every script and style.

    It is served on networks that reach only the controller proxy, so a CDN or
    sibling-asset reference (a broken rsbuild inlining config) would render a
    blank page in exactly the environments the dashboard exists for.
    """
    assert "marin · serve" in DASHBOARD_HTML
    assert not re.search(r'(?:src|href)="[^"]*\.(?:js|css)"', DASHBOARD_HTML)
    assert 'src="http' not in DASHBOARD_HTML


def test_dashboard_serves_ui_and_reverse_proxies_streaming_without_tool_catalog(tmp_path):
    upstream_sock = bind_serving_socket("127.0.0.1", 0)
    upstream_port = upstream_sock.getsockname()[1]
    dashboard_sock = bind_serving_socket("127.0.0.1", 0)
    dashboard_port = dashboard_sock.getsockname()[1]
    info = ServingInfo(
        model="fake-model",
        backend="vllm",
        tensor_parallel_size=2,
        max_model_len=4096,
        dtype="bfloat16",
        has_chat_template=True,
        endpoint="/serve/fake",
    )

    with serve_app_background(_fake_vllm_app(), upstream_sock):
        app = build_dashboard_app(
            upstream_base_url=f"http://127.0.0.1:{upstream_port}",
            model_id="fake-model",
            info=info,
            shellsim_catalog=str(tmp_path / "missing-catalog.json"),
        )
        with serve_app_background(app, dashboard_sock):
            base = f"http://127.0.0.1:{dashboard_port}"

            page = requests.get(f"{base}/", timeout=10)
            assert page.status_code == 200
            assert "marin · serve" in page.text

            assert requests.get(f"{base}/info", timeout=10).json() == {
                **dataclasses.asdict(info),
                "web_search": False,
                "feedback": False,
            }
            assert requests.get(f"{base}/health", timeout=10).json() == {"status": "ok", "model": "fake-model"}
            assert requests.get(f"{base}/v1/models", timeout=10).json()["data"][0]["id"] == "fake-model"
            assert "vllm:generation_tokens_total 42" in requests.get(f"{base}/metrics", timeout=10).text

            chat = requests.post(
                f"{base}/v1/chat/completions",
                json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                stream=True,
                timeout=10,
            )
            assert _collect_sse_text(chat, "delta") == "Hello, world!"

            completion = requests.post(
                f"{base}/v1/completions",
                json={"model": "fake-model", "prompt": "x", "stream": True},
                stream=True,
                timeout=10,
            )
            assert _collect_sse_text(completion, "text") == "123456"


@pytest.mark.parametrize("topology", ["direct", "brokered"])
def test_dashboard_tokenization_preserves_backend_payload_and_errors(topology):
    upstream_sock = bind_serving_socket("127.0.0.1", 0)
    upstream_port = upstream_sock.getsockname()[1]
    dashboard_sock = bind_serving_socket("127.0.0.1", 0)
    dashboard_port = dashboard_sock.getsockname()[1]
    info = ServingInfo(
        model="fake-model",
        backend="vllm",
        tensor_parallel_size=1,
        max_model_len=4096,
        dtype="bfloat16",
        has_chat_template=True,
        endpoint="/serve/fake",
    )
    with ExitStack() as stack:
        stack.enter_context(serve_app_background(_fake_vllm_app(), upstream_sock))
        upstream_base_url = f"http://127.0.0.1:{upstream_port}"
        if topology == "brokered":
            broker = InferenceBroker(request_lease_timeout_seconds=30)
            broker.register_worker("test-worker", InferenceWorkerMetadata(1, "vllm", upstream_base_url))
            worker = InferenceWorker(
                worker_id="test-worker",
                broker=broker,
                upstream=RunningModel(endpoint=OpenAIEndpoint(base_url=f"{upstream_base_url}/v1", model="fake-model")),
                request_timeout_seconds=5,
            )
            stack.enter_context(run_inference_worker(worker, max_in_flight=2))
            proxy = stack.enter_context(
                serve_inference_proxy(
                    broker=broker,
                    model="fake-model",
                    request_timeout_seconds=10,
                    readiness_timeout_seconds=10,
                    max_pending_requests=4,
                    response_fetch_batch_size=4,
                    server_start_timeout_seconds=10,
                )
            )
            upstream_base_url = proxy.endpoint.base_url.removesuffix("/v1")
        app = build_dashboard_app(upstream_base_url=upstream_base_url, model_id="fake-model", info=info)
        stack.enter_context(serve_app_background(app, dashboard_sock))
        base = f"http://127.0.0.1:{dashboard_port}"
        tokenization_payload = {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hi"}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        tokenized = requests.post(f"{base}/tokenize", json=tokenization_payload, timeout=10)
        assert tokenized.status_code == 200
        assert tokenized.json() == {"tokens": [4, 9, 12], "count": 3, "received_request": tokenization_payload}

        rejected = requests.post(f"{base}/tokenize", json={"model": "missing-model"}, timeout=10)
        assert rejected.status_code == 404
        assert rejected.json() == {"error": {"type": "NotFoundError"}}


def test_dashboard_routes_chat_to_router_and_metrics_and_tokenize_to_worker():
    router_headers: list[dict[str, str]] = []
    router_paths: list[str] = []
    worker_paths: list[str] = []

    async def router_chat(request):
        router_paths.append(request.url.path)
        router_headers.append(dict(request.headers))
        return JSONResponse({"id": "routed"})

    async def router_tokenize(_request):
        router_paths.append("/tokenize")
        return JSONResponse({"error": "router does not serve tokenize"}, status_code=404)

    router_app = Starlette(
        routes=[
            Route("/v1/chat/completions", router_chat, methods=["POST"]),
            Route("/tokenize", router_tokenize, methods=["POST"]),
        ]
    )

    async def worker_metrics(_request):
        worker_paths.append("/metrics")
        return PlainTextResponse("vllm:prefix_cache_hits 100\n")

    async def worker_tokenize(request):
        worker_paths.append("/tokenize")
        payload = await request.json()
        return JSONResponse({"tokens": [1, 2], "count": 2, "model": payload["model"]})

    worker_app = Starlette(
        routes=[
            Route("/metrics", worker_metrics),
            Route("/tokenize", worker_tokenize, methods=["POST"]),
        ]
    )

    router_sock = bind_serving_socket("127.0.0.1", 0)
    worker_sock = bind_serving_socket("127.0.0.1", 0)
    dashboard_sock = bind_serving_socket("127.0.0.1", 0)
    info = ServingInfo(
        model="fake-model",
        backend="vllm",
        tensor_parallel_size=1,
        max_model_len=4096,
        dtype="bfloat16",
        has_chat_template=True,
        endpoint="/serve/fake",
    )
    with (
        serve_app_background(router_app, router_sock),
        serve_app_background(worker_app, worker_sock),
    ):
        app = build_dashboard_app(
            upstream_base_url=f"http://127.0.0.1:{router_sock.getsockname()[1]}",
            worker_base_url=f"http://127.0.0.1:{worker_sock.getsockname()[1]}",
            model_id="fake-model",
            info=info,
        )
        with serve_app_background(app, dashboard_sock):
            base = f"http://127.0.0.1:{dashboard_sock.getsockname()[1]}"
            chat = requests.post(
                f"{base}/v1/chat/completions",
                json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
                headers={"X-Session-ID": "attempt-42"},
                timeout=10,
            )
            assert chat.status_code == 200
            assert chat.json() == {"id": "routed"}
            assert len(router_headers) == 1
            assert router_headers[0].get("x-session-id") == "attempt-42"

            metrics = requests.get(f"{base}/metrics", timeout=10)
            assert metrics.status_code == 200
            assert "vllm:prefix_cache_hits 100" in metrics.text

            tokenized = requests.post(f"{base}/tokenize", json={"model": "fake-model", "prompt": "hi"}, timeout=10)
            assert tokenized.status_code == 200
            assert tokenized.json() == {"tokens": [1, 2], "count": 2, "model": "fake-model"}

    assert router_paths == ["/v1/chat/completions"]
    assert worker_paths == ["/metrics", "/tokenize"]


def test_direct_routed_inference_scales_proxy_timeout_above_router_deadline(monkeypatch):
    submitted_services = []

    class FakeClient:
        def submit(self, request):
            submitted_services.append(request.entrypoint.callable_entrypoint.args[0])
            return SimpleNamespace(job_id="/alice/inference-1", status=lambda: None)

    monkeypatch.setattr(iris_module, "current_client", lambda: FakeClient())
    monkeypatch.setattr(
        iris_module,
        "_wait_for_endpoint",
        lambda _job, _name, timeout_seconds: (
            "http://127.0.0.1:8000",
            {
                "tensor_parallel_size": "1",
                "data_parallel_size": "1",
                "pipeline_parallel_size": "1",
                "task_count": "1",
                "max_model_len": "",
                "backend": "vllm",
            },
        ),
    )
    monkeypatch.setattr(iris_module, "_terminate_job", lambda _job: None)

    config = RemoteInferenceConfig(
        model=ServedModelConfig(weights="fake"),
        engine=VllmEngineConfig(router=VllmRouterConfig(request_timeout_seconds=50_000)),
        iris=IrisConfig(
            worker_resources=ResourceConfig.with_gpu("H100", count=1),
            worker_environment=create_environment(docker_image="test"),
        ),
    )
    with iris_module._start_direct_inference(config):
        pass

    assert len(submitted_services) == 1
    assert submitted_services[0].controller_proxy_timeout_seconds > 50_000


def test_dashboard_health_reports_loading_when_upstream_down():
    dashboard_sock = bind_serving_socket("127.0.0.1", 0)
    dashboard_port = dashboard_sock.getsockname()[1]
    info = ServingInfo(
        model="fake-model",
        backend="vllm",
        tensor_parallel_size=1,
        max_model_len=None,
        dtype="bfloat16",
        has_chat_template=False,
        endpoint="/serve/fake",
    )
    # Point at a closed port so the upstream health probe fails fast.
    app = build_dashboard_app(upstream_base_url=f"http://127.0.0.1:{_free_port()}", model_id="fake-model", info=info)
    with serve_app_background(app, dashboard_sock):
        response = requests.get(f"http://127.0.0.1:{dashboard_port}/health", timeout=10)
    assert response.status_code == 503
    assert response.json()["status"] == "loading"


def test_iris_serve_multihost_allocates_one_slice_and_ray_ports(monkeypatch):
    result, client, services, _mint = _invoke_iris_serve(monkeypatch, "--tpu", "v4-32", "--no-wait")
    assert result.exit_code == 0, result.output
    submission = client.submit.call_args.kwargs
    assert submission["replicas"] == 4
    assert submission["coscheduling"].group_by == "tpu-name"
    assert set(submission["ports"]) == {"http", "ray-gcs", "ray-client", "ray-dashboard", "ray-dashboard-agent"}
    assert services[0].iris.worker_resources.device.variant == "v4-32"


@pytest.mark.parametrize("broker_args", [("--instances", "2"), ("--broker",)])
def test_iris_serve_rejects_brokered_multihost_before_submission(monkeypatch, broker_args):
    result, client, services, _mint = _invoke_iris_serve(monkeypatch, "--tpu", "v4-32", *broker_args, "--no-wait")
    assert result.exit_code != 0
    assert "one instance and no broker" in result.output
    client.submit.assert_not_called()
    assert services == []


def test_iris_serve_multihost_dry_run_does_not_submit(monkeypatch):
    result, client, _services, _mint = _invoke_iris_serve(monkeypatch, "--tpu", "v4-32", "--dry-run")
    assert result.exit_code == 0, result.output
    client.submit.assert_not_called()
    # Submission geometry is covered by the adjacent submission test; dry-run
    # promises no controller allocation rather than a particular display format.
    client.resolve_endpoint.assert_not_called()


def test_iris_serve_tpu_session_router_and_dp_submission(monkeypatch):
    result, _client, services, _mint = _invoke_iris_serve(
        monkeypatch,
        "--tpu",
        "v6e-4",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "4",
        "--session-router",
        "--no-wait",
    )
    assert result.exit_code == 0, result.output
    service = services[0]
    assert isinstance(service.engine, VllmEngineConfig)
    assert service.engine.launcher is VllmLauncherType.TPU
    assert service.engine.router is not None
    assert service.iris.serving_geometry is None
    assert service.engine.extra_args[:2] == ("--data-parallel-size", "4")


@pytest.mark.parametrize(
    ("tpu", "tp", "dp", "accepted"),
    [("v4-32", "16", "1", True), ("v6e-4", "1", "4", True), ("v6e-4", "2", "4", False), ("v5p-8", "2", "2", True)],
)
def test_iris_serve_checks_tpu_layout_against_the_slice(monkeypatch, tpu, tp, dp, accepted):
    result, client, _services, _mint = _invoke_iris_serve(
        monkeypatch, "--tpu", tpu, "--tensor-parallel-size", tp, "--data-parallel-size", dp, "--no-wait"
    )

    assert (result.exit_code == 0) is accepted, result.output
    assert client.submit.called is accepted
