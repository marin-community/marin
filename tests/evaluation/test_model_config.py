# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Model YAML validation and serving-option rendering."""

import json
import textwrap
from dataclasses import replace

import pytest
from draccus.utils import ParsingError
from iris.rpc import job_pb2
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import (
    ModelConfig,
    ResourceHint,
    ServeBackend,
    ServeConfig,
    load_model_config,
    scan_model_config_entries,
    serve_config_vllm_args,
)
from marin.evaluation.serving_config import _serve_host_memory, inference_config_for_model
from marin.inference.config import (
    BrokerConfig,
    LevanterEngineConfig,
    ResolvedModelLocator,
    SpeculativeMethod,
    SpeculativeServingConfig,
    VllmEngineConfig,
    VllmRouterConfig,
    VllmSource,
)
from marin.inference.vllm_backend import vllm_launcher
from marin.inference.vllm_gpu_releases import VLLM_GPU_RELEASE_20261212
from transformers.utils.chat_template_utils import render_jinja_template

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.models import models

_CATALOG_YAML = textwrap.dedent(
    """
    name: qwen3-32b
    location: Qwen/Qwen3-32B
    apply_chat_template: true
    resource_hint:
      gpu:
        H100: 2
    serve:
      tensor_parallel_size: 2
      max_model_len: 32768
      tool_call_parser: hermes
      reasoning_parser: qwen3
      vllm_extra_args: ["--enable-prefix-caching"]
    generation:
      extra_gen_kwargs:
        skip_special_tokens: "false"
      chat_template_kwargs:
        enable_thinking: false
      thinking_off_template_kwargs:
        reasoning_effort: low
    agent:
      agent_kwargs:
        extra_body: '{"chat_template_kwargs":{"enable_thinking":true}}'
    """
)


def _write(tmp_path, name: str, body: str):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def test_load_model_config_round_trips_the_catalog_shape(tmp_path):
    config = load_model_config(_write(tmp_path, "Qwen/Qwen3-32B.yaml", _CATALOG_YAML))

    assert config.name == "qwen3-32b"
    assert config.serve.backend is ServeBackend.VLLM
    assert config.serve.tensor_parallel_size == 2
    assert config.resource_hint.gpu == {"H100": 2}
    assert config.serve.vllm_extra_args == ("--enable-prefix-caching",)
    assert dict(config.generation.extra_gen_kwargs) == {"skip_special_tokens": "false"}
    assert dict(config.generation.chat_template_kwargs) == {"enable_thinking": False}
    assert dict(config.generation.thinking_off_template_kwargs) == {"reasoning_effort": "low"}
    assert "enable_thinking" in config.agent.agent_kwargs["extra_body"]


def test_load_model_config_rejects_name_with_job_path_separator(tmp_path):
    body = "name: Qwen/Qwen3-8B\nlocation: Qwen/Qwen3-8B\n"

    with pytest.raises(ParsingError):
        load_model_config(_write(tmp_path, "model.yaml", body))


@pytest.mark.parametrize("serve", ["  swp_space: 8\n", "  backend: levanter\n  levanter_config:\n    swp_space: 8\n"])
def test_load_rejects_unknown_field_at_load_time(tmp_path, serve):
    # A typo in a serve field name is the exact class of bug the schema exists to catch: it must fail
    # at load, not surface as a dropped serve flag hours into a run. draccus wraps the field-level
    # decoding error, so the offending name rides on the exception chain rather than the top message.
    bad = f"name: x\nlocation: org/x\nserve:\n{serve}"
    with pytest.raises(Exception) as excinfo:
        load_model_config(_write(tmp_path, "bad.yaml", bad))
    chain = " ".join(str(exc) for exc in (excinfo.value, excinfo.value.__cause__, excinfo.value.__context__) if exc)
    assert "swp_space" in chain


@pytest.mark.parametrize(
    ("field", "value"),
    [("swap_space_gb", "32"), ("trust_remote_code", "true")],
)
def test_load_rejects_removed_serve_knob(tmp_path, field, value):
    # swap_space_gb and trust_remote_code were removed from the schema: the CUDA vLLM fork rejects
    # --swap-space, and the native server already forces --trust-remote-code on for every model, so a
    # per-model knob only duplicated the flag. A catalog file that still carries either must fail at
    # load rather than lower into a flag the server rejects or warns on.
    body = f"name: x\nlocation: org/x\nserve:\n  {field}: {value}\n"
    with pytest.raises(Exception) as excinfo:
        load_model_config(_write(tmp_path, "removed.yaml", body))
    chain = " ".join(str(exc) for exc in (excinfo.value, excinfo.value.__cause__, excinfo.value.__context__) if exc)
    assert field in chain


def test_serve_config_vllm_args_renders_typed_knobs():
    serve = ServeConfig(
        data_parallel_size=2,
        limit_mm_per_prompt='{"image":0,"video":0}',
        reasoning_parser="qwen3",
        tool_call_parser="hermes",
        vllm_extra_args=("--enable-prefix-caching",),
    )
    args = serve_config_vllm_args(serve, geometry=None)

    assert args[args.index("--data-parallel-size") + 1] == "2"
    assert args[args.index("--limit-mm-per-prompt") + 1] == '{"image":0,"video":0}'
    assert args[args.index("--reasoning-parser") + 1] == "qwen3"
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "hermes"
    assert "--enable-prefix-caching" in args
    # The removed knobs are never reintroduced by rendering.
    assert "--swap-space" not in args
    assert "--trust-remote-code" not in args


def test_serve_config_vllm_args_explicit_flag_wins_over_typed_knob():
    # An operator who hand-wrote --data-parallel-size in the escape hatch must not get a second one
    # from the typed knob; the typed knob fills a gap, it does not duplicate.
    serve = ServeConfig(data_parallel_size=2, vllm_extra_args=("--data-parallel-size", "4"))
    args = serve_config_vllm_args(serve, geometry=None)
    assert args.count("--data-parallel-size") == 1
    assert args[args.index("--data-parallel-size") + 1] == "4"


def test_routed_serve_with_deferred_tensor_parallel_keeps_its_data_parallel_size():
    # A routed model whose TP is left to the worker lays no serving geometry, so the geometry cannot
    # supply the global data-parallel size. Without the explicit flag vLLM and the router both fall
    # back to DP=1, which silently drops multi-rank session routing and the configured capacity.
    model = ModelConfig(
        name="routed-deferred-tp-model",
        location="s3://bucket/model",
        resource_hint=ResourceHint(gpu={"GB200": 16}, memory="880g"),
        serve=ServeConfig(data_parallel_size=16, router=VllmRouterConfig(), auto_overrides=False),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="GB200", gpu_count=16)
    config = inference_config_for_model(model, choice, env_vars={}, priority=0)

    assert config.iris.serving_geometry is None
    assert config.iris.worker_resources.replicas == 1
    args = config.engine.extra_args
    assert args[args.index("--data-parallel-size") + 1] == "16"


def test_gpu_lowering_emits_no_swap_space_or_trust_remote_code():
    # Regression for the Qwen3-32B catalog failure: the lowering path rendered --swap-space (which the
    # CUDA vLLM fork rejects) and a second --trust-remote-code (the native server already passes one).
    # A catalog-shaped GPU model must lower to engine args carrying neither.
    model = ModelConfig(
        name="qwen3-32b",
        location="Qwen/Qwen3-32B",
        # The memory hint keeps the lowering offline: it skips the checkpoint measurement the same
        # way auto_overrides=False skips the config.json fetch. This test covers flag rendering.
        resource_hint=ResourceHint(gpu={"H100": 2}, memory="128g"),
        serve=ServeConfig(
            tensor_parallel_size=2,
            max_model_len=32768,
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
            vllm_extra_args=("--enable-prefix-caching",),
            auto_overrides=False,
        ),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=2)
    engine_args = inference_config_for_model(
        model,
        choice,
        env_vars={},
        priority=job_pb2.PRIORITY_BAND_INHERIT,
    ).engine.extra_args
    assert "--swap-space" not in engine_args
    assert "--trust-remote-code" not in engine_args


def test_gpu_catalog_can_pin_upstream_vllm_with_model_plugin(tmp_path):
    model = load_model_config(
        _write(
            tmp_path,
            "kolibri.yaml",
            """\
name: kolibri-smoke
location: Aleph-Alpha/Kolibri-1
resource_hint:
  gpu:
    H100: 2
  memory: 128g
serve:
  tensor_parallel_size: 2
  auto_overrides: false
  vllm_source: upstream
  vllm_version: 0.29.0
  vllm_plugin_requirements:
  - aleph-alpha-inference==1.0.0
""",
        )
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=2)
    engine = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT).engine

    assert engine.source is VllmSource.UPSTREAM
    launcher = vllm_launcher(engine)
    command = launcher.command()
    assert command[command.index("--from") + 1] == "vllm[runai]==0.29.0"
    requirements = [command[index + 1] for index, value in enumerate(command) if value == "--with"]
    assert "aleph-alpha-inference==1.0.0" in requirements
    assert launcher.cache_identity() != vllm_launcher(replace(engine, extra_requirements=())).cache_identity()


def test_gpu_catalog_can_pin_an_upstream_vllm_nightly(tmp_path):
    commit = "12eb1d4eec9288b21f5d6d0ac31ffe84f47d91da"
    model = load_model_config(
        _write(
            tmp_path,
            "nightly.yaml",
            f"""\
name: nightly-smoke
location: org/model
resource_hint:
  gpu:
    GB200: 4
  memory: 128g
serve:
  tensor_parallel_size: 4
  auto_overrides: false
  vllm_source: upstream
  vllm_version: 0.34.1rc1.dev13+g12eb1d4ee
  vllm_nightly:
    commit: {commit}
    torch_backend: cu132
    cuda_toolchain_version: 13.2.78
""",
        )
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="GB200", gpu_count=4)
    engine = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT).engine

    launcher = vllm_launcher(engine)
    command = launcher.command()
    assert command[command.index("--from") + 1] == "vllm[runai]==0.34.1rc1.dev13+g12eb1d4ee"
    assert command[command.index("--extra-index-url") + 1] == f"https://wheels.vllm.ai/{commit}/"
    assert command[command.index("--torch-backend") + 1] == "cu132"
    requirements = [command[index + 1] for index, value in enumerate(command) if value == "--with"]
    assert "nvidia-cuda-nvcc==13.2.78" in requirements
    assert launcher.cache_identity() != vllm_launcher(replace(engine, nightly=None)).cache_identity()


def test_gpu_lowering_sets_catalog_owned_runai_request_timeout():
    model = ModelConfig(
        name="large-s3-model",
        location="s3://models/large",
        resource_hint=ResourceHint(gpu={"H100": 8}, memory="512g"),
        serve=ServeConfig(
            runai_streamer_concurrency=4,
            runai_streamer_s3_request_timeout_ms=60_000,
            auto_overrides=False,
        ),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8)

    lowered = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT)

    assert lowered.iris.worker_environment.env_vars["RUNAI_STREAMER_CONCURRENCY"] == "4"
    assert lowered.iris.worker_environment.env_vars["RUNAI_STREAMER_S3_REQUEST_TIMEOUT_MS"] == "60000"


def test_gpu_lowering_sets_pipeline_layer_partition():
    model = ModelConfig(
        name="shared-kv-model",
        location="s3://models/shared-kv",
        resource_hint=ResourceHint(gpu={"GB200": 4}, memory="768g"),
        serve=ServeConfig(
            tensor_parallel_size=4,
            pipeline_parallel_size=2,
            pipeline_layer_partition=(35, 37),
            auto_overrides=False,
        ),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="GB200", gpu_count=4)

    lowered = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT)

    assert lowered.iris.worker_environment.env_vars["VLLM_PP_LAYER_PARTITION"] == "35,37"


@pytest.mark.parametrize(("setting", "expected"), [(True, "1"), (False, "0"), (None, "inherited")])
def test_gpu_lowering_sets_nccl_symmetric_memory(setting, expected):
    model = ModelConfig(
        name="moe-model",
        location="s3://models/moe",
        resource_hint=ResourceHint(gpu={"H100": 8}, memory="512g"),
        serve=ServeConfig(vllm_use_nccl_symm_mem=setting, auto_overrides=False),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8)

    lowered = inference_config_for_model(
        model, choice, env_vars={"VLLM_USE_NCCL_SYMM_MEM": "inherited"}, priority=job_pb2.PRIORITY_BAND_INHERIT
    )

    assert lowered.iris.worker_environment.env_vars["VLLM_USE_NCCL_SYMM_MEM"] == expected


def test_gpu_lowering_can_disable_xet_for_weight_mirror():
    model = ModelConfig(
        name="xet-rate-limited-model",
        location="org/model",
        resource_hint=ResourceHint(gpu={"H100": 8}, memory="512g"),
        serve=ServeConfig(hf_hub_disable_xet=True, auto_overrides=False),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8)

    lowered = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT)

    assert lowered.iris.worker_environment.env_vars["HF_HUB_DISABLE_XET"] == "1"


def test_gpu_lowering_preserves_independent_serving_instances():
    model = ModelConfig(
        name="brokered-model",
        location="org/model",
        resource_hint=ResourceHint(gpu={"H100": 8}, memory="512g"),
        serve=ServeConfig(
            tensor_parallel_size=1,
            data_parallel_size=8,
            instances=2,
            auto_overrides=False,
        ),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8)

    lowered = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT)

    assert lowered.instances == 2
    assert lowered.iris.worker_resources.replicas == 1
    assert lowered.iris.worker_resources.chip_count() == 8


@pytest.mark.parametrize(
    ("serve", "accelerator"),
    [
        (
            ServeConfig(backend=ServeBackend.LEVANTER, vllm_batch_invariant=True),
            AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=1),
        ),
        (
            ServeConfig(vllm_use_flashinfer_sampler=False, auto_overrides=False),
            AcceleratorChoice(platform=Platform.TPU, tpu_type="v6e-4"),
        ),
        (
            ServeConfig(pipeline_layer_partition=(35,), auto_overrides=False),
            AcceleratorChoice(platform=Platform.TPU, tpu_type="v6e-4"),
        ),
    ],
    ids=("levanter-gpu", "vllm-tpu", "layer-partition-tpu"),
)
def test_vllm_process_settings_reject_unsupported_lowering(serve, accelerator):
    model = ModelConfig(
        name="unsupported-vllm-settings",
        location="org/model",
        resource_hint=ResourceHint(memory="32g"),
        serve=serve,
    )

    with pytest.raises(ValueError, match="require the vLLM backend on GPU"):
        inference_config_for_model(
            model,
            accelerator,
            env_vars={},
            priority=job_pb2.PRIORITY_BAND_INHERIT,
        )


def _gib(memory: str) -> int:
    return int(memory.removesuffix("g"))


def test_serve_host_memory_covers_a_checkpoint_larger_than_the_flat_default():
    # Regression for the H100 serve killed with SIGKILL while loading: every model got a flat 64g
    # host-memory request, so a checkpoint bigger than that was OOM-killed mid-load. The request has
    # to leave room for the checkpoint the loader pulls through host memory.
    shards = {f"model-0000{shard}-of-00002.safetensors": 34 * 1024**3 for shard in (1, 2)}

    assert _gib(_serve_host_memory(shards, ranks=4)) > 68


def test_serve_host_memory_grows_with_the_rank_count():
    # Every rank on the host carries its own CUDA context and torch runtime, so the same checkpoint
    # spread over more devices needs more host memory than it does on one.
    files = {"model.safetensors": 40 * 1024**3}

    assert _gib(_serve_host_memory(files, ranks=8)) > _gib(_serve_host_memory(files, ranks=1))


def test_serve_host_memory_ignores_a_duplicate_subdirectory_copy():
    # The Llama repos ship a second copy of the weights under original/ that vLLM never reads.
    # Counting it would roughly double every request sized from such a checkpoint.
    plain = {"model.safetensors": 15 * 1024**3, "tokenizer.json": 11 * 1024**2}
    duplicated = plain | {"original/consolidated.00.safetensors": 15 * 1024**3}

    assert _serve_host_memory(duplicated, ranks=1) == _serve_host_memory(plain, ranks=1)


def test_serve_host_memory_rejects_a_checkpoint_with_no_weight_file():
    # An unreadable layout would otherwise sum to zero and hand a large model the floor -- the
    # failure this sizing exists to prevent. Fail instead, and say which knob resolves it.
    with pytest.raises(ValueError, match=r"resource_hint\.memory"):
        _serve_host_memory({"model.gguf": 40 * 1024**3, "config.json": 1024}, ranks=1)


def test_explicit_memory_hint_wins_without_measuring_the_checkpoint():
    # The override is the escape hatch for a model needing more than its weights imply, and it has
    # to work for a location the launcher cannot list (an object-store export needing credentials).
    model = ModelConfig(
        name="hinted",
        location="s3://marin-us-east-02a/marin/exports/absent/",
        resource_hint=ResourceHint(gpu={"H100": 8}, memory="512g"),
        serve=ServeConfig(auto_overrides=False),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8)

    lowered = inference_config_for_model(model, choice, env_vars={}, priority=job_pb2.PRIORITY_BAND_INHERIT)
    assert lowered.iris.worker_resources.ram == "512g"


def test_scan_model_config_entries_keys_by_name_and_skips_underscored(tmp_path):
    _write(tmp_path, "Qwen/Qwen3-8B.yaml", "name: qwen3-8b\nlocation: Qwen/Qwen3-8B\n")
    _write(tmp_path, "org/other.yaml", "name: other\nlocation: org/other\n")
    _write(tmp_path, "_patterns.yaml", "name: ignored\nlocation: x\n")
    entries = scan_model_config_entries(tmp_path)
    assert set(entries) == {"qwen3-8b", "other"}
    assert entries["qwen3-8b"][0].name == "Qwen3-8B.yaml"


def test_scan_model_config_entries_rejects_duplicate_names(tmp_path):
    _write(tmp_path, "a/dup.yaml", "name: dup\nlocation: a/x\n")
    _write(tmp_path, "b/dup.yaml", "name: dup\nlocation: b/x\n")
    with pytest.raises(ValueError, match="duplicate model name"):
        scan_model_config_entries(tmp_path)


def test_model_registry_callers_cannot_mutate_the_cached_catalog():
    registry = models()
    removed_name = next(iter(registry))
    del registry[removed_name]

    assert removed_name in models()


def test_k2_horizon_template_renders_history_without_thinking_as_empty_thinking():
    template = models()["k2-horizon-375b-a23b"].serve.chat_template
    history = {"role": "assistant", "content": "Prior answer"}
    # vLLM passes a request's reasoning to the template as both reasoning and reasoning_content.
    empty_thinking = {**history, "reasoning": "", "reasoning_content": ""}

    def render(assistant: dict[str, str]) -> str:
        conversation = [{"role": "user", "content": "Hi"}, assistant, {"role": "user", "content": "Next"}]
        return render_jinja_template([conversation], chat_template=template, add_generation_prompt=True)[0][0]

    rendered = render(history)
    assert rendered == render(empty_thinking)
    assert "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>Prior answer<|ifm|im_end|>" in rendered


def test_gpu_required_model_rejects_tpu_override():
    model = ModelConfig(name="gpu-model", location="org/model", resource_hint=ResourceHint(gpu={"H100": 2}))

    with pytest.raises(ValueError, match="requires GPU"):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override="v6e-4")


def test_gpu_required_model_rejects_types_absent_from_fleet():
    model = ModelConfig(name="gpu-model", location="org/model", resource_hint=ResourceHint(gpu={"A100": 2}))

    with pytest.raises(ValueError, match="absent from this fleet"):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override=None)


def test_explicit_gpu_override_respects_fleet_limits():
    model = ModelConfig(name="portable", location="org/model", resource_hint=ResourceHint(hbm_gb=20))

    selected = MARIN_EVAL_HARDWARE.select(model, Platform.TPU, override="H100x4")
    assert selected.label == "H100x4"
    assert selected.target_cluster == "cw-us-east-02a"

    with pytest.raises(ValueError, match="positive power of two"):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override="H100x3")


@pytest.mark.parametrize("auto_overrides", [False, True])
def test_pipeline_catalog_lowers_a_gang_and_rejects_incompatible_overrides(tmp_path, auto_overrides):
    body = _CATALOG_YAML.replace("H100: 2", "H100: 8").replace(
        "tensor_parallel_size: 2", "tensor_parallel_size: 8\n  pipeline_parallel_size: 2\n  gpu_memory_utilization: 0.92"
    )
    model = load_model_config(_write(tmp_path, "pipeline.yaml", body))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"max_position_embeddings": 4096}')
    model = replace(
        model,
        location=str(checkpoint),
        resource_hint=replace(model.resource_hint, memory="512g"),
        serve=replace(model.serve, auto_overrides=auto_overrides),
    )
    choice = MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override=None)
    config = inference_config_for_model(model, choice, env_vars={}, priority=0)
    assert config.iris.worker_resources.chip_count() == 16
    assert config.iris.serving_geometry is not None
    assert config.iris.worker_resources.replicas == config.iris.serving_geometry.task_count == 2
    assert config.iris.worker_resources.ram == "512g"
    with pytest.raises(ValueError, match=r"resource_hint\.gpu"):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override="H100x4")
    with pytest.raises(ValueError, match="requires GPU"):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override="v6e-4")
    with pytest.raises(ValueError, match="one instance and no broker"):
        replace(config, broker=BrokerConfig())
    with pytest.raises(ValueError, match="one instance and no broker"):
        replace(config, instances=2)
    with pytest.raises(ValueError, match="vLLM backend"):
        replace(config, engine=LevanterEngineConfig())


def test_data_parallel_server_spans_tasks_of_the_selected_gpus():
    model = ModelConfig(
        name="multi-host-dp",
        location="s3://models/model",
        tokenizer="org/tokenizer",
        resource_hint=ResourceHint(gpu={"GB200": 4}, memory="880g"),
        serve=ServeConfig(tensor_parallel_size=1, data_parallel_size=16, auto_overrides=False),
    )
    choice = MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override=None)
    config = inference_config_for_model(model, choice, env_vars={}, priority=0)

    assert choice.geometry is not None
    assert config.iris.worker_resources.replicas == choice.geometry.task_count == 4
    assert config.iris.worker_resources.chip_count() == 16
    assert config.broker is None
    # The task gang sets every rank's data-parallel flags.
    assert isinstance(config.engine, VllmEngineConfig)
    assert "--data-parallel-size" not in config.engine.extra_args


@pytest.mark.parametrize("override", ["H100x4", None], ids=["smaller-override", "hbm-sized"])
def test_ranks_span_tasks_only_of_the_shape_the_model_declares(override):
    hint = ResourceHint(gpu={"H100": 8}) if override else ResourceHint(hbm_gb=40)
    model = ModelConfig(
        name="eight-rank-dp",
        location="org/model",
        resource_hint=hint,
        serve=ServeConfig(tensor_parallel_size=1, data_parallel_size=8, auto_overrides=False),
    )

    with pytest.raises(ValueError, match=r"resource_hint\.gpu"):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override=override)


@pytest.mark.parametrize(
    ("serve", "rule"),
    [
        ({"tensor_parallel_size": 1, "data_parallel_size": 6}, "not a whole number of"),
        ({"tensor_parallel_size": 8, "data_parallel_size": 2}, "divisible by tensor_parallel_size"),
        (
            {"tensor_parallel_size": 1, "data_parallel_size": 8, "pipeline_parallel_size": 2},
            "all data-parallel ranks on each host",
        ),
    ],
    ids=["partial-host", "tensor-parallel-across-hosts", "pipeline-and-multi-host-dp"],
)
def test_gpu_ranks_that_do_not_tile_whole_tasks_fail_at_selection(serve, rule):
    model = ModelConfig(
        name="bad-shape",
        location="org/model",
        resource_hint=ResourceHint(gpu={"GB200": 4}),
        serve=ServeConfig(**serve, auto_overrides=False),
    )
    with pytest.raises(ValueError, match=rule):
        MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override=None)


@pytest.mark.parametrize("instances", [1, 8])
@pytest.mark.parametrize("request_timeout", [None, 3600])
def test_broker_deadlines_allow_the_configured_evaluation_request_timeout(instances, request_timeout):
    model = ModelConfig(
        name="test",
        location="test/model",
        serve=ServeConfig(auto_overrides=False),
        resource_hint=ResourceHint(memory="32g"),
        evaluation_request_timeout=21600,
    )
    choice = MARIN_EVAL_HARDWARE.select(model, Platform.GPU, override="H100x1")

    config = inference_config_for_model(
        model, choice, env_vars={}, priority=0, instances=instances, request_timeout_seconds=request_timeout
    )

    assert config.broker is not None
    assert (
        (model.evaluation_request_timeout if request_timeout is None else request_timeout)
        < config.broker.worker.request_timeout_seconds
        < config.broker.request_lease_timeout_seconds
        < config.broker.proxy.request_timeout_seconds
    )


@pytest.mark.parametrize("flag", ["--tensor-parallel-size", "--pipeline-parallel-size", "--headless"])
@pytest.mark.parametrize("equals", [False, True])
def test_pipeline_rejects_raw_topology_overrides(flag, equals):
    # The declared topology is valid; adding a raw topology flag creates the conflict.
    ServeConfig(tensor_parallel_size=8, pipeline_parallel_size=2)
    extra_args = (f"{flag}=2",) if equals else (flag, "2")
    with pytest.raises(ValueError):
        ServeConfig(tensor_parallel_size=8, pipeline_parallel_size=2, vllm_extra_args=extra_args)


@pytest.mark.parametrize(
    "serve",
    [
        {"pipeline_parallel_size": 2},
        {"pipeline_parallel_size": 0},
        {"tensor_parallel_size": 8, "pipeline_parallel_size": 2, "backend": ServeBackend.LEVANTER},
        {"gpu_memory_utilization": 1.1},
        {"gpu_memory_utilization": 0.9, "vllm_extra_args": ("--gpu-memory-utilization=0.8",)},
    ],
)
def test_invalid_pipeline_or_memory_settings_fail_before_submission(serve):
    with pytest.raises(ValueError):
        ServeConfig(**serve)


def test_levanter_rejects_replica_count_without_explicit_tensor_parallelism():
    with pytest.raises(ValueError, match="data_parallel_size requires an explicit tensor_parallel_size"):
        ServeConfig(backend=ServeBackend.LEVANTER, data_parallel_size=2)


def test_native_evaluation_lowers_levanter_config_from_yaml(tmp_path):
    body = textwrap.dedent(
        """
        name: snowball
        location: fixture/snowball
        resource_hint:
          memory: 128g
        serve:
          backend: levanter
          tensor_parallel_size: 2
          data_parallel_size: 1
          levanter_config:
            expert_parallel_size: 4
            max_seqs: 64
          auto_overrides: false
        """
    )
    model = load_model_config(_write(tmp_path, "snowball.yaml", body))
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=8)
    config = inference_config_for_model(model, choice, env_vars={}, priority=0)
    assert config.engine == LevanterEngineConfig(expert_parallel_size=4, max_seqs=64)
    assert config.model.tensor_parallel_size == 2
    assert config.iris.worker_resources.device.chip_count() == 8


def test_explicit_multihost_tpu_uses_direct_gang_serving():
    model = ModelConfig(
        name="multi-host-model",
        location="gs://models/model",
        resource_hint=ResourceHint(hbm_gb=200, memory="128g"),
        serve=ServeConfig(tensor_parallel_size=16, max_model_len=32768, auto_overrides=False),
    )
    choice = MARIN_EVAL_HARDWARE.select(model, Platform.TPU, "v4-32")
    assert choice.region == "us-central2"
    config = inference_config_for_model(model, choice, env_vars={}, priority=0)
    assert config.broker is None
    assert config.iris.worker_resources.replicas == 4
    assert config.model.tensor_parallel_size == 16


def test_dspark_speculative_and_session_router_lower_without_broker():
    model = ModelConfig(
        name="routed-dspark-model",
        location="s3://bucket/model",
        resource_hint=ResourceHint(gpu={"GB200": 4}, memory="880g"),
        evaluation_request_timeout=20000,
        serve=ServeConfig(
            tensor_parallel_size=1,
            data_parallel_size=4,
            vllm_release=VLLM_GPU_RELEASE_20261212.release_tag,
            router=VllmRouterConfig(),
            speculative=SpeculativeServingConfig(
                method=SpeculativeMethod.DSPARK,
                model=ResolvedModelLocator(uri="s3://bucket/draft", identity="draft-v1"),
                num_speculative_tokens=4,
            ),
            auto_overrides=False,
        ),
    )
    choice = AcceleratorChoice(platform=Platform.GPU, gpu_type="GB200", gpu_count=4)
    config = inference_config_for_model(model, choice, env_vars={}, priority=0)
    assert isinstance(config.engine, VllmEngineConfig)
    assert config.broker is None
    assert config.engine.router is not None
    assert config.engine.router.request_timeout_seconds == 20000
    assert config.engine.speculative is not None
    spec_payload = json.loads(config.engine.speculative.vllm_argument())
    assert spec_payload == {
        "method": "dspark",
        "model": "s3://bucket/draft",
        "num_speculative_tokens": 4,
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "standard",
    }
