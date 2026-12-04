# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import draccus
import numpy as np
import pytest
from fray.current_client import set_current_client
from haliax import Axis
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, dataset_for_component
from levanter.data.text.formats import PrebuiltLmDatasetFormat, SerializedChatLmDatasetFormat, TextLmDatasetFormat
from levanter.optim.config import OptimizerConfig
from levanter.store.cache import SerialCacheWriter
from levanter.utils.thread_utils import blocking_wait
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, materialized_config
from marin.execution.step_status import StatusFile
from marin.training.training import DEFAULT_HF_CHECKPOINTS_PATH
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.timing import Duration

from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.sft_launch import GrugModel
from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER, packed_manifest
from experiments.post_training.snowball_sft import (
    EXP7_262K_32NODE,
    EXP7_INITIALIZER,
    EXP7_UPDATES,
    HF_MODEL,
    HF_REVISION,
    MIXTURE_262K_32NODE,
    MIXTURE_SPEC,
    OPENTHOUGHTS_32K_4NODE,
    OPENTHOUGHTS_SPEC,
    SNOWBALL_SFT,
)
from experiments.sft import launcher
from experiments.sft.launcher import PreparedData, PreparedModel


def invoke_sft(monkeypatch, presets, *args):
    monkeypatch.setattr(sys, "argv", ["snowball_sft", *args])
    with pytest.raises(SystemExit) as exited:
        launcher.main(presets)
    return exited.value.code


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (None, "Build a Hugging Face export for the GrugModel trainer"),
        ({"xla_flags": ("--flag",)}, "xla_flags"),
        ({"field_dtype_overrides": {"router_bias": "float32"}}, "field_dtype_overrides"),
        ({"per_device_parallelism": 1}, "per_device_parallelism"),
        ({"timeout": Duration.from_minutes(12)}, "timeout"),
    ],
)
def test_sft_refuses_incompatible_grug_settings(overrides, error):
    grug = GrugModel(
        model=GrugModelConfig(vocab_size=32), tokenizer_path="fixture", init_from="/checkpoint", expert_parallel=1
    )
    spec = replace(OPENTHOUGHTS_SPEC, model=grug, **(overrides or {}))
    with pytest.raises(ValueError, match=error):
        if overrides is None:
            replace(OPENTHOUGHTS_32K_4NODE, recipe=spec).model()
        else:
            launcher.sft_step(spec, OPENTHOUGHTS_32K_4NODE.resources).fingerprint()


def test_sft_resolves_an_export_from_a_structural_model_source(tmp_path):
    base = OPENTHOUGHTS_SPEC.model
    model = cast(
        launcher.ModelSource,
        SimpleNamespace(
            tokenizer_cache_key=base.tokenizer_cache_key,
            resolve_tokenizer=base.resolve_tokenizer,
            run=base.run,
            init_deps=base.init_deps,
            build_train_config=base.build_train_config,
            hf_export_path=lambda _: "published/final",
        ),
    )
    resources = OPENTHOUGHTS_32K_4NODE.resources
    exported = replace(OPENTHOUGHTS_SPEC, model=model).trained(resources)
    prefix = str(tmp_path)
    ctx = StepContext.for_run(str(tmp_path / "eval"), prefix, deps=exported.deps())
    assert exported.resolve(ctx).uri == f"{exported.step.path(prefix)}/published/final"


def test_prepared_sft_submits_the_recipe_timeout(tmp_path):
    weights = ArtifactStep.adopt("tests/weights", "2026.11.20", str(tmp_path / "weights"), kind=Artifact)
    timeout = Duration.from_minutes(12)
    spec = replace(OPENTHOUGHTS_SPEC, model=PreparedModel(weights), timeout=timeout)
    step = spec.trained(OPENTHOUGHTS_32K_4NODE.resources).step
    requests = []

    def submit(request):
        requests.append(request)
        return SimpleNamespace(wait=lambda **_kwargs: None)

    with set_current_client(SimpleNamespace(submit=submit)):
        step.run(materialized_config(step, str(tmp_path)))

    [request] = requests
    assert request.timeout == timeout


def test_openthoughts_keeps_one_conversation_per_context_window(tmp_path):
    training = materialized_config(OPENTHOUGHTS_32K_4NODE.model().step, str(tmp_path)).train_config
    assert training.data.tokenizer == training.initialize_from_hf
    [component] = training.data.components.values()
    conversations = (
        {"input_ids": np.arange(10, 22, dtype=np.int32), "assistant_masks": np.arange(12) >= 2},
        {"input_ids": np.array([31, 32, 33], dtype=np.int32), "assistant_masks": np.array([False, True, True])},
        {"input_ids": np.array([41, 42, 43], dtype=np.int32), "assistant_masks": np.array([False, True, True])},
    )
    with SerialCacheWriter(str(tmp_path / "cache"), conversations[0]) as writer:
        writer.write_batch(conversations)
    dataset = dataset_for_component(
        component,
        Axis("position", 8),
        writer.result(),
        eos_id=None,
        block_cross_document_attention=True,
        remainder="drop",
    )
    assert blocking_wait(dataset.async_len()) == 3
    long, first_short, second_short = blocking_wait(dataset.get_batch([0, 1, 2]))
    np.testing.assert_array_equal(long.tokens, np.arange(10, 18))
    np.testing.assert_array_equal(np.flatnonzero(long.loss_weight), np.arange(1, 7))
    np.testing.assert_array_equal(first_short.tokens, [31, 32, 33, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(second_short.tokens, [41, 42, 43, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"resources": OPENTHOUGHTS_32K_4NODE.resources}, "mesh does not fit SFT resources"),
        ({"recipe": replace(MIXTURE_SPEC, batch_size=7)}, "must be divisible by the mesh microbatch"),
    ],
    ids=["mesh", "batch"],
)
def test_sft_plan_refuses_invalid_gpu_geometry(monkeypatch, capsys, changes, message):
    preset = replace(MIXTURE_262K_32NODE, **changes)
    assert invoke_sft(monkeypatch, (preset,), "--preset", preset.name) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("declared", r"prepared_data\.tokenizer must match"),
        ("manifest", "file tokenizer does not match"),
        ("resolved", "resolved SFT model tokenizer"),
        ("epochs", "prepared_data requires num_train_steps"),
    ],
)
def test_prepared_data_requires_matching_tokenizers_and_fixed_steps(tmp_path, scenario, error):
    artifact = ArtifactStep.adopt(name="mixture", version="2026.11.19", source=str(tmp_path), kind=Artifact)
    model = OPENTHOUGHTS_SPEC.model
    source = PreparedData(artifact, "mix.json", model.tokenizer_cache_key())
    if scenario == "resolved":
        weights = ArtifactStep.adopt(
            name="weights", version="2026.11.19", source=str(tmp_path / "weights"), kind=Artifact
        )
        model = PreparedModel(weights)
        source = replace(source, tokenizer=model.tokenizer_cache_key())
    if scenario == "declared":
        source = replace(source, tokenizer="different-tokenizer")
    tokenizer = "different-tokenizer" if scenario == "manifest" else source.tokenizer
    steps = {"num_train_steps": None, "num_train_epochs": 1} if scenario == "epochs" else {}
    (tmp_path / source.file).write_text(json.dumps(draccus.encode(LmDataConfig(tokenizer=tokenizer))))
    with pytest.raises(ValueError, match=error):
        spec = replace(OPENTHOUGHTS_SPEC, model=model, datasets=(), prepared_data=source, **steps)
        materialized_config(replace(OPENTHOUGHTS_32K_4NODE, recipe=spec).model().step, str(tmp_path))


def test_snowball_262k_mixture_binds_the_published_mixture(tmp_path, monkeypatch):
    prefix = str(tmp_path)
    monkeypatch.setenv("MARIN_PREFIX", prefix)
    model = MIXTURE_262K_32NODE.model()
    manifest, mirror = model.step.deps
    requests = []
    configs = []

    def submit(request):
        requests.append(request)
        request.entrypoint.callable_entrypoint.callable()
        return SimpleNamespace(wait=lambda **kwargs: None)

    monkeypatch.setattr("marin.experiment.train.run_levanter_train_lm", configs.append)
    args = ("--preset", MIXTURE_262K_32NODE.name)
    with set_current_client(SimpleNamespace(submit=submit)):
        assert invoke_sft(monkeypatch, SNOWBALL_SFT, *args) == 0
        assert not list(tmp_path.iterdir())
        assert not requests

        mirror_path = mirror.path(prefix)
        mirror_config = materialized_config(mirror, prefix)
        assert (mirror_config.hf_dataset_id, mirror_config.revision) == (HF_MODEL, HF_REVISION)
        StatusFile(mirror_path, worker_id="test-mirror").write_status(STATUS_SUCCESS)
        assert invoke_sft(monkeypatch, SNOWBALL_SFT, *args, "--run") == 0

    with pytest.raises(ValueError, match="SHA-256 pin"):
        manifest.run({**materialized_config(manifest, prefix), "sha256": "0" * 64})
    [pod_config] = configs
    config = pod_config.train_config
    assert config.initialize_from_hf == mirror_path
    assert config.data.tokenizer == SFT_MIX_TOKENIZER
    assert model.relative_path == f"{DEFAULT_HF_CHECKPOINTS_PATH}/step-203"

    [request] = requests
    assert request.timeout == Duration.from_seconds(72_000)
    flags = request.environment.env_vars["XLA_FLAGS"].split()
    assert "--xla_gpu_shard_autotuning=false" in flags


def test_snowball_262k_mixture_trains_on_any_coreweave_coordinator(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    for cluster in ("cw-us-east-02a", "cw-rno2a"):
        resources = MIXTURE_262K_32NODE.model(coordinator_cluster=cluster).step.runtime_args["train_resources"]
        # No target cluster or region places the SFT job on the coordinator's own controller.
        assert (resources.target_cluster, resources.regions) == (None, ())
    with pytest.raises(ValueError, match="SFT targets cw-us-east-02a"):
        MIXTURE_262K_32NODE.model(coordinator_cluster="marin")


def test_exp7_trains_the_anchor_seeded_initializer_with_experiment_6_controls(tmp_path):
    spec = EXP7_262K_32NODE.recipe
    mix = replace(spec.prepared_data, step=ArtifactStep.adopt("tests/exp7-mix", "2026.12.04", str(tmp_path)))
    (tmp_path / mix.file).write_text(json.dumps(draccus.encode(LmDataConfig(tokenizer=SFT_MIX_TOKENIZER))))
    step = replace(spec, prepared_data=mix).trained(EXP7_262K_32NODE.resources).step

    config = materialized_config(step, str(tmp_path)).train_config
    assert config.initialize_from_hf == EXP7_INITIALIZER.path(str(tmp_path))
    assert config.data.tokenizer == SFT_MIX_TOKENIZER
    assert (config.z_loss_weight, config.token_weighted_accumulation) == (1e-4, True)
    assert config.trainer.offload_opt_state
    assert (config.trainer.num_train_steps, config.trainer.train_batch_size) == (EXP7_UPDATES, 256)
    # The pod reads its config from a draccus document, so the optimizer subclass must survive the round trip.
    assert draccus.decode(OptimizerConfig, draccus.encode(config.optimizer, OptimizerConfig)) == spec.optimizer


def test_packed_manifest_packs_chat_sources_with_assistant_masks_and_the_rest_as_text():
    component = DatasetComponent(
        format=PrebuiltLmDatasetFormat(loss_weights_key="loss_weights"), cache_dir="s3://bucket/cache", flat_cache=True
    )
    release = LmDataConfig(
        components={"sft/a": component, "pretrain/b": component}, tokenizer="tokenizer", auto_build_caches=False
    )

    manifest = packed_manifest(draccus.encode(release), pack=256, pack_lookahead_window=128)
    packed = draccus.decode(LmDataConfig, manifest).components

    chat = SerializedChatLmDatasetFormat(message_start_id=128006, assistant_prefix=(128006, 78191, 128007, 198))
    assert packed["sft/a"] == replace(component, format=chat, pack=256, pack_lookahead_window=128)
    assert packed["pretrain/b"] == replace(component, format=TextLmDatasetFormat(), pack=256, pack_lookahead_window=128)

    with pytest.raises(ValueError, match="only cached components"):
        packed_manifest({"components": {"sft/a": {"type": "concat"}}}, pack=256, pack_lookahead_window=128)
