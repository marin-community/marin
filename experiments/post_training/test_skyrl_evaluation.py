# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from evalrecords.records import RLAttemptRef, RunStatus, record_path
from huggingface_hub import constants
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.runner import _record
from marin.execution.artifact import RECORD_FILENAME, ArtifactRecord
from marin.execution.lazy import ArtifactStep, materialized_config
from marin.inference.model_preparation import read_tool_chat_template
from marin.rl.skyrl import ArtifactHfModel, SkyRLPolicyModel, SkyRLRun
from rigging.filesystem.storage_path import StoragePath
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

import experiments.evaluation.launch as launch_module
import experiments.evaluation.pipeline as pipeline_module
from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.evals import resolve_evaluations
from experiments.post_training.rl_mini import MINI_CONFIG_DIR, MINI_SERVING, mini_secret_names, mini_steps
from experiments.post_training.rl_tests.fixtures import write_skyrl_run_record
from experiments.post_training.skyrl_evaluation import evaluate_model


def evaluate_smoke(source, serving, *, rl_attempt=None):
    return evaluate_model(
        source,
        serving,
        resolve_evaluations("smoke"),
        version=source.step.version,
        accelerator="H100x1",
        submission_cluster="marin",
        federated_cluster="cw-rno2a",
        rl_attempt=rl_attempt,
    )


def remove_attempt_ids(path, *, legacy=False):
    receipt = ArtifactRecord.model_validate_json(path.read_text())
    assert receipt.result is not None
    del receipt.result["run_id"], receipt.result["attempt_id"]
    if legacy:
        receipt = ArtifactRecord(result_type=receipt.result_type, result=receipt.result)
    path.write_text(receipt.model_dump_json())


@pytest.mark.parametrize(
    "model_fields",
    [
        pytest.param({"location": "s3://checkpoints/unrelated"}, id="location"),
        {"revision": "starter-commit"},
        {"identity": "starter"},
        {"tokenizer": "org/tokenizer"},
        {"tokenizer_revision": "starter-commit"},
    ],
)
def test_evaluate_rejects_invalid_inputs_when_building_the_step(tmp_path, model_fields):
    source = ArtifactHfModel(ArtifactStep.adopt("tests/model", "2026.10.26", str(tmp_path)))
    with pytest.raises(ValueError, match="come from the model"):
        evaluate_smoke(source, ModelConfig(name="candidate", **{"location": "", **model_fields}))


@pytest.mark.parametrize("source_kind", ["rl", "checkpoint", "without-ids", "hf"])
def test_evaluate_preserves_model_and_attempt_metadata_on_read_and_reuse(tmp_path, monkeypatch, source_kind):
    root = tmp_path / "model"
    export = root / "policy"
    export.mkdir(parents=True)
    producer_receipt = root / RECORD_FILENAME
    version = "2026.10.26"
    ids = {"run_id": "training-run", "attempt_id": "training-attempt"} if source_kind in {"rl", "checkpoint"} else {}
    (export / "generation_config.json").write_text('{"temperature": 0.6, "top_p": 0.95}')
    tokenizer = str(root / "pinned-tokenizer") if source_kind == "rl" else None
    if tokenizer is not None:
        Path(tokenizer).mkdir()
    tokenizer_revision = "tokenizer-commit" if tokenizer is not None else None
    export_uri = str(export)
    if source_kind in {"hf", "checkpoint"}:
        template = "{{ messages[0].content }}"
        backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=template).save_pretrained(export)
        snapshot = StoragePath(f"memory://{tmp_path.name}/policy")
        for file in export.iterdir():
            (snapshot / file.name).write_bytes(file.read_bytes())
        export_uri = str(snapshot)
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hf-cache"))
        source = ArtifactHfModel(ArtifactStep.adopt("tests/model", version, export_uri), relative_path="")
    else:
        source = SkyRLPolicyModel(ArtifactStep.adopt("tests/model", version, str(root), kind=SkyRLRun))
        write_skyrl_run_record(
            root,
            source.step.name,
            version,
            fingerprint=source.step.fingerprint(),
            hf_model_uri=str(export),
            global_step=100,
            tokenizer_uri=tokenizer,
            tokenizer_revision=tokenizer_revision,
            **ids,
        )
        if source_kind == "without-ids":
            remove_attempt_ids(producer_receipt, legacy=True)

    class Client:
        def submit(self, *, entrypoint, **_kwargs):
            _, (batch,), _ = entrypoint.resolve()
            if source_kind in {"hf", "checkpoint"}:
                assert (
                    read_tool_chat_template(batch.model.tokenizer, batch.model.effective_tokenizer_revision) == template
                )
            for evaluation in batch.evaluations:
                _record(batch, evaluation.identity, RunStatus.SUCCEEDED, None, {}, {}, {})
            return SimpleNamespace(wait=lambda **_kwargs: None)

    monkeypatch.setattr(pipeline_module, "iris_ctx", lambda: SimpleNamespace(client=Client()))
    monkeypatch.setattr(launch_module, "CW_RECORDS_PREFIX", str(tmp_path / "records"))
    reference = RLAttemptRef(**ids, step=100) if source_kind == "checkpoint" else None
    evaluation = evaluate_smoke(source, ModelConfig(name="candidate", location=""), rl_attempt=reference)
    result = evaluation.run(materialized_config(evaluation, str(tmp_path)))

    assert len(result.run_ids) == 2
    for run_id in result.run_ids:
        path = Path(record_path(result.records_prefix, run_id))
        record_json = json.loads(path.read_text())
        model = record_json["model"]
        assert model["location"] == export_uri
        config = model["config"]
        assert config["identity"] == f"tests/model@{version}:{source.step.fingerprint()}"
        assert config["revision"] is None
        assert config["tokenizer"] == (tokenizer or export_uri)
        if tokenizer_revision is not None:
            assert config["tokenizer_revision"] == tokenizer_revision
        assert result.eval_names[run_id] == record_json["eval"]["name"]
        if ids:
            assert record_json["rl_attempt"] == {
                **ids,
                "step": 100,
                "sampling_defaults": {"temperature": 0.6, "top_p": 0.95},
            }
        else:
            assert "rl_attempt" not in record_json

    if source_kind == "rl":
        remove_attempt_ids(producer_receipt)
        assert evaluation.run(materialized_config(evaluation, str(tmp_path))).run_ids == result.run_ids


def test_mini_resolves_two_servers_and_the_exported_policy(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    model = ArtifactHfModel(ArtifactStep.adopt("tests/rl", "2026.12.11", str(tmp_path)), relative_path="")
    serving = MINI_SERVING["mochi"]
    chat, agent = mini_steps(model, serving, "lite", federated_cluster="cw-us-east-08a")
    chat_launch = materialized_config(chat, str(tmp_path))
    agent_launch = materialized_config(agent, str(tmp_path))
    full_chat, full_agent = mini_steps(model, serving, "full", federated_cluster="cw-us-east-08a")
    checkpoint_chat, checkpoint_agent = mini_steps(model, serving, "checkpoint", federated_cluster="cw-us-east-08a")
    chat_document = {entry.name: entry for entry in load_evaluations(MINI_CONFIG_DIR / "chat.yaml")}
    assert all(entry == chat_document[entry.name] for entry in chat_launch.evals)
    assert materialized_config(full_chat, str(tmp_path)).evals == tuple(chat_document.values())
    assert agent_launch.evals == load_evaluations(MINI_CONFIG_DIR / "agent.yaml")
    assert chat.path(str(tmp_path)) != full_chat.path(str(tmp_path))
    assert agent.path(str(tmp_path)) == full_agent.path(str(tmp_path))
    assert chat_launch.model.location == agent_launch.model.location == str(tmp_path)
    assert agent_launch.max_concurrent == len(agent_launch.evals)

    launch_secrets = set()
    launched_settings = {}

    def capture_launch(batch, _client):
        assert batch.submission_cluster == batch.accelerator.target_cluster == "cw-us-east-08a"
        launch_secrets.update(ref.removeprefix("secret:") for spec in batch.secret_env.values() for ref in spec)
        launched_settings.update(
            (item.identity.eval_ref.name, item.identity.eval_ref.curated.settings) for item in batch.evaluations
        )
        return SimpleNamespace(
            group_id="mini", records_prefix=str(tmp_path), evaluations=(), job=SimpleNamespace(wait=lambda **_: None)
        )

    monkeypatch.setattr(pipeline_module, "iris_ctx", lambda: SimpleNamespace(client=None))
    monkeypatch.setattr(pipeline_module, "launch_group", capture_launch)
    for size, steps in (("lite", (chat, agent)), ("full", (full_chat, full_agent))):
        launch_secrets.clear()
        for step in steps:
            step.run(materialized_config(step, str(tmp_path)))
        assert set(mini_secret_names(size)) == launch_secrets

    for step, original in ((checkpoint_chat, chat_launch), (checkpoint_agent, agent_launch)):
        fast = materialized_config(step, str(tmp_path))
        assert tuple(entry.name for entry in fast.evals) == tuple(entry.name for entry in original.evals)
        step.run(fast)
        settings = [launched_settings[entry.name] for entry in fast.evals]
        if step is checkpoint_agent:
            assert len(launched_settings["tb2"].source_rows) == len(launched_settings["ot-tblite"].source_rows) == 5
        for item in settings:
            assert 0 < len(item.source_rows) <= 12 and item.max_tokens <= 32_768
            assert (item.agent_timeout, item.max_attempts) == (900 if step is checkpoint_agent else None, 1)
