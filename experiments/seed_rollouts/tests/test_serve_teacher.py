# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import yaml
from marin.evaluation import serving_config

from experiments.seed_rollouts.autobalance.serve_teacher import _service_for

ERGO_CONFIG = Path(__file__).resolve().parents[2] / "evaluation/serve/models/Amazon-FMR/Ergo.yaml"
REGIONAL_COPY = "s3://test-region/models/ergo"
MISTRAL_CONFIG = (
    Path(__file__).resolve().parents[2] / "evaluation/serve/models/mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml"
)


def _service(config: Path, model_location: str | None):
    return _service_for(
        config,
        cluster="cw-rno2a",
        endpoint_name="/serve/teacher-ergo",
        instances=1,
        priority="interactive",
        preemptible=False,
        secret_refs=(),
        model_location=model_location,
    )


@pytest.fixture
def forbid_object_store(monkeypatch):
    open_path = serving_config.StoragePath.open

    def fail(*args, **kwargs):
        pytest.fail("Serving submission attempted object-store access")

    def checked_open(path, *args, **kwargs):
        if str(path).startswith(("s3://", "gs://", "mirror://")):
            pytest.fail("Serving submission attempted to open a remote checkpoint")
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(serving_config, "filesystem_for", fail)
    monkeypatch.setattr(serving_config.StoragePath, "open", checked_open)


@pytest.mark.usefixtures("forbid_object_store")
@pytest.mark.parametrize("model_location", [None, REGIONAL_COPY])
def test_teacher_lowers_catalog_metadata_and_assigns_worker_weights(monkeypatch, tmp_path, model_location):
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps({"max_position_embeddings": 131072}))

    def pinned_catalog_config(repo, filename, revision):
        assert repo == "Amazon-FMR/Ergo"
        assert filename == "config.json"
        assert revision == "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
        return str(config_json)

    monkeypatch.setattr(serving_config, "hf_hub_download", pinned_catalog_config)
    service, submission = _service(ERGO_CONFIG, model_location)

    expected_weights = model_location or "Amazon-FMR/Ergo"
    assert service.model.weights == expected_weights
    assert service.model.tokenizer == expected_weights
    assert service.model.max_model_len == 131072
    assert submission.target_cluster == "cw-rno2a"
    assert submission.replicas == 2


@pytest.mark.usefixtures("forbid_object_store")
@pytest.mark.parametrize(
    ("auto_overrides", "memory", "error"),
    [(True, "1024g", "serve.auto_overrides"), (False, None, "resource_hint.memory"), (False, "1024g", None)],
)
def test_object_store_catalog_uses_explicit_serve_settings(tmp_path, auto_overrides, memory, error):
    model = yaml.safe_load(ERGO_CONFIG.read_text())
    model["location"] = REGIONAL_COPY
    model["serve"]["auto_overrides"] = auto_overrides
    model["resource_hint"]["memory"] = memory
    config = tmp_path / "ergo.yaml"
    config.write_text(yaml.safe_dump(model))

    if error is not None:
        with pytest.raises(ValueError, match=error):
            _service(config, None)
        return
    service, _ = _service(config, None)
    assert service.model.weights == REGIONAL_COPY
    assert service.model.max_model_len == 262144


@pytest.mark.usefixtures("forbid_object_store")
def test_mistral_checkpoint_copy_preserves_the_pinned_tokenizer():
    regional_copy = "s3://test-region/models/mistral"
    service, _ = _service_for(
        MISTRAL_CONFIG,
        cluster="cw-us-west-01a",
        endpoint_name="/serve/teacher-mistral-west",
        instances=1,
        priority="batch",
        preemptible=False,
        secret_refs=(),
        model_location=regional_copy,
    )

    assert service.model.weights == regional_copy
    assert service.model.tokenizer == "mistralai/NemoChonk-Flash-422B-A24B-Preview"
    assert service.model.effective_tokenizer_revision == "418b84aa0a1f4c912fe220f544f515a44b259389"
