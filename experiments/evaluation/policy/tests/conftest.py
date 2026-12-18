# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
from marin.evaluation.model_config import ModelConfig

from experiments.evaluation import curated as evaluation_curated
from experiments.evaluation import launch as evaluation_launch
from experiments.evaluation.policy import plan as policy_plan
from experiments.evaluation.policy.tests.support import POLICY, QWEN_NAME


def _offline_pin(model: ModelConfig) -> ModelConfig:
    tokenizer = model.tokenizer or model.location
    return replace(
        model,
        tokenizer=tokenizer,
        tokenizer_revision=model.effective_tokenizer_revision or "0" * 40,
    )


def _offline_serve(model: ModelConfig):
    return replace(model.serve, auto_overrides=False)


@pytest.fixture
def offline_hub(monkeypatch):
    """Avoid Hugging Face Hub network calls during model pinning and serve override resolution."""
    monkeypatch.setattr(evaluation_curated, "pinned_model", _offline_pin)
    monkeypatch.setattr(evaluation_launch, "pinned_model", _offline_pin)
    monkeypatch.setattr(evaluation_launch, "resolved_serve_config", _offline_serve)
    monkeypatch.setattr(policy_plan, "pinned_model", _offline_pin)
    monkeypatch.setattr(policy_plan, "resolved_serve_config", _offline_serve)


@pytest.fixture
def qwen(offline_hub) -> ModelConfig:
    return policy_plan.prepare_model(POLICY.baseline(QWEN_NAME))
