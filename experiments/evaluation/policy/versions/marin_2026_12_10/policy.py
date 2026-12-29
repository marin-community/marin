# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The December 2026 eval policy: full versions of the 23 mini evaluations across the 14 comparison baselines."""

from pathlib import Path

from experiments.evaluation.curated import load_evaluations
from experiments.evaluation.policy.schema import ComplianceThresholds, Policy

POLICY = Policy(
    version="marin-2026-12-10",
    baselines=(
        "marin-snowball-67b-a2b-v0.1",
        "muse-glimmer-30b",
        "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16",
        "qwen3.8-27b",
        "gemma-4-31b-it",
        "granite-4.2-30b",
        "k2-horizon-375b-a23b",
        "command-a-plus-05-2026-bf16",
        "mistral-large-4-1t-a52b",
        "trinity-large-thinking",
        "beam-1.0-501b-a23b-nvfp4",
        "inkling-2-small",
        "glm-5.3-flash",
        "deepseek-v4.1-flash-1017",
    ),
    evaluations=load_evaluations(Path(__file__).with_name("evaluations.yaml")),
    thresholds=ComplianceThresholds(
        max_chat_infra_failure_fraction=0.02,
        max_agent_infra_failure_fraction=0.02,
    ),
    evaluations_per_server=4,
    agent_evaluations_per_server=1,
    dedicated_server_evaluations=("tb2",),
    smoke_limit=20,
)
